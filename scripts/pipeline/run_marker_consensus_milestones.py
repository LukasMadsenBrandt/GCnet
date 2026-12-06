#!/usr/bin/env python3
"""Run scalable unweighted marker consensus on seed-coverage milestone networks."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gene_analysis.analysis.consensus_backend import run_multiple_louvain_parallel


DEFAULT_MARKERS = ("ZEB2", "ZBTB18", "MECP2")
DEFAULT_MEMBERSHIP_THRESHOLDS = (0.50, 0.80, 0.90)


def _label(coverage: int) -> str:
    return f"{int(coverage):03d}pct"


def _paths(milestone_directory: Path, coverage: int) -> tuple[Path, Path]:
    label = _label(coverage)
    return (
        milestone_directory / f"largest_component_{label}_nodes.csv",
        milestone_directory / f"largest_component_{label}_directed_edges.parquet",
    )


def _parquet_rows(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def plan(milestone_directory: Path, coverages: tuple[int, ...]) -> dict:
    rows = []
    for coverage in coverages:
        nodes_path, edges_path = _paths(milestone_directory, coverage)
        nodes = pd.read_csv(nodes_path, usecols=["gene_id", "gene"])
        directed = _parquet_rows(edges_path)
        n = len(nodes)
        rows.append({
            "coverage_percent": coverage,
            "nodes": n,
            "directed_connections": directed,
            "legacy_dense_int32_gib_per_matrix": n * n * 4 / 1024**3,
            "legacy_dense_float64_gib_per_matrix": n * n * 8 / 1024**3,
            "marker_count_array_bytes": len(DEFAULT_MARKERS) * n * 4,
        })
    return {
        "method": "repeated unweighted Louvain; marker co-community frequency",
        "milestones": rows,
        "note": "Directed reciprocal connections are collapsed to one unweighted undirected edge.",
    }


def _load_graph(nodes_path: Path, edges_path: Path) -> tuple[nx.Graph, pd.DataFrame]:
    nodes = pd.read_csv(nodes_path)
    if not {"gene_id", "gene"}.issubset(nodes.columns):
        raise ValueError(f"{nodes_path} must contain gene_id and gene columns")
    if not nodes.gene_id.is_unique or not nodes.gene.is_unique:
        raise ValueError("Milestone node identifiers and gene names must be unique.")
    table = pq.read_table(edges_path, columns=["source_id", "target_id"])
    source = table["source_id"].to_numpy()
    target = table["target_id"].to_numpy()
    graph = nx.Graph()
    graph.add_nodes_from(nodes.gene_id.astype(int).tolist())
    graph.add_edges_from(zip(source, target))
    if graph.number_of_nodes() != len(nodes):
        raise ValueError("Graph node count does not match the milestone node table.")
    if not nx.is_connected(graph):
        raise ValueError("Milestone edge export is expected to contain one connected component.")
    return graph, nodes


def _marker_indices(nodes: pd.DataFrame, markers: tuple[str, ...]) -> tuple[np.ndarray, dict[int, int]]:
    by_name = nodes.set_index("gene").gene_id
    missing = [marker for marker in markers if marker not in by_name]
    if missing:
        raise ValueError(f"Markers absent from milestone component: {missing}")
    node_ids = nodes.gene_id.astype(int).to_numpy()
    position = {node: i for i, node in enumerate(node_ids)}
    return np.asarray([int(by_name[marker]) for marker in markers]), position


def _update_counts(
    counts: np.ndarray,
    partitions: list[dict],
    marker_ids: np.ndarray,
    positions: dict[int, int],
) -> None:
    for partition in partitions:
        marker_communities = [partition[int(marker)] for marker in marker_ids]
        for node, community in partition.items():
            position = positions[int(node)]
            for marker_index, marker_community in enumerate(marker_communities):
                if community == marker_community:
                    counts[marker_index, position] += 1


def _stability(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    quantile: float,
    top_fraction: float,
    relative_tolerance: float,
    top_overlap_threshold: float,
    absolute_tolerance: float,
    module_overlap_threshold: float,
    membership_thresholds: tuple[float, ...],
) -> list[dict]:
    rows = []
    k = max(1, int(round(current.shape[1] * top_fraction)))
    for marker_index in range(current.shape[0]):
        before = previous[marker_index]
        after = current[marker_index]
        absolute = np.abs(after - before)
        relative = absolute / np.maximum(before, 1e-9)
        q_absolute = float(np.quantile(absolute, quantile))
        q_relative = float(np.quantile(relative, quantile))
        before_top = set(np.argpartition(before, -k)[-k:])
        after_top = set(np.argpartition(after, -k)[-k:])
        overlap = 100.0 * len(before_top & after_top) / k
        module_overlaps = {}
        for threshold in membership_thresholds:
            before_module = set(np.flatnonzero(before >= threshold))
            after_module = set(np.flatnonzero(after >= threshold))
            union = before_module | after_module
            module_overlaps[f"{int(round(100 * threshold))}pct"] = (
                100.0 * len(before_module & after_module) / len(union)
                if union else 100.0
            )
        minimum_module_overlap = min(module_overlaps.values())
        absolute_passed = q_absolute <= absolute_tolerance
        module_overlap_passed = minimum_module_overlap >= module_overlap_threshold
        rows.append({
            "quantile_absolute_change": q_absolute,
            "quantile_relative_change": q_relative,
            "top_gene_overlap_percent": overlap,
            "top_k": k,
            "relative_change_passed_diagnostic": q_relative <= relative_tolerance,
            "top_overlap_passed_diagnostic": overlap >= top_overlap_threshold,
            "module_overlap_percent": module_overlaps,
            "minimum_module_overlap_percent": minimum_module_overlap,
            "absolute_change_passed": absolute_passed,
            "module_overlap_passed": module_overlap_passed,
            "stable": absolute_passed and module_overlap_passed,
        })
    return rows


def _checkpoint(
    output: Path,
    counts: np.ndarray,
    completed_runs: int,
    previous_frequencies: np.ndarray | None,
    previous_runs: int,
) -> None:
    np.savez_compressed(
        output / "checkpoint.npz",
        counts=counts,
        completed_runs=np.asarray(completed_runs),
        previous_frequencies=(
            previous_frequencies if previous_frequencies is not None
            else np.empty((0, counts.shape[1]), dtype=np.float64)
        ),
        previous_runs=np.asarray(previous_runs),
    )


def _write_outputs(
    output: Path,
    coverage: int,
    nodes: pd.DataFrame,
    markers: tuple[str, ...],
    frequencies: np.ndarray,
    completed_runs: int,
    stable: bool,
    stability_rows: list[dict],
    membership_thresholds: tuple[float, ...],
    graph: nx.Graph,
    elapsed: float,
    stability_quantile: float,
    absolute_stability_tolerance: float,
    module_overlap_threshold: float,
) -> list[dict]:
    summaries = []
    for marker_index, marker in enumerate(markers):
        frame = nodes.copy()
        frame["marker"] = marker
        frame["coassociation_frequency"] = frequencies[marker_index]
        frame["is_marker"] = frame.gene.eq(marker)
        for threshold in membership_thresholds:
            key = f"member_at_{int(round(100 * threshold))}pct"
            frame[key] = frame.coassociation_frequency >= threshold
        frame.sort_values(
            ["coassociation_frequency", "gene"], ascending=[False, True], inplace=True
        )
        frame.to_csv(output / f"{marker}_consensus_profile.csv", index=False)
        row = {
            "coverage_percent": coverage,
            "marker": marker,
            "runs": completed_runs,
            "stable": stable,
            **stability_rows[marker_index],
        }
        for threshold in membership_thresholds:
            row[f"associated_genes_at_{int(round(100 * threshold))}pct"] = int(
                ((frequencies[marker_index] >= threshold) & ~nodes.gene.eq(marker).to_numpy()).sum()
            )
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(output / "marker_consensus_summary.csv", index=False)
    metadata = {
        "schema": 1,
        "coverage_percent": coverage,
        "method": "repeated unweighted Louvain marker co-community frequency",
        "directed_weights_used": False,
        "reciprocal_directions_collapsed": True,
        "nodes": graph.number_of_nodes(),
        "undirected_edges": graph.number_of_edges(),
        "markers": list(markers),
        "runs": completed_runs,
        "stable": stable,
        "membership_thresholds": list(membership_thresholds),
        "stopping_rule": (
            "all markers pass the absolute-frequency-change quantile and the "
            "minimum membership-set overlap across configured thresholds"
        ),
        "stability_quantile": stability_quantile,
        "absolute_stability_tolerance": absolute_stability_tolerance,
        "module_overlap_threshold_percent": module_overlap_threshold,
        "elapsed_seconds": elapsed,
        "stability": {marker: row for marker, row in zip(markers, stability_rows)},
    }
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summaries


def run_one(
    milestone_directory: Path,
    output_root: Path,
    coverage: int,
    *,
    markers: tuple[str, ...] = DEFAULT_MARKERS,
    initial_runs: int = 20,
    run_increment: int = 20,
    max_runs: int = 200,
    workers: int = 1,
    stability_quantile: float = 0.90,
    stability_tolerance: float = 0.05,
    top_fraction: float = 0.05,
    top_overlap_threshold: float = 95.0,
    absolute_stability_tolerance: float = 0.05,
    module_overlap_threshold: float = 90.0,
    membership_thresholds: tuple[float, ...] = DEFAULT_MEMBERSHIP_THRESHOLDS,
) -> list[dict]:
    started = time.perf_counter()
    nodes_path, edges_path = _paths(milestone_directory, coverage)
    output = output_root / _label(coverage)
    output.mkdir(parents=True, exist_ok=True)
    final_summary = output / "marker_consensus_summary.csv"
    final_metadata = output / "summary.json"
    if final_summary.exists() and final_metadata.exists():
        metadata = json.loads(final_metadata.read_text())
        if metadata.get("stable") is True:
            return pd.read_csv(final_summary).to_dict("records")
    graph, nodes = _load_graph(nodes_path, edges_path)
    marker_ids, positions = _marker_indices(nodes, markers)
    checkpoint = output / "checkpoint.npz"
    if checkpoint.exists():
        state = np.load(checkpoint)
        counts = state["counts"]
        completed_runs = int(state["completed_runs"])
        saved_previous = state["previous_frequencies"]
        previous_frequencies = saved_previous if saved_previous.size else None
        previous_runs = int(state["previous_runs"])
    else:
        counts = np.zeros((len(markers), len(nodes)), dtype=np.int32)
        completed_runs = 0
        previous_frequencies = None
        previous_runs = 0

    stability_rows = [{"stable": False} for _ in markers]
    stable = False
    while completed_runs < max_runs and not stable:
        requested = initial_runs if completed_runs == 0 else run_increment
        batch_runs = min(requested, max_runs - completed_runs)
        partitions = run_multiple_louvain_parallel(
            graph,
            n_runs=batch_runs,
            n_workers=workers,
            random_seed_offset=completed_runs,
        )
        _update_counts(counts, partitions, marker_ids, positions)
        completed_runs += batch_runs
        frequencies = counts.astype(np.float64) / completed_runs
        if previous_frequencies is not None:
            stability_rows = _stability(
                previous_frequencies,
                frequencies,
                quantile=stability_quantile,
                top_fraction=top_fraction,
                relative_tolerance=stability_tolerance,
                top_overlap_threshold=top_overlap_threshold,
                absolute_tolerance=absolute_stability_tolerance,
                module_overlap_threshold=module_overlap_threshold,
                membership_thresholds=membership_thresholds,
            )
            stable = all(row["stable"] for row in stability_rows)
        progress = {
            "coverage_percent": coverage,
            "runs": completed_runs,
            "previous_runs": previous_runs,
            "stable": stable,
            "markers": {marker: row for marker, row in zip(markers, stability_rows)},
        }
        with open(output / "progress.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(progress, sort_keys=True) + "\n")
        print(
            f"Marker consensus {coverage}%: runs={completed_runs} stable={stable}",
            flush=True,
        )
        previous_frequencies = frequencies.copy()
        previous_runs = completed_runs
        _checkpoint(output, counts, completed_runs, previous_frequencies, previous_runs)

    frequencies = counts.astype(np.float64) / completed_runs
    return _write_outputs(
        output, coverage, nodes, markers, frequencies, completed_runs, stable,
        stability_rows, membership_thresholds, graph, time.perf_counter() - started,
        stability_quantile, absolute_stability_tolerance, module_overlap_threshold,
    )


def _write_combined(
    output: Path,
    summaries: list[dict],
    thresholds: tuple[float, ...],
    markers: tuple[str, ...],
) -> None:
    all_summaries = []
    for path in sorted(output.glob("*pct/marker_consensus_summary.csv")):
        all_summaries.extend(pd.read_csv(path).to_dict("records"))
    if not all_summaries:
        all_summaries = summaries
    pd.DataFrame(all_summaries).to_csv(
        output / "marker_consensus_all_milestones.csv", index=False
    )
    evolution = []
    coverages = sorted({int(row["coverage_percent"]) for row in all_summaries})
    for previous_coverage, current_coverage in zip(coverages, coverages[1:]):
        for marker in markers:
            previous = pd.read_csv(output / _label(previous_coverage) / f"{marker}_consensus_profile.csv")
            current = pd.read_csv(output / _label(current_coverage) / f"{marker}_consensus_profile.csv")
            for threshold in thresholds:
                column = f"member_at_{int(round(100 * threshold))}pct"
                before = set(previous.loc[previous[column], "gene"]) - {marker}
                after = set(current.loc[current[column], "gene"]) - {marker}
                union = before | after
                evolution.append({
                    "marker": marker,
                    "membership_frequency_threshold": threshold,
                    "from_coverage_percent": previous_coverage,
                    "to_coverage_percent": current_coverage,
                    "previous_genes": len(before),
                    "current_genes": len(after),
                    "retained_genes": len(before & after),
                    "new_genes": len(after - before),
                    "lost_genes": len(before - after),
                    "jaccard": len(before & after) / len(union) if union else 1.0,
                })
    pd.DataFrame(evolution).to_csv(output / "marker_consensus_evolution.csv", index=False)
    (output / "README.md").write_text(
        "# Marker consensus across seed-coverage milestones\n\n"
        "Each milestone network is treated as an unweighted undirected graph. Reciprocal "
        "directions are collapsed. Repeated Louvain partitions are computed once per "
        "milestone and reused for ZEB2, ZBTB18 and MECP2. A gene's coassociation "
        "frequency is the fraction of runs in which it shares a Louvain community with "
        "the marker. The profile files retain the continuous frequency and membership "
        "flags at 50%, 80% and 90%. These modules describe repeated community association; "
        "they are distinct from direct-neighbor lists.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--milestone-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coverage", type=int, nargs="+", default=(80, 85, 90, 95, 100))
    parser.add_argument("--markers", nargs="+", default=DEFAULT_MARKERS)
    parser.add_argument("--initial-runs", type=int, default=20)
    parser.add_argument("--run-increment", type=int, default=20)
    parser.add_argument("--max-runs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stability-quantile", type=float, default=.90)
    parser.add_argument("--stability-tolerance", type=float, default=.05)
    parser.add_argument("--top-fraction", type=float, default=.05)
    parser.add_argument("--top-overlap-threshold", type=float, default=95.0)
    parser.add_argument("--absolute-stability-tolerance", type=float, default=.05)
    parser.add_argument("--module-overlap-threshold", type=float, default=90.0)
    parser.add_argument("--membership-thresholds", type=float, nargs="+", default=DEFAULT_MEMBERSHIP_THRESHOLDS)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    coverages = tuple(sorted(set(args.coverage)))
    if args.plan:
        print(json.dumps(plan(args.milestone_dir, coverages), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for coverage in coverages:
        summaries.extend(run_one(
            args.milestone_dir, args.output, coverage,
            markers=tuple(args.markers), initial_runs=args.initial_runs,
            run_increment=args.run_increment, max_runs=args.max_runs,
            workers=args.workers, stability_quantile=args.stability_quantile,
            stability_tolerance=args.stability_tolerance,
            top_fraction=args.top_fraction,
            top_overlap_threshold=args.top_overlap_threshold,
            absolute_stability_tolerance=args.absolute_stability_tolerance,
            module_overlap_threshold=args.module_overlap_threshold,
            membership_thresholds=tuple(args.membership_thresholds),
        ))
    _write_combined(
        args.output,
        summaries,
        tuple(args.membership_thresholds),
        tuple(args.markers),
    )
    print(args.output)


if __name__ == "__main__":
    main()
