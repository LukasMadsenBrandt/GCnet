#!/usr/bin/env python3
"""Export exact seed-coverage milestones from a completed genome-FDR run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit


def _write_tradeoff_plot(summary: pd.DataFrame, output: Path) -> None:
    """Plot seed coverage against q times the selected directed-pair count."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = summary["target_seed_coverage_percent"].to_numpy(dtype=float)
    y = summary["q_times_selected_directed_connections"].to_numpy(dtype=float)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, scale, title in (
        (axes[0], "linear", "Linear scale"),
        (axes[1], "log", "Logarithmic scale"),
    ):
        axis.plot(x, y, marker="o", linewidth=2)
        axis.set_yscale(scale)
        axis.set_xlabel("Target seed-gene coverage (%)")
        axis.set_ylabel("q × selected directed connections (q × R)")
        axis.set_title(title)
        axis.grid(True, alpha=.3)
        axis.set_xticks(x)
    figure.suptitle("Model 1 seed coverage versus expected false-edge quantity")
    for suffix in ("png", "svg", "pdf"):
        figure.savefig(output / f"seed_coverage_q_times_r.{suffix}", dpi=180)
    plt.close(figure)


@njit(cache=True)
def _root(parent, node):
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


@njit(cache=True)
def _find_milestones(source, target, q, reference, anchor_ids, target_seeds):
    n = len(reference)
    parent = np.arange(n, dtype=np.int32)
    sizes = np.ones(n, dtype=np.int64)
    seed_sizes = reference.astype(np.int64)
    active = np.zeros(n, dtype=np.bool_)
    bits = np.zeros((n * n + 7) // 8, dtype=np.uint8)
    anchor_lookup = np.full(n, -1, dtype=np.int32)
    for i, node in enumerate(anchor_ids):
        anchor_lookup[node] = i
    outgoing = np.zeros((len(anchor_ids), n), dtype=np.bool_)
    incoming = np.zeros((len(anchor_ids), n), dtype=np.bool_)

    milestones = len(target_seeds)
    cutoffs = np.full(milestones, np.nan)
    metrics = np.zeros((milestones, 5 + 3 * len(anchor_ids)), dtype=np.int64)
    membership = np.zeros((milestones, n), dtype=np.bool_)
    largest_root = 0
    undirected = 0
    active_count = 0
    next_target = 0

    for i in range(len(q)):
        a, b = source[i], target[i]
        if not active[a]:
            active[a] = True
            active_count += 1
        if not active[b]:
            active[b] = True
            active_count += 1

        key = min(a, b) * n + max(a, b)
        byte, bit = key // 8, 1 << (key % 8)
        if not bits[byte] & bit:
            bits[byte] |= bit
            undirected += 1

        ra, rb = _root(parent, a), _root(parent, b)
        if ra != rb:
            if sizes[ra] < sizes[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            sizes[ra] += sizes[rb]
            seed_sizes[ra] += seed_sizes[rb]
        largest_root = _root(parent, largest_root)
        merged_root = _root(parent, ra)
        if sizes[merged_root] > sizes[largest_root]:
            largest_root = merged_root

        ai, bi = anchor_lookup[a], anchor_lookup[b]
        if ai >= 0:
            outgoing[ai, b] = True
        if bi >= 0:
            incoming[bi, a] = True

        group_finished = i + 1 == len(q) or q[i + 1] != q[i]
        if not group_finished:
            continue
        largest_root = _root(parent, largest_root)
        while (next_target < milestones
               and seed_sizes[largest_root] >= target_seeds[next_target]):
            cutoffs[next_target] = q[i]
            metrics[next_target, 0] = i + 1
            metrics[next_target, 1] = undirected
            metrics[next_target, 2] = active_count
            metrics[next_target, 3] = sizes[largest_root]
            metrics[next_target, 4] = seed_sizes[largest_root]
            offset = 5
            for anchor in range(len(anchor_ids)):
                out_count = np.sum(outgoing[anchor])
                in_count = np.sum(incoming[anchor])
                distinct = np.sum(outgoing[anchor] | incoming[anchor])
                metrics[next_target, offset] = in_count
                metrics[next_target, offset + 1] = out_count
                metrics[next_target, offset + 2] = distinct
                offset += 3
            for node in range(n):
                membership[next_target, node] = _root(parent, node) == largest_root
            next_target += 1
    return cutoffs, metrics, membership, next_target


def _load_prefix(root: Path, method: str, maximum: float):
    q_column = "storey_q_value" if method == "storey" else "bh_adjusted_p_value"
    columns = [
        "pair_id", "source_id", "target_id", "raw_p_value",
        "bh_adjusted_p_value", "storey_q_value",
    ]
    pieces = {column: [] for column in columns}
    previous = -np.inf
    for path in sorted((root / "adjusted").glob("*.parquet")):
        table = pq.read_table(path, columns=columns)
        values = table[q_column].to_numpy()
        if len(values) and (values[0] < previous or np.any(np.diff(values) < 0)):
            raise ValueError("Adjusted shards are not globally sorted.")
        end = int(np.searchsorted(values, maximum, side="right"))
        if end:
            for column in columns:
                pieces[column].append(table[column].to_numpy()[:end])
            previous = float(values[end - 1])
            print(
                f"Seed coverage: loaded={sum(len(x) for x in pieces[q_column]):,} "
                f"latest_q={previous:.12g}",
                flush=True,
            )
        if end < len(values):
            break
    arrays = {
        column: np.concatenate(parts) if parts else np.array([])
        for column, parts in pieces.items()
    }
    if not len(arrays[q_column]):
        raise ValueError(f"No adjusted values at or below {maximum:g}.")
    return arrays, q_column


def export_milestones(
    run_directory: Path,
    output_directory: Path,
    method: str = "storey",
    fractions: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95, 1.0),
    maximum_cutoff: float = 0.05,
    anchors: tuple[str, ...] = ("ZEB2", "ZBTB18", "MECP2"),
    summary_only: bool = False,
) -> Path:
    root = run_directory.resolve()
    if (root / "genome_fdr").is_dir():
        root /= "genome_fdr"
    if method not in {"bh", "storey"}:
        raise ValueError("method must be bh or storey")
    fractions = tuple(sorted(set(float(value) for value in fractions)))
    if not fractions or any(value <= 0 or value > 1 for value in fractions):
        raise ValueError("coverage fractions must lie in (0, 1]")
    if maximum_cutoff <= 0 or maximum_cutoff > 1:
        raise ValueError("maximum cutoff must lie in (0, 1]")

    genes = pd.read_csv(root / "genes.csv")
    if not genes.gene.is_unique:
        raise ValueError("Expected unique retained gene identifiers.")
    if pd.api.types.is_bool_dtype(genes.reference_seed):
        reference = genes.reference_seed.to_numpy(dtype=bool)
    else:
        normalized = genes.reference_seed.astype(str).str.strip().str.lower()
        if not normalized.isin({"true", "false"}).all():
            raise ValueError("reference_seed must contain only true/false values.")
        reference = normalized.eq("true").to_numpy()
    seed_total = int(reference.sum())
    if not seed_total:
        raise ValueError("Run has no eligible reference seed genes.")
    index = pd.Index(genes.gene.astype(str))
    anchor_ids = index.get_indexer(anchors).astype(np.int32)
    if np.any(anchor_ids < 0):
        missing = [anchor for anchor, node in zip(anchors, anchor_ids) if node < 0]
        raise ValueError(f"Anchors absent from retained family: {missing}")

    arrays, q_column = _load_prefix(root, method, maximum_cutoff)
    targets = np.asarray(
        [math.ceil(fraction * seed_total) for fraction in fractions], dtype=np.int64
    )
    cutoffs, metrics, membership, found = _find_milestones(
        arrays["source_id"].astype(np.int32, copy=False),
        arrays["target_id"].astype(np.int32, copy=False),
        arrays[q_column].astype(np.float64, copy=False),
        reference,
        anchor_ids,
        targets,
    )
    if found != len(targets):
        raise ValueError(
            f"Only {found}/{len(targets)} targets were reached by q <= "
            f"{maximum_cutoff:g}; increase --max-cutoff."
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    names = genes.gene.astype(str).to_numpy()
    rows = []
    for position, (fraction, target_seed_count, cutoff) in enumerate(
        zip(fractions, targets, cutoffs)
    ):
        values = metrics[position]
        row = {
            "target_seed_coverage_percent": 100 * fraction,
            "target_seed_genes": int(target_seed_count),
            "cutoff": float(cutoff),
            "directed_connections": int(values[0]),
            "q_times_selected_directed_connections": float(cutoff * values[0]),
            "undirected_pairs": int(values[1]),
            "genes_with_connections": int(values[2]),
            "largest_component_nodes": int(values[3]),
            "seed_genes_in_largest_component": int(values[4]),
            "eligible_seed_genes": seed_total,
            "achieved_seed_coverage_percent": 100 * int(values[4]) / seed_total,
        }
        offset = 5
        for anchor in anchors:
            key = "".join(c.lower() if c.isalnum() else "_" for c in anchor)
            row[f"{key}_incoming_neighbors"] = int(values[offset])
            row[f"{key}_outgoing_neighbors"] = int(values[offset + 1])
            row[f"{key}_distinct_neighbors"] = int(values[offset + 2])
            offset += 3
        label = f"{int(round(100 * fraction)):03d}pct"
        component = membership[position]
        selected = arrays[q_column] <= cutoff
        selected &= component[arrays["source_id"]]
        selected &= component[arrays["target_id"]]
        source = arrays["source_id"][selected].astype(np.int32, copy=False)
        target = arrays["target_id"][selected].astype(np.int32, copy=False)
        undirected_keys = (
            np.minimum(source, target).astype(np.int64) * len(genes)
            + np.maximum(source, target)
        )
        row["largest_component_directed_connections"] = int(selected.sum())
        row["largest_component_undirected_pairs"] = int(
            len(np.unique(undirected_keys))
        )
        rows.append(row)
        if summary_only:
            continue

        node_frame = genes.loc[component].copy()
        if "gene_id" not in node_frame:
            node_frame.insert(0, "gene_id", np.flatnonzero(component))
        node_frame.to_csv(output_directory / f"largest_component_{label}_nodes.csv", index=False)
        edge_table = pa.table({
            "pair_id": arrays["pair_id"][selected],
            "source_id": source,
            "target_id": target,
            "Genefrom": pa.array(names[source]),
            "Geneto": pa.array(names[target]),
            "raw_p_value": arrays["raw_p_value"][selected],
            "bh_adjusted_p_value": arrays["bh_adjusted_p_value"][selected],
            "storey_q_value": arrays["storey_q_value"][selected],
        })
        pq.write_table(
            edge_table,
            output_directory / f"largest_component_{label}_directed_edges.parquet",
            compression="zstd",
            row_group_size=131072,
        )

        local = selected & (
            np.isin(arrays["source_id"], anchor_ids)
            | np.isin(arrays["target_id"], anchor_ids)
        )
        local_source = arrays["source_id"][local].astype(np.int32, copy=False)
        local_target = arrays["target_id"][local].astype(np.int32, copy=False)
        marker_rows = []
        for source_id, target_id, raw, bh, storey in zip(
            local_source,
            local_target,
            arrays["raw_p_value"][local],
            arrays["bh_adjusted_p_value"][local],
            arrays["storey_q_value"][local],
        ):
            for anchor, anchor_id in zip(anchors, anchor_ids):
                if source_id == anchor_id or target_id == anchor_id:
                    marker_rows.append({
                        "marker": anchor,
                        "direction": "outgoing" if source_id == anchor_id else "incoming",
                        "neighbor_gene": names[target_id] if source_id == anchor_id else names[source_id],
                        "Genefrom": names[source_id],
                        "Geneto": names[target_id],
                        "raw_p_value": raw,
                        "bh_adjusted_p_value": bh,
                        "storey_q_value": storey,
                    })
        marker_columns = [
            "marker", "direction", "neighbor_gene", "Genefrom", "Geneto",
            "raw_p_value", "bh_adjusted_p_value", "storey_q_value",
        ]
        pd.DataFrame(marker_rows, columns=marker_columns).sort_values(
            ["marker", q_column, "raw_p_value", "direction", "neighbor_gene"],
            kind="stable",
        ).to_csv(output_directory / f"marker_neighbors_{label}.csv", index=False)

    summary = pd.DataFrame(rows)
    summary["q_times_r_increase_from_previous_target"] = summary[
        "q_times_selected_directed_connections"
    ].diff()
    summary.to_csv(output_directory / "seed_coverage_milestones.csv", index=False)
    _write_tradeoff_plot(summary, output_directory)
    report = {
        "schema": 1,
        "run_directory": str(root),
        "method": method,
        "eligible_seed_genes": seed_total,
        "coverage_targets": list(fractions),
        "maximum_cutoff_scanned": maximum_cutoff,
        "ties": "each milestone is evaluated after its complete adjusted-value block",
        "connectivity": (
            "weak connectivity; component edge counts reported in the summary"
            if summary_only else
            "weak connectivity; directed connections retained in edge exports"
        ),
        "summary_only": summary_only,
        "summary": "seed_coverage_milestones.csv",
        "tradeoff_plot": "seed_coverage_q_times_r.png",
    }
    (output_directory / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    export_description = (
        "This summary-only run does not write per-threshold node, edge, or marker files. "
        "Rerun the selected coverage without `--summary-only` after choosing a threshold.\n\n"
        if summary_only else
        "For each target, the node CSV maps IDs to gene names and seed status. The "
        "Parquet edge file contains all selected directed connections inside that "
        "largest component. Marker-neighbor CSV files are spreadsheet-sized extracts.\n\n"
    )
    (output_directory / "README.md").write_text(
        "# Seed-coverage milestones\n\n"
        "Each row gives the smallest complete adjusted-value block at which the "
        "largest weak component contains at least the requested fraction of eligible "
        "seed genes. Reciprocal directions count as two directed connections and one "
        "undirected pair. Marker neighbor counts are distinct genes by direction; the "
        "distinct total counts a reciprocal neighbor once.\n\n"
        "The q-times-R column is the adjusted-value cutoff multiplied by the number "
        "of selected directed connections. The PNG, SVG and PDF figures show this "
        "quantity on linear and logarithmic scales.\n\n"
        + export_description +
        "These connectivity-selected cutoffs are exploratory network thresholds. They "
        "do not provide the expected-false-quantity-below-one property of the automatic "
        "selection cutoff.\n",
        encoding="utf-8",
    )
    return output_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("bh", "storey"), default="storey")
    parser.add_argument("--coverage", type=float, nargs="+", default=(.80, .85, .90, .95, 1.0))
    parser.add_argument("--max-cutoff", type=float, default=.05)
    parser.add_argument("--anchors", nargs="+", default=("ZEB2", "ZBTB18", "MECP2"))
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Write the table and trade-off plot without per-threshold network exports.",
    )
    args = parser.parse_args()
    result = export_milestones(
        args.run_dir,
        args.output,
        args.method,
        tuple(args.coverage),
        args.max_cutoff,
        tuple(args.anchors),
        args.summary_only,
    )
    print(result)


if __name__ == "__main__":
    main()
