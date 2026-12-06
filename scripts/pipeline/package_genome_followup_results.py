#!/usr/bin/env python3
"""Package automatic-cutoff marker, shared-cutoff, and component results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


MODELS = ("model0", "model1", "model2")
MARKERS = ("ZEB2", "ZBTB18", "MECP2")


def _root(path: Path) -> Path:
    path = path.resolve()
    return path / "genome_fdr" if (path / "genome_fdr").is_dir() else path


def _quote(value: Path | str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _load_runs(paths: dict[str, Path], method: str) -> dict[str, dict]:
    runs = {}
    for model, path in paths.items():
        root = _root(path)
        manifest = json.loads((root / "manifest.json").read_text())
        selection = json.loads((root / "selection.json").read_text())
        if manifest.get("interaction_model") != model:
            raise ValueError(
                f"{root} is {manifest.get('interaction_model')}, expected {model}."
            )
        genes = pd.read_csv(root / "genes.csv")
        runs[model] = dict(
            root=root,
            manifest=manifest,
            selection=selection,
            genes=genes,
            cutoff=float(selection["methods"][method]["cutoff"]),
        )
    reference = runs["model0"]
    for model in MODELS[1:]:
        current = runs[model]
        for field in ("samples", "tests", "family"):
            if current["manifest"].get(field) != reference["manifest"].get(field):
                raise ValueError(f"Runs differ in manifest field {field}.")
        if not current["genes"].gene.equals(reference["genes"].gene):
            raise ValueError("Runs do not contain the same ordered gene universe.")
    return runs


def _marker_lists(runs: dict[str, dict], method: str, output: Path) -> pd.DataFrame:
    rows = []
    pair_sets = {}
    column = f"{method}_q_value" if method == "storey" else "bh_adjusted_p_value"
    marker_directory = output / "marker_lists_automatic_cutoffs"
    marker_directory.mkdir(parents=True, exist_ok=True)
    for model, run in runs.items():
        cutoff = run["cutoff"]
        normality = run["root"] / "model_comparison" / "residual_normality"
        for marker in MARKERS:
            source = normality / f"marker_{marker}_{method}_with_normality.parquet"
            if not source.is_file():
                raise FileNotFoundError(source)
            frame = pd.read_parquet(source)
            frame = frame[frame[column] <= cutoff].copy()
            frame.insert(0, "model", model)
            frame.insert(1, "automatic_cutoff", cutoff)
            frame.insert(2, "marker", marker)
            frame.insert(
                3,
                "direction",
                np.where(frame.Genefrom.eq(marker), "outgoing", "incoming"),
            )
            frame.insert(
                4,
                "neighbor_gene",
                np.where(frame.Genefrom.eq(marker), frame.Geneto, frame.Genefrom),
            )
            frame = frame.sort_values(
                [column, "raw_p_value", "direction", "neighbor_gene"], kind="stable"
            )
            destination = marker_directory / f"{model}_{marker}_{method}_automatic.csv"
            frame.to_csv(destination, index=False)
            pair_sets[(model, marker)] = set(frame.pair_id.astype(int))
            rows.append(
                dict(
                    model=model,
                    marker=marker,
                    adjustment_method=method,
                    automatic_cutoff=cutoff,
                    connections=len(frame),
                    incoming=int(frame.direction.eq("incoming").sum()),
                    outgoing=int(frame.direction.eq("outgoing").sum()),
                    distinct_neighbors=int(frame.neighbor_gene.nunique()),
                    file=str(destination.relative_to(output)),
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "automatic_marker_counts.csv", index=False)
    overlap_rows = []
    for marker in MARKERS:
        model0 = pair_sets[("model0", marker)]
        model1 = pair_sets[("model1", marker)]
        model2 = pair_sets[("model2", marker)]
        overlap_rows.append(
            dict(
                marker=marker,
                model0_connections=len(model0),
                model1_connections=len(model1),
                model2_connections=len(model2),
                all_three_connections=len(model0 & model1 & model2),
                model1_connections_in_model0=len(model1 & model0),
                model1_connections_in_model2=len(model1 & model2),
                model1_connections_in_both=len(model1 & model0 & model2),
                model1_connections_absent_from_model0=len(model1 - model0),
                model1_connections_absent_from_model2=len(model1 - model2),
                model1_is_subset_of_model0=model1 <= model0,
                model1_is_subset_of_model2=model1 <= model2,
                model1_is_subset_of_both=model1 <= (model0 & model2),
            )
        )
    pd.DataFrame(overlap_rows).to_csv(
        output / "automatic_marker_overlap.csv", index=False
    )
    return summary


def _diagnostic_view_sql(
    run: dict, model: str, method: str, cutoff: float,
    pair_relation: str | None = None,
) -> str:
    root = run["root"]
    samples = int(run["manifest"]["samples"])
    parameters = int(run["manifest"]["model_parameters"])
    genes = _quote(root / "genes.csv")
    raw = _quote(root / "raw" / "*.parquet")
    adjusted = _quote(root / "adjusted" / "*.parquet")
    normality = _quote(
        root / "model_comparison" / "residual_normality" / "residual_normality.parquet"
    )
    adjustment = "storey_q_value" if method == "storey" else "bh_adjusted_p_value"
    prefix = model + "_"
    pair_join = f"JOIN {pair_relation} selected USING (pair_id)" if pair_relation else ""
    return f"""
        SELECT r.pair_id,
               source.gene_id AS source_id, target.gene_id AS target_id,
               source.gene AS Genefrom, target.gene AS Geneto,
               source.reference_seed AS source_is_reference_seed,
               target.reference_seed AS target_is_reference_seed,
               r.coefficient AS {prefix}coefficient,
               r.standard_error AS {prefix}standard_error,
               r.statistic AS {prefix}statistic,
               r.raw_p_value AS {prefix}raw_p_value,
               a.bh_adjusted_p_value AS {prefix}bh_adjusted_p_value,
               a.storey_q_value AS {prefix}storey_q_value,
               r.residual_sum_squares AS {prefix}residual_sum_squares,
               {samples} * (ln(2*pi()) + 1 + ln(r.residual_sum_squares/{samples}))
                   + 2*{parameters} AS {prefix}aic,
               {samples} * (ln(2*pi()) + 1 + ln(r.residual_sum_squares/{samples}))
                   + {parameters}*ln({samples}) AS {prefix}bic,
               1 - (r.residual_sum_squares/({samples}-{parameters})) /
                   (target.target_sum_squares/({samples}-1)) AS {prefix}adjusted_r_squared,
               n.shapiro_w AS {prefix}shapiro_w,
               n.shapiro_p_value AS {prefix}shapiro_p_value,
               n.shapiro_bh_q_value AS {prefix}shapiro_bh_q_value,
               n.shapiro_storey_q_value AS {prefix}shapiro_storey_q_value
        FROM read_parquet({raw}) r
        {pair_join}
        JOIN read_parquet({adjusted}) a USING (pair_id)
        LEFT JOIN read_parquet({normality}) n USING (pair_id)
        JOIN read_csv_auto({genes}, header=true) source
          ON source.gene_id = CAST(floor(r.pair_id/({len(run['genes'])}-1)) AS BIGINT)
        JOIN read_csv_auto({genes}, header=true) target
          ON target.gene_id = (r.pair_id % ({len(run['genes'])}-1)) +
             CAST((r.pair_id % ({len(run['genes'])}-1)) >=
                  floor(r.pair_id/({len(run['genes'])}-1)) AS INTEGER)
        WHERE a.{adjustment} <= {cutoff!r}
    """


def _common_pairs(
    runs: dict[str, dict], method: str, cutoff: float, output: Path
) -> dict:
    parquet = output / f"common_pairs_{method}_shared_cutoff.parquet"
    csv = output / f"common_pairs_{method}_shared_cutoff.csv"
    summary_path = output / "common_pairs_summary.json"
    database = output / "common_pairs.duckdb"
    # Older versions embedded the original 4.12e-7 default in the filename even
    # when callers supplied another cutoff. Remove those misleading names when a
    # package is regenerated; the exact cutoff lives in the summary and README.
    (output / f"common_pairs_{method}_q4_12e-7.parquet").unlink(missing_ok=True)
    (output / f"common_pairs_{method}_q4_12e-7.csv").unlink(missing_ok=True)
    parquet.unlink(missing_ok=True)
    csv.unlink(missing_ok=True)
    with duckdb.connect(str(database)) as connection:
        connection.execute("SET preserve_insertion_order=false")
        connection.execute("SET threads=16")
        adjustment = "storey_q_value" if method == "storey" else "bh_adjusted_p_value"
        for model in ("model0", "model1"):
            print(f"Common comparison: selecting {model} pair IDs", flush=True)
            adjusted = _quote(runs[model]["root"] / "adjusted" / "*.parquet")
            connection.execute(
                f"CREATE OR REPLACE TEMP TABLE selected_{model} AS "
                f"SELECT pair_id FROM read_parquet({adjusted}) "
                f"WHERE {adjustment} <= {cutoff!r}"
            )
        print("Common comparison: intersecting Model 0 and Model 1", flush=True)
        connection.execute(
            "CREATE OR REPLACE TEMP TABLE candidate_ids AS "
            "SELECT model0.pair_id FROM selected_model0 model0 "
            "JOIN selected_model1 model1 USING (pair_id)"
        )
        print("Common comparison: applying Model 2 cutoff", flush=True)
        model2_adjusted = _quote(runs["model2"]["root"] / "adjusted" / "*.parquet")
        connection.execute(
            "CREATE OR REPLACE TEMP TABLE common_ids AS "
            "SELECT candidate.pair_id FROM candidate_ids candidate "
            f"JOIN read_parquet({model2_adjusted}) adjusted USING (pair_id) "
            f"WHERE adjusted.{adjustment} <= {cutoff!r}"
        )
        common_count = connection.execute("SELECT count(*) FROM common_ids").fetchone()[0]
        print(f"Common comparison: {common_count} shared pairs; loading diagnostics", flush=True)
        for model in MODELS:
            connection.execute(
                f"CREATE OR REPLACE TEMP TABLE {model} AS "
                + _diagnostic_view_sql(
                    runs[model], model, method, cutoff, pair_relation="common_ids"
                )
            )
        model_columns = []
        for model in MODELS:
            model_columns.extend(
                f"{model}.{model}_{name}"
                for name in (
                    "coefficient", "standard_error", "statistic", "raw_p_value",
                    "bh_adjusted_p_value", "storey_q_value", "residual_sum_squares",
                    "aic", "bic", "adjusted_r_squared", "shapiro_w",
                    "shapiro_p_value", "shapiro_bh_q_value",
                    "shapiro_storey_q_value",
                )
            )
        select = f"""
            SELECT model0.pair_id, model0.source_id, model0.target_id,
                   model0.Genefrom, model0.Geneto,
                   model0.source_is_reference_seed, model0.target_is_reference_seed,
                   {', '.join(model_columns)},
                   CASE WHEN model0.model0_aic < model1.model1_aic AND model0.model0_aic < model2.model2_aic THEN 'model0'
                        WHEN model1.model1_aic < model0.model0_aic AND model1.model1_aic < model2.model2_aic THEN 'model1'
                        WHEN model2.model2_aic < model0.model0_aic AND model2.model2_aic < model1.model1_aic THEN 'model2'
                        ELSE 'tie' END AS best_aic,
                   CASE WHEN model0.model0_bic < model1.model1_bic AND model0.model0_bic < model2.model2_bic THEN 'model0'
                        WHEN model1.model1_bic < model0.model0_bic AND model1.model1_bic < model2.model2_bic THEN 'model1'
                        WHEN model2.model2_bic < model0.model0_bic AND model2.model2_bic < model1.model1_bic THEN 'model2'
                        ELSE 'tie' END AS best_bic,
                   CASE WHEN model0.model0_adjusted_r_squared > model1.model1_adjusted_r_squared AND model0.model0_adjusted_r_squared > model2.model2_adjusted_r_squared THEN 'model0'
                        WHEN model1.model1_adjusted_r_squared > model0.model0_adjusted_r_squared AND model1.model1_adjusted_r_squared > model2.model2_adjusted_r_squared THEN 'model1'
                        WHEN model2.model2_adjusted_r_squared > model0.model0_adjusted_r_squared AND model2.model2_adjusted_r_squared > model1.model1_adjusted_r_squared THEN 'model2'
                        ELSE 'tie' END AS best_adjusted_r_squared
            FROM model0 JOIN model1 USING (pair_id) JOIN model2 USING (pair_id)
        """
        # DuckDB qualifies duplicate source column names in a joined relation. Aliasing
        # the relation once produces stable, readable output names.
        print("Common comparison: writing combined tables", flush=True)
        connection.execute("CREATE OR REPLACE TABLE common AS " + select)
        connection.execute(
            f"COPY common TO {_quote(parquet)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 131072)"
        )
        connection.execute(f"COPY common TO {_quote(csv)} (HEADER, DELIMITER ',')")
        row = connection.execute("""
            SELECT count(*),
                   count(*) FILTER (WHERE model0_shapiro_p_value IS NULL),
                   count(*) FILTER (WHERE model1_shapiro_p_value IS NULL),
                   count(*) FILTER (WHERE model2_shapiro_p_value IS NULL)
            FROM common
        """).fetchone()
    database.unlink()
    summary = dict(
        adjustment_method=method,
        common_cutoff=cutoff,
        common_directed_pairs=int(row[0]),
        missing_residual_normality=dict(
            model0=int(row[1]), model1=int(row[2]), model2=int(row[3])
        ),
        parquet=str(parquet.relative_to(output)),
        csv=str(csv.relative_to(output)),
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _model1_components(run: dict, method: str, output: Path) -> dict:
    root = run["root"]
    source = (
        root / "model_comparison" / "residual_normality"
        / f"significant_pairs_{method}_with_normality.parquet"
    )
    if not source.is_file():
        raise FileNotFoundError(source)
    edges = pd.read_parquet(source)
    n = len(run["genes"])
    row = np.r_[edges.source_id.to_numpy(), edges.target_id.to_numpy()]
    column = np.r_[edges.target_id.to_numpy(), edges.source_id.to_numpy()]
    graph = coo_matrix((np.ones(len(row), dtype=np.int8), (row, column)), shape=(n, n))
    count, labels = connected_components(graph.tocsr(), directed=False)
    sizes = np.bincount(labels, minlength=count)
    gene_names = run["genes"].gene.astype(str).to_numpy()
    order = sorted(
        range(count), key=lambda label: (-int(sizes[label]), gene_names[labels == label].min())
    )
    rank = np.empty(count, dtype=np.int64)
    rank[np.asarray(order)] = np.arange(1, count + 1)
    component_id = rank[labels]
    component_size = sizes[labels]
    if not np.array_equal(component_id[edges.source_id], component_id[edges.target_id]):
        raise ValueError("A selected edge crosses weak-component labels.")
    edges.insert(0, "component_id", component_id[edges.source_id])
    edges.insert(1, "component_size", component_size[edges.source_id])
    edges = edges.sort_values(
        ["component_id", "storey_q_value", "raw_p_value", "pair_id"], kind="stable"
    )
    edge_parquet = output / f"model1_{method}_automatic_edges_with_components.parquet"
    edge_csv = output / f"model1_{method}_automatic_edges_with_components.csv"
    edges.to_parquet(edge_parquet, index=False, compression="zstd")
    edges.to_csv(edge_csv, index=False)

    genes = run["genes"].copy()
    genes.insert(0, "component_id", component_id)
    genes.insert(1, "component_size", component_size)
    incident = np.zeros(n, dtype=bool)
    incident[edges.source_id] = True
    incident[edges.target_id] = True
    genes["has_significant_connection"] = incident
    component_edges = edges.groupby("component_id").size()
    component_seeds = genes.groupby("component_id").reference_seed.sum()
    genes["component_directed_connections"] = genes.component_id.map(component_edges).fillna(0).astype(int)
    genes["component_reference_seed_genes"] = genes.component_id.map(component_seeds).astype(int)
    genes = genes.sort_values(["component_id", "gene"], kind="stable")
    gene_csv = output / f"model1_{method}_automatic_gene_components.csv"
    genes.to_csv(gene_csv, index=False)
    return dict(
        components=int(count),
        largest_component_nodes=int(sizes.max()),
        directed_connections=len(edges),
        edge_parquet=str(edge_parquet.relative_to(output)),
        edge_csv=str(edge_csv.relative_to(output)),
        gene_components_csv=str(gene_csv.relative_to(output)),
    )


def package(
    paths: dict[str, Path], output: Path, method: str = "storey",
    common_cutoff: float = 4.12e-7,
) -> Path:
    if method not in {"bh", "storey"}:
        raise ValueError("method must be bh or storey")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs = _load_runs(paths, method)
    marker_counts = _marker_lists(runs, method, output)
    common = _common_pairs(runs, method, common_cutoff, output)
    components = _model1_components(runs["model1"], method, output)
    summary = dict(
        adjustment_method=method,
        automatic_cutoffs={model: run["cutoff"] for model, run in runs.items()},
        marker_files=len(marker_counts),
        common_pairs=common,
        model1_components=components,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# Genome-model follow-up exports\n\n"
        "`marker_lists_automatic_cutoffs/` contains the three marker-gene lists for "
        "each model at that model's own automatic cutoff. Incoming means neighbor to "
        "marker; outgoing means marker to neighbor. The earlier fixed-q marker file can "
        "be empty even when a marker belongs to the largest component: component membership "
        "describes reachability through paths and does not imply a direct edge at a stricter "
        "cutoff. `automatic_marker_overlap.csv` tests whether Model 1's directed marker "
        "connections are subsets of the corresponding Model 0 and Model 2 lists.\n\n"
        f"`common_pairs_{method}_shared_cutoff` contains directed pairs significant in all "
        f"three models at the shared {method} q-value cutoff {common_cutoff:g}, with each "
        "model's coefficients, p/q-values, AIC, BIC, adjusted R-squared, and available "
        "residual-normality diagnostics. `common_pairs_summary.json` reports whether any "
        "normality values are unavailable because the pair lay outside a model's original "
        "automatic diagnostic family.\n\n"
        f"`model1_{method}_automatic_edges_with_components` contains every Model 1 "
        "connection selected at its automatic cutoff. Components are weak components, "
        "ranked by decreasing number of genes, with Component 1 largest. The gene-component "
        "CSV includes all retained genes, including isolated genes, and is the authoritative "
        "file for locating reference genes that do not occur in the edge table.\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        parser.add_argument(f"--{model}", type=Path, required=True)
    parser.add_argument("--method", choices=("bh", "storey"), default="storey")
    parser.add_argument("--common-cutoff", type=float, default=4.12e-7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = package(
        {model: getattr(args, model) for model in MODELS},
        args.output,
        args.method,
        args.common_cutoff,
    )
    print(result)


if __name__ == "__main__":
    main()
