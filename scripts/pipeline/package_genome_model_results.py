#!/usr/bin/env python3
"""Build a compact CSV/Excel review package for three genome model runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import duckdb
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill


MODELS = ("model0", "model1", "model2")
METHODS = ("bh", "storey")
MARKERS = ("ZEB2", "ZBTB18", "MECP2")
FIXED_Q = 1e-7


def _root(path: Path) -> Path:
    return path / "genome_fdr" if (path / "genome_fdr").is_dir() else path


def _normality_summary(model: str, root: Path) -> dict:
    path = root / "model_comparison/residual_normality/residual_normality.parquet"
    with duckdb.connect() as connection:
        row = connection.execute(f"""
            SELECT count(*) AS tests,
                   count(*) FILTER (WHERE shapiro_p_value <= .05) AS raw_p_le_005,
                   count(*) FILTER (WHERE shapiro_bh_q_value <= .05) AS bh_q_le_005,
                   count(*) FILTER (WHERE shapiro_bh_q_value <= .01) AS bh_q_le_001,
                   count(*) FILTER (WHERE shapiro_storey_q_value <= .05) AS storey_q_le_005,
                   count(*) FILTER (WHERE shapiro_storey_q_value <= .01) AS storey_q_le_001,
                   approx_quantile(shapiro_w, .01), approx_quantile(shapiro_w, .05),
                   approx_quantile(shapiro_w, .5), approx_quantile(shapiro_w, .95),
                   approx_quantile(shapiro_w, .99)
            FROM read_parquet(?)
        """, [str(path)]).fetchone()
    names = ("tests", "raw_p_le_005", "bh_q_le_005", "bh_q_le_001",
             "storey_q_le_005", "storey_q_le_001", "w_q01", "w_q05",
             "w_median", "w_q95", "w_q99")
    result = dict(model=model, **dict(zip(names, row)))
    for name in ("raw_p_le_005", "bh_q_le_005", "bh_q_le_001",
                 "storey_q_le_005", "storey_q_le_001"):
        result[name + "_percent"] = 100 * result[name] / result["tests"]
    return result


def _marker_summary(model: str, root: Path) -> list[dict]:
    directory = root / "model_comparison/residual_normality"
    rows = []
    with duckdb.connect() as connection:
        for method in METHODS:
            for marker in MARKERS:
                path = directory / f"marker_{marker}_{method}_with_normality.parquet"
                row = connection.execute(f"""
                    SELECT count(*),
                           count(*) FILTER (WHERE Genefrom = ?),
                           count(*) FILTER (WHERE Geneto = ?),
                           count(*) FILTER (WHERE shapiro_bh_q_value <= .05),
                           count(*) FILTER (WHERE shapiro_storey_q_value <= .05)
                    FROM read_parquet(?)
                """, [marker, marker, str(path)]).fetchone()
                rows.append(dict(
                    model=model, interaction_adjustment=method, marker=marker,
                    connections=row[0], outgoing=row[1], incoming=row[2],
                    residual_nonnormal_bh_q_le_005=row[3],
                    residual_nonnormal_storey_q_le_005=row[4],
                ))
    return rows


def _fixed_cutoff(root: Path, model: str) -> tuple[list[dict], list[dict]]:
    anchors = pd.read_csv(root / "anchor_cutoff_comparison.csv", float_precision="round_trip")
    selected = anchors[np.isclose(anchors.cutoff, FIXED_Q, rtol=1e-12, atol=0)].copy()
    if set(selected.method) != set(METHODS) or set(selected.anchor) != set(MARKERS):
        raise ValueError(f"Missing q={FIXED_Q:g} graph rows for {model}.")
    marker_rows = selected.to_dict("records")
    for row in marker_rows:
        row["model"] = model
    global_columns = [
        "method", "cutoff", "directed_connections", "undirected_pairs",
        "genes_with_connections", "eligible_genes", "largest_component_nodes",
        "directed_edges_times_cutoff", "reference_seed_genes",
        "connected_seed_genes", "connected_genes_outside_seed_list",
    ]
    global_rows = []
    for method in METHODS:
        row = selected[selected.method == method].iloc[0]
        result = {column: row[column] for column in global_columns}
        result["model"] = model
        result["expected_false_quantity_below_one"] = row.directed_edges_times_cutoff < 1
        global_rows.append(result)
    return global_rows, marker_rows


def _criterion_counts(path: Path, method: str, scope: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    metrics = ["best_aic", "best_bic", "best_adjusted_r_squared"]
    for metric in metrics:
        frame[metric + "_percent"] = 100 * frame[metric] / frame["common_pairs"]
    frame.insert(0, "scope", scope)
    frame.insert(0, "adjustment_method", method)
    return frame


def _recommended_marker_tables(root: Path) -> dict[str, pd.DataFrame]:
    """Return Model 1 marker neighbors at the common Storey q <= 1e-7 cutoff."""
    directory = root / "model_comparison/residual_normality"
    tables = {}
    for marker in MARKERS:
        path = directory / f"marker_{marker}_storey_with_normality.parquet"
        frame = pd.read_parquet(path)
        frame = frame[frame.storey_q_value <= FIXED_Q].copy()
        frame.insert(0, "marker", marker)
        frame.insert(
            1, "direction",
            np.where(frame.Genefrom.eq(marker), "outgoing", "incoming"),
        )
        frame.insert(
            2, "neighbor_gene",
            np.where(frame.Genefrom.eq(marker), frame.Geneto, frame.Genefrom),
        )
        frame = frame.sort_values(
            ["storey_q_value", "raw_p_value", "direction", "neighbor_gene"],
            kind="stable",
        )
        tables[f"model1_{marker}_q1e-7"] = frame
    return tables


def _format_workbook(path: Path) -> None:
    from openpyxl import load_workbook

    workbook = load_workbook(path)
    fill = PatternFill("solid", fgColor="D9EAF7")
    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.fill = fill
        for column in sheet.columns:
            values = [str(cell.value) if cell.value is not None else "" for cell in column[:200]]
            width = min(45, max(10, max(map(len, values), default=0) + 2))
            sheet.column_dimensions[column[0].column_letter].width = width
    workbook.save(path)


def package(models: dict[str, Path], comparisons: dict[str, Path], output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    roots = {model: _root(path).resolve() for model, path in models.items()}

    model_level = []
    criteria = []
    for method, directory in comparisons.items():
        level = pd.read_csv(directory / "model_level_comparison.csv")
        model_level.append(level)
        criteria.extend([
            _criterion_counts(directory / "best_model_counts_all_common_pairs.csv",
                              method, "all common significant pairs"),
            _criterion_counts(directory / "best_model_counts_common_seed_pairs.csv",
                              method, "common significant seed pairs"),
        ])
    model_level = pd.concat(model_level, ignore_index=True)
    criteria = pd.concat(criteria, ignore_index=True)
    normality = pd.DataFrame([_normality_summary(model, root) for model, root in roots.items()])
    markers = pd.DataFrame([
        row for model, root in roots.items() for row in _marker_summary(model, root)
    ])
    fixed_global, fixed_markers = [], []
    for model, root in roots.items():
        global_rows, marker_rows = _fixed_cutoff(root, model)
        fixed_global.extend(global_rows)
        fixed_markers.extend(marker_rows)
    fixed_global, fixed_markers = pd.DataFrame(fixed_global), pd.DataFrame(fixed_markers)
    recommended_markers = _recommended_marker_tables(roots["model1"])

    tables = {
        "model_level": model_level,
        "fit_criteria": criteria,
        "residual_normality": normality,
        "automatic_marker_results": markers,
        "fixed_q_1e-7_network": fixed_global,
        "fixed_q_1e-7_markers": fixed_markers,
        **recommended_markers,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    workbook = output / "genome_model_comparison.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)
    _format_workbook(workbook)
    (output / "README.md").write_text(
        "# Filtered genome model comparison\n\n"
        "All models use the same genes passing the raw-count qualification rule: at "
        "least 10 counts in at least 7 WT samples. `model_level` compares each model's "
        "automatic cutoff satisfying q times selected directed connections < 1. "
        "`fit_criteria` compares AIC, BIC and adjusted R-squared only for directed pairs "
        "significant in all three models. `residual_normality` summarizes the separate "
        "Shapiro-Wilk diagnostic family. Small adjusted normality values indicate evidence "
        "against normal residuals; large values do not prove normality. The fixed-q sheets "
        "show q <= 1e-7 for direct comparison and explicitly state whether the edge-count "
        "product remains below one. BH and Storey values are reported separately. The "
        "three `model1_*_q1e-7` tables are the recommended Storey-filtered marker lists for "
        "biological review; incoming means neighbor to marker and outgoing means marker to "
        "neighbor. They inherit normality q-values from the complete Model 1 selected-pair "
        "diagnostic family.\n",
        encoding="utf-8",
    )
    return workbook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        parser.add_argument(f"--{model}", type=Path, required=True)
    parser.add_argument("--bh-comparison", type=Path, required=True)
    parser.add_argument("--storey-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workbook = package(
        {model: getattr(args, model) for model in MODELS},
        {"bh": args.bh_comparison, "storey": args.storey_comparison},
        args.output,
    )
    print(workbook)


if __name__ == "__main__":
    main()
