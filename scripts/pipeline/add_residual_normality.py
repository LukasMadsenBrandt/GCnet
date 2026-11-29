#!/usr/bin/env python3
"""Add multiplicity-adjusted Shapiro residual diagnostics to model exports."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import shapiro

from gene_analysis.analysis.fdr import QuadraticInteraction, benjamini_hochberg
from gene_analysis.analysis.storey import bootstrap_pi0, storey_qvalues
from gene_analysis.pipeline.fdr import input_fingerprint, load_samples
from gene_analysis.pipeline.runner import PipelineConfig


def _quote(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _safe_name(gene: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in gene)


def _selected_pairs(run_directory: Path, methods: list[str]) -> pd.DataFrame:
    paths = [run_directory / "model_comparison" / f"significant_pairs_{method}.parquet"
             for method in methods]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing significant-pair exports: {missing}")
    files = "[" + ",".join(_quote(path) for path in paths) + "]"
    with duckdb.connect() as connection:
        return connection.execute(f"""
            SELECT pair_id, min(source_id)::BIGINT AS source_id,
                   min(target_id)::BIGINT AS target_id
            FROM read_parquet({files})
            GROUP BY pair_id
            ORDER BY pair_id
        """).fetchdf()


def _write_augmented_exports(run_directory: Path, normality: Path,
                             methods: list[str], markers: list[str]) -> list[str]:
    output = run_directory / "model_comparison" / "residual_normality"
    output.mkdir(parents=True, exist_ok=True)
    written = []
    with duckdb.connect() as connection:
        for method in methods:
            source = run_directory / "model_comparison" / f"significant_pairs_{method}.parquet"
            destination = output / f"significant_pairs_{method}_with_normality.parquet"
            connection.execute(f"""
                COPY (
                  SELECT s.*, n.shapiro_w, n.shapiro_p_value,
                         n.shapiro_bh_q_value, n.shapiro_storey_q_value
                  FROM read_parquet({_quote(source)}) s
                  JOIN read_parquet({_quote(normality)}) n USING (pair_id)
                ) TO {_quote(destination)} (FORMAT PARQUET, COMPRESSION ZSTD)
            """)
            written.append(str(destination))
            for marker in markers:
                marker_path = output / f"marker_{_safe_name(marker)}_{method}_with_normality.parquet"
                escaped = marker.replace("'", "''")
                connection.execute(f"""
                    COPY (
                      SELECT * FROM read_parquet({_quote(destination)})
                      WHERE Genefrom = '{escaped}' OR Geneto = '{escaped}'
                      ORDER BY bh_adjusted_p_value, raw_p_value, pair_id
                    ) TO {_quote(marker_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
                """)
                written.append(str(marker_path))
                marker_csv = marker_path.with_suffix(".csv")
                connection.execute(f"""
                    COPY (SELECT * FROM read_parquet({_quote(marker_path)}))
                    TO {_quote(marker_csv)} (HEADER, DELIMITER ',')
                """)
                written.append(str(marker_csv))
    return written


def run(config_path: Path, run_directory: Path, backend: str, batch_size: int,
        methods: list[str], markers: list[str]) -> dict:
    config = PipelineConfig.from_yaml(config_path)
    config = replace(config, analysis=replace(config.analysis, backend=backend))
    values, times, genes, subset, _missing = load_samples(config)
    _specification, fingerprint = input_fingerprint(config, values, times, genes, subset)
    manifest = json.loads((run_directory / "manifest.json").read_text(encoding="utf-8"))
    if fingerprint != manifest["fingerprint"]:
        raise ValueError("Config/input fingerprint does not match the completed genome run.")

    pairs = _selected_pairs(run_directory, methods)
    diagnostic_directory = run_directory / "model_comparison" / "residual_normality" / "parts"
    diagnostic_directory.mkdir(parents=True, exist_ok=True)
    model = None
    for start in range(0, len(pairs), batch_size):
        stop = min(start + batch_size, len(pairs))
        path = diagnostic_directory / f"part-{start:012d}.parquet"
        if path.exists():
            if len(pd.read_parquet(path, columns=["pair_id"])) != stop - start:
                raise ValueError(f"Incomplete normality checkpoint: {path}")
            continue
        if model is None:
            model = QuadraticInteraction(
                values, times, backend=backend, gpu_device=config.execution.gpu_device,
                model=config.analysis.interaction_model,
            )
        batch = pairs.iloc[start:stop]
        residuals = model.residuals(
            batch["source_id"].to_numpy(), batch["target_id"].to_numpy()
        )
        statistics = np.full(len(batch), np.nan)
        p_values = np.full(len(batch), np.nan)
        for index, residual in enumerate(residuals):
            if np.isfinite(residual).all():
                result = shapiro(residual)
                statistics[index], p_values[index] = result.statistic, result.pvalue
        temporary = path.with_suffix(".parquet.tmp")
        pd.DataFrame({
            "pair_id": batch["pair_id"].to_numpy(),
            "shapiro_w": statistics,
            "shapiro_p_value": p_values,
        }).to_parquet(temporary, index=False, compression="snappy")
        temporary.replace(path)
        print(f"Residual normality: {stop}/{len(pairs)} ({100*stop/len(pairs):.1f}%)", flush=True)

    parts = sorted(diagnostic_directory.glob("part-*.parquet"))
    frame = pd.concat((pd.read_parquet(path) for path in parts), ignore_index=True)
    if len(frame) != len(pairs) or frame["pair_id"].nunique() != len(pairs):
        raise ValueError("Normality checkpoints do not cover the selected-pair family exactly once.")
    p_values = frame["shapiro_p_value"].to_numpy()
    bh = benjamini_hochberg(p_values)
    try:
        storey, estimate = storey_qvalues(p_values, bh_adjusted=bh)
    except ValueError as error:
        if "smaller than the lambda range" not in str(error):
            raise
        valid = np.isfinite(p_values)
        safe = np.where(valid, p_values, 1.0)
        fallback_lambda = min(0.5, float(safe.max()) / 2)
        estimate = bootstrap_pi0(safe, lambdas=[fallback_lambda])
        estimate.update(
            failed_tests_as_p_one=int((~valid).sum()),
            pi0_sensitivity_excluding_failed_tests=None,
            pfdr=False,
            local_fdr_computed=False,
            fallback_reason="normality p-value range did not reach the standard lambda grid",
        )
        storey = bh * estimate["pi0"]
    frame["shapiro_bh_q_value"] = bh
    frame["shapiro_storey_q_value"] = storey
    normality = run_directory / "model_comparison" / "residual_normality" / "residual_normality.parquet"
    frame.to_parquet(normality, index=False, compression="zstd")
    written = _write_augmented_exports(run_directory, normality, methods, markers)
    summary = {
        "schema": 1,
        "genome_run_fingerprint": fingerprint,
        "interaction_model": config.analysis.interaction_model,
        "family": "union of reported significant pairs from " + ", ".join(methods),
        "tests": len(frame),
        "failed_tests": int(frame["shapiro_p_value"].isna().sum()),
        "shapiro_null_hypothesis": "the full-model residuals are normally distributed",
        "interpretation": (
            "A small adjusted value is evidence against residual normality. A large value "
            "does not prove normality. These are post-selection model diagnostics."
        ),
        "storey": estimate,
        "normality_table": str(normality),
        "augmented_exports": written,
    }
    summary_path = normality.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (normality.parent / "README.md").write_text(
        "# Residual normality diagnostics\n\n"
        "This directory adds Shapiro-Wilk residual diagnostics to the reported "
        "significant connections for one interaction model. The correction family "
        "is the union of connections selected by the configured BH and Storey "
        "interaction adjustments. Each connection is tested once.\n\n"
        "- `shapiro_w` is the Shapiro-Wilk statistic.\n"
        "- `shapiro_p_value` tests the null hypothesis that the full-model residuals "
        "are normally distributed.\n"
        "- `shapiro_bh_q_value` and `shapiro_storey_q_value` adjust that separate "
        "family of normality tests.\n\n"
        "A small normality q-value is evidence against normally distributed residuals. "
        "A large value means that this diagnostic did not detect non-normality; it does "
        "not prove that the residuals are normal. These are post-selection model "
        "diagnostics and do not alter the interaction q-values. Marker CSV files are "
        "convenience subsets of the globally adjusted model-level family.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=["cpu_numpy", "gpu_cuda"], default="gpu_cuda")
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--methods", nargs="+", choices=["bh", "storey"], default=["bh", "storey"])
    parser.add_argument("--markers", nargs="+", default=["ZEB2", "ZBTB18", "MECP2"])
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    result = run(args.config, args.run_dir, args.backend, args.batch_size,
                 args.methods, args.markers)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
