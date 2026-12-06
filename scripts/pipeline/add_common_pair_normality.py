#!/usr/bin/env python3
"""Recompute residual-normality diagnostics over a shared model-pair family."""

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


MODELS = ("model0", "model1", "model2")
NORMALITY_COLUMNS = (
    "shapiro_w", "shapiro_p_value", "shapiro_bh_q_value",
    "shapiro_storey_q_value",
)


def _quote(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _root(path: Path) -> Path:
    path = path.resolve()
    return path / "genome_fdr" if (path / "genome_fdr").is_dir() else path


def _adjust(p_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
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
    return bh, storey, estimate


def _compute_model(
    model_name: str,
    config_path: Path,
    run_directory: Path,
    pairs: pd.DataFrame,
    output: Path,
    backend: str,
    batch_size: int,
) -> tuple[Path, dict]:
    config = PipelineConfig.from_yaml(config_path)
    if config.analysis.interaction_model != model_name:
        raise ValueError(
            f"{config_path} uses {config.analysis.interaction_model}, expected {model_name}."
        )
    config = replace(config, analysis=replace(config.analysis, backend=backend))
    values, times, genes, subset, _missing = load_samples(config)
    _specification, fingerprint = input_fingerprint(
        config, values, times, genes, subset
    )
    manifest = json.loads((run_directory / "manifest.json").read_text())
    if fingerprint != manifest["fingerprint"]:
        raise ValueError(
            f"Config/input fingerprint does not match the completed {model_name} run."
        )

    model_output = output / "common_residual_normality" / model_name
    parts = model_output / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    interaction = None
    for start in range(0, len(pairs), batch_size):
        stop = min(start + batch_size, len(pairs))
        path = parts / f"part-{start:012d}.parquet"
        if path.exists():
            checkpoint = pd.read_parquet(path, columns=["pair_id"])
            if len(checkpoint) != stop - start:
                raise ValueError(f"Incomplete checkpoint: {path}")
            continue
        if interaction is None:
            interaction = QuadraticInteraction(
                values,
                times,
                backend=backend,
                gpu_device=config.execution.gpu_device,
                model=model_name,
            )
        batch = pairs.iloc[start:stop]
        residuals = interaction.residuals(
            batch.source_id.to_numpy(), batch.target_id.to_numpy()
        )
        statistics = np.full(len(batch), np.nan)
        p_values = np.full(len(batch), np.nan)
        for index, residual in enumerate(residuals):
            if np.isfinite(residual).all():
                result = shapiro(residual)
                statistics[index], p_values[index] = result.statistic, result.pvalue
        temporary = path.with_suffix(".parquet.tmp")
        pd.DataFrame(
            {
                "pair_id": batch.pair_id.to_numpy(),
                "shapiro_w": statistics,
                "shapiro_p_value": p_values,
            }
        ).to_parquet(temporary, index=False, compression="snappy")
        temporary.replace(path)
        print(
            f"Common normality {model_name}: {stop}/{len(pairs)} "
            f"({100*stop/len(pairs):.1f}%)",
            flush=True,
        )

    frame = pd.concat(
        (pd.read_parquet(path) for path in sorted(parts.glob("part-*.parquet"))),
        ignore_index=True,
    )
    if len(frame) != len(pairs) or frame.pair_id.nunique() != len(pairs):
        raise ValueError(f"{model_name} checkpoints do not cover the common family once.")
    bh, storey, estimate = _adjust(frame.shapiro_p_value.to_numpy())
    frame["shapiro_bh_q_value"] = bh
    frame["shapiro_storey_q_value"] = storey
    destination = model_output / "residual_normality.parquet"
    frame.to_parquet(destination, index=False, compression="zstd")
    summary = dict(
        model=model_name,
        interaction_run_fingerprint=fingerprint,
        family="directed pairs significant in all three models at the shared cutoff",
        tests=len(frame),
        failed_tests=int(frame.shapiro_p_value.isna().sum()),
        storey=estimate,
    )
    (model_output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return destination, summary


def _augment_common(
    common: Path, normality: dict[str, Path], output: Path
) -> tuple[Path, Path]:
    parquet = output / f"{common.stem}_with_common_normality.parquet"
    csv = output / f"{common.stem}_with_common_normality.csv"
    parquet.unlink(missing_ok=True)
    csv.unlink(missing_ok=True)
    joins = []
    columns = []
    for model in MODELS:
        alias = f"n{model[-1]}"
        joins.append(
            f"JOIN read_parquet({_quote(normality[model])}) {alias} USING (pair_id)"
        )
        columns.extend(
            f"{alias}.{column} AS {model}_{column}" for column in NORMALITY_COLUMNS
        )
    with duckdb.connect() as connection:
        available = {
            row[0]
            for row in connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet({_quote(common)})"
            ).fetchall()
        }
        excluded = [
            f"{model}_{column}"
            for model in MODELS
            for column in NORMALITY_COLUMNS
            if f"{model}_{column}" in available
        ]
        common_columns = (
            f"common.* EXCLUDE ({', '.join(excluded)})" if excluded else "common.*"
        )
        query = f"""
            SELECT {common_columns}, {', '.join(columns)}
            FROM read_parquet({_quote(common)}) common
            {' '.join(joins)}
            ORDER BY pair_id
        """
        connection.execute(
            f"COPY ({query}) TO {_quote(parquet)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 131072)"
        )
        connection.execute(
            f"COPY (SELECT * FROM read_parquet({_quote(parquet)})) "
            f"TO {_quote(csv)} (HEADER, DELIMITER ',')"
        )
    return parquet, csv


def run(
    common: Path,
    configs: dict[str, Path],
    runs: dict[str, Path],
    output: Path,
    backend: str,
    batch_size: int,
) -> dict:
    output = output.resolve()
    common = common.resolve()
    pairs = pd.read_parquet(common, columns=["pair_id", "source_id", "target_id"])
    if pairs.pair_id.nunique() != len(pairs):
        raise ValueError("Common-pair table contains duplicate pair IDs.")
    normality, summaries = {}, {}
    for model in MODELS:
        path, summary = _compute_model(
            model,
            configs[model],
            _root(runs[model]),
            pairs,
            output,
            backend,
            batch_size,
        )
        normality[model] = path
        summaries[model] = summary
    parquet, csv = _augment_common(common, normality, output)
    result = dict(
        family_tests=len(pairs),
        family="same common directed-pair family for each model",
        models=summaries,
        augmented_parquet=str(parquet),
        augmented_csv=str(csv),
    )
    (output / "common_normality_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    for model in MODELS:
        parser.add_argument(f"--{model}-config", type=Path, required=True)
        parser.add_argument(f"--{model}-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu_numpy", "gpu_cuda"), default="gpu_cuda")
    parser.add_argument("--batch-size", type=int, default=32768)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    result = run(
        args.common,
        {model: getattr(args, f"{model}_config") for model in MODELS},
        {model: getattr(args, f"{model}_run") for model in MODELS},
        args.output,
        args.backend,
        args.batch_size,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
