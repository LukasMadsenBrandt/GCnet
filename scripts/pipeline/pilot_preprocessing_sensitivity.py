#!/usr/bin/env python3
"""Compare preprocessing choices on one deterministic sample of directed pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gene_analysis.analysis.fdr import INTERACTION_MODELS, QuadraticInteraction
from gene_analysis.analysis.preprocessing import apply_expression_preprocessing
from scripts.pipeline.export_common_raw_counts import parse_wt_samples


def run_pilot(expression_file: Path, output: Path, pairs: int, seed: int) -> Path:
    if pairs < 1:
        raise ValueError("pairs must be positive")
    header = pd.read_csv(expression_file, sep="\t", nrows=0).columns.tolist()
    metadata = parse_wt_samples(header[1:]).sort_values(
        ["Day", "Replicate", "_sample_order"], kind="stable"
    )
    columns = metadata.Sample.tolist()
    raw = pd.read_csv(
        expression_file, sep="\t", usecols=["Gene", *columns]
    ).set_index("Gene").apply(pd.to_numeric, errors="raise")
    if not np.isfinite(raw.to_numpy()).all() or (raw.to_numpy() < 0).any():
        raise ValueError("Raw WT counts must be finite and nonnegative.")
    library_totals = raw.sum(axis=0).to_numpy(float)

    duplicated = raw.index.duplicated(keep=False)
    raw = raw.loc[~duplicated]
    raw = raw.loc[(raw > 0).all(axis=1)]
    if len(raw) < 2:
        raise ValueError("Need at least two unambiguously identified, universally detected genes.")

    values = raw.to_numpy(float).T
    times = metadata.Day.to_numpy(float)
    median_library_total = float(np.median(library_totals))
    matrices = {
        "log_raw": np.log(values),
        "log1p_raw": np.log1p(values),
        "log_sample_local_library_scaled": np.log(
            values / library_totals[:, None] * median_library_total
        ),
        "old_deseq_log1p_on_fixed_family": apply_expression_preprocessing(
            raw, normalize="deseq", transform="log1p"
        ).to_numpy(float).T,
    }

    generator = np.random.default_rng(seed)
    source = generator.integers(0, len(raw), size=pairs, dtype=np.int64)
    target = generator.integers(0, len(raw) - 1, size=pairs, dtype=np.int64)
    target += target >= source
    result = {
        "schema": 1,
        "scope": (
            "one fixed deterministic pair sample from genes detected in all 35 WT samples; "
            "all rows belonging to duplicated identifiers excluded"
        ),
        "interpretation": (
            "This is a preprocessing sensitivity diagnostic. Raw-p counts from the sampled "
            "pairs are not a multiple-testing result or an estimate of the full network size."
        ),
        "genes": len(raw),
        "excluded_source_rows_with_duplicated_identifier": int(duplicated.sum()),
        "sampled_directed_pairs": pairs,
        "random_seed": seed,
        "library_total": {
            "minimum": float(library_totals.min()),
            "maximum": float(library_totals.max()),
            "maximum_over_minimum": float(library_totals.max() / library_totals.min()),
            "pearson_correlation_with_day": float(np.corrcoef(library_totals, times)[0, 1]),
        },
        "models": {},
        "comparisons_to_log_raw": {},
    }

    stored = {}
    thresholds = (1e-8, 1e-7, 1e-6, 1e-5, 0.001, 0.01, 0.05)
    for model_name in INTERACTION_MODELS:
        result["models"][model_name] = {}
        stored[model_name] = {}
        for preprocessing, matrix in matrices.items():
            model = QuadraticInteraction(
                matrix, times, backend="cpu_numpy", model=model_name
            )
            _coefficient, _standard_error, _statistic, p_value = model.fit(
                source, target
            )
            valid = np.isfinite(p_value)
            finite = p_value[valid]
            stored[model_name][preprocessing] = p_value
            result["models"][model_name][preprocessing] = {
                "valid_pairs": int(valid.sum()),
                "failed_pairs": int((~valid).sum()),
                "p_value_quantiles": dict(zip(
                    ("minimum", "q001", "q01", "q05", "median", "q95", "maximum"),
                    map(float, np.quantile(finite, [0, 0.001, 0.01, 0.05, 0.5, 0.95, 1])),
                )),
                "raw_p_at_or_below": {
                    str(threshold): int((finite <= threshold).sum())
                    for threshold in thresholds
                },
                "valid_predictor_designs": int(np.asarray(model.predictor_valid).sum()),
                "rank_deficient_predictor_designs": int(
                    (~np.asarray(model.predictor_valid)).sum()
                ),
            }

        baseline = stored[model_name]["log_raw"]
        comparisons = {}
        for preprocessing, p_value in stored[model_name].items():
            common = np.isfinite(baseline) & np.isfinite(p_value)
            baseline_safe = np.maximum(baseline[common], np.finfo(float).tiny)
            candidate_safe = np.maximum(p_value[common], np.finfo(float).tiny)
            comparisons[preprocessing] = {
                "common_valid_pairs": int(common.sum()),
                "spearman_p_value_rank": float(
                    spearmanr(baseline[common], p_value[common]).statistic
                ),
                "median_absolute_difference_neg_log10_p": float(np.median(np.abs(
                    -np.log10(baseline_safe) + np.log10(candidate_safe)
                ))),
                "raw_p_le_1e-6_disagreements": int(np.count_nonzero(
                    (baseline[common] <= 1e-6) != (p_value[common] <= 1e-6)
                )),
            }
        result["comparisons_to_log_raw"][model_name] = comparisons

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expression-file", type=Path,
        default=Path("Data/Kutsche/Kutsche_Counts.txt"),
    )
    parser.add_argument("--pairs", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=20_261_206)
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/pipeline/kutsche_preprocessing_audit/preprocessing_pilot.json"),
    )
    args = parser.parse_args()
    print(run_pilot(args.expression_file, args.output, args.pairs, args.seed))


if __name__ == "__main__":
    main()
