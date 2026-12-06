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


def _covering_pair_sample(genes: int, pairs: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return unique directed pairs covering every gene in both positions."""
    if genes < 3:
        raise ValueError("Need at least three genes for a covering directed-pair sample.")
    if pairs < 2 * genes:
        raise ValueError("pairs must be at least twice the gene count to guarantee coverage.")
    total = genes * (genes - 1)
    if pairs > total:
        raise ValueError("pairs exceeds the number of unique directed non-self pairs.")

    source = np.arange(genes, dtype=np.int64)
    initial_source = np.concatenate((source, source))
    initial_target = np.concatenate(((source + 1) % genes, (source - 1) % genes))
    selected = {
        int(left * genes + right)
        for left, right in zip(initial_source, initial_target)
    }
    generator = np.random.default_rng(seed)
    while len(selected) < pairs:
        needed = pairs - len(selected)
        left = generator.integers(0, genes, size=max(needed * 2, 1024), dtype=np.int64)
        right = generator.integers(0, genes - 1, size=len(left), dtype=np.int64)
        right += right >= left
        for pair in left * genes + right:
            selected.add(int(pair))
            if len(selected) == pairs:
                break
    encoded = np.fromiter(selected, dtype=np.int64, count=pairs)
    return encoded // genes, encoded % genes


def run_pilot(
    expression_file: Path,
    seed_file: Path,
    output: Path,
    pairs: int,
    seed: int,
) -> Path:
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
    seed_names = {
        value.strip()
        for value in seed_file.read_text(encoding="utf-8").splitlines()
        if value.strip()
    }
    source_names = set(raw.index.astype(str))

    duplicated = raw.index.duplicated(keep=False)
    duplicated_identifiers = sorted(set(raw.index[duplicated].astype(str)))
    raw = raw.loc[~duplicated]
    raw = raw.loc[(raw > 0).all(axis=1)]
    constant_profile = raw.nunique(axis=1) == 1
    constant_profile_identifiers = sorted(raw.index[constant_profile].astype(str))
    raw = raw.loc[~constant_profile]
    if len(raw) < 2:
        raise ValueError("Need at least two unambiguously identified, universally detected genes.")

    values = raw.to_numpy(float).T
    profile_hash = pd.util.hash_pandas_object(raw, index=False).to_numpy(np.uint64)
    profile_groups = (
        pd.DataFrame({"gene": raw.index.astype(str), "profile_hash": profile_hash})
        .groupby("profile_hash", sort=False).gene.agg(list)
    )
    identical_profile_groups = [
        sorted(group) for group in profile_groups if len(group) > 1
    ]
    identical_profile_groups.sort(key=lambda group: (-len(group), group))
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

    source, target = _covering_pair_sample(len(raw), pairs, seed)
    identical_profile_pair = profile_hash[source] == profile_hash[target]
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
        "every_gene_covered_as_predictor": bool(
            np.array_equal(np.unique(source), np.arange(len(raw)))
        ),
        "every_gene_covered_as_target": bool(
            np.array_equal(np.unique(target), np.arange(len(raw)))
        ),
        "excluded_source_rows_with_duplicated_identifier": int(duplicated.sum()),
        "excluded_duplicated_identifiers": duplicated_identifiers,
        "excluded_constant_profile_identifiers": constant_profile_identifiers,
        "identical_expression_profile_groups": identical_profile_groups,
        "genes_in_identical_expression_profile_groups": int(sum(
            len(group) for group in identical_profile_groups
        )),
        "sampled_pairs_with_identical_expression_profiles": int(
            identical_profile_pair.sum()
        ),
        "seed_mapping": {
            "identifiers_in_seed_file": len(seed_names),
            "identifiers_present_in_raw_table": len(seed_names & source_names),
            "identifiers_absent_from_raw_table": len(seed_names - source_names),
            "identifiers_in_pilot_family": len(seed_names & set(raw.index.astype(str))),
        },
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
        "primary_preprocessing_comparison": ["log_raw", "log1p_raw"],
        "depth_sensitivity_preprocessing": [
            "log_sample_local_library_scaled", "old_deseq_log1p_on_fixed_family"
        ],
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
            coefficient, standard_error, statistic, p_value = model.fit(
                source, target
            )
            valid = np.isfinite(p_value)
            finite = p_value[valid]
            predictor_valid = np.asarray(model.predictor_valid)
            invalid_predictor_pairs = int((~predictor_valid[source]).sum())
            identical_failed_pairs = int((~valid & identical_profile_pair).sum())
            stored[model_name][preprocessing] = p_value
            stored[model_name][preprocessing + "_coefficient"] = coefficient
            stored[model_name][preprocessing + "_standard_error"] = standard_error
            result["models"][model_name][preprocessing] = {
                "valid_pairs": int(valid.sum()),
                "failed_pairs": int((~valid).sum()),
                "failed_pairs_from_rank_deficient_predictor": invalid_predictor_pairs,
                "failed_pairs_with_identical_expression_profiles": identical_failed_pairs,
                "remaining_failed_pairs_after_known_causes": int(
                    (~valid).sum() - invalid_predictor_pairs - identical_failed_pairs
                ),
                "zero_p_values": int((finite == 0).sum()),
                "smallest_positive_p_value": float(finite[finite > 0].min()),
                "p_value_quantiles": dict(zip(
                    ("minimum", "q001", "q01", "q05", "median", "q95", "maximum"),
                    map(float, np.quantile(finite, [0, 0.001, 0.01, 0.05, 0.5, 0.95, 1])),
                )),
                "raw_p_at_or_below": {
                    str(threshold): int((finite <= threshold).sum())
                    for threshold in thresholds
                },
                "valid_predictor_designs": int(predictor_valid.sum()),
                "rank_deficient_predictor_designs": int(
                    (~predictor_valid).sum()
                ),
            }

        baseline = stored[model_name]["log_raw"]
        baseline_coefficient = stored[model_name]["log_raw_coefficient"]
        baseline_standard_error = stored[model_name]["log_raw_standard_error"]
        comparisons = {}
        for preprocessing in matrices:
            p_value = stored[model_name][preprocessing]
            coefficient = stored[model_name][preprocessing + "_coefficient"]
            standard_error = stored[model_name][preprocessing + "_standard_error"]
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
                "spearman_coefficient_rank": float(spearmanr(
                    baseline_coefficient[common], coefficient[common]
                ).statistic),
                "median_absolute_coefficient_difference": float(np.median(np.abs(
                    baseline_coefficient[common] - coefficient[common]
                ))),
                "spearman_standard_error_rank": float(spearmanr(
                    baseline_standard_error[common], standard_error[common]
                ).statistic),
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
    parser.add_argument(
        "--seed-file", type=Path, default=Path("Data/Kutsche/unique_genes.txt")
    )
    parser.add_argument("--pairs", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=20_261_206)
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/pipeline/kutsche_preprocessing_audit/preprocessing_pilot.json"),
    )
    args = parser.parse_args()
    print(run_pilot(
        args.expression_file, args.seed_file, args.output, args.pairs, args.seed
    ))


if __name__ == "__main__":
    main()
