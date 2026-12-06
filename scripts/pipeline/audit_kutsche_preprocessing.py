#!/usr/bin/env python3
"""Audit raw Kutsche counts, eligibility rules, and elementwise log transforms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gene_analysis.analysis.fdr import INTERACTION_MODELS, QuadraticInteraction
from scripts.pipeline.export_common_raw_counts import parse_wt_samples


QUANTILES = [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]


def _quantile_record(values: np.ndarray) -> dict[str, float]:
    result = np.quantile(values, QUANTILES)
    return {
        "minimum": float(result[0]),
        "q01": float(result[1]),
        "q05": float(result[2]),
        "q10": float(result[3]),
        "q25": float(result[4]),
        "median": float(result[5]),
        "q75": float(result[6]),
        "q90": float(result[7]),
        "q95": float(result[8]),
        "q99": float(result[9]),
        "maximum": float(result[10]),
    }


def _retention_row(
    name: str,
    retained: np.ndarray,
    genes: pd.Series,
    seed_mask: np.ndarray,
) -> dict[str, int | float | str]:
    selected = genes[retained].astype(str)
    return {
        "criterion": name,
        "retained_source_rows": int(retained.sum()),
        "retained_unique_gene_identifiers": int(selected.nunique()),
        "retained_seed_source_rows": int((retained & seed_mask).sum()),
        "retained_unique_seed_identifiers": int(genes[retained & seed_mask].astype(str).nunique()),
    }


def audit(expression_file: Path, seed_file: Path, output: Path) -> Path:
    expression_file = expression_file.resolve()
    seed_file = seed_file.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    header = pd.read_csv(expression_file, sep="\t", nrows=0).columns.tolist()
    if not header or header[0] != "Gene":
        raise ValueError(f"{expression_file} must have Gene as its first column.")
    metadata = parse_wt_samples(header[1:]).sort_values(
        ["Day", "Replicate", "_sample_order"], kind="stable"
    )
    wt_columns = metadata.Sample.tolist()
    frame = pd.read_csv(expression_file, sep="\t", usecols=["Gene", *wt_columns])
    genes = frame.Gene.astype(str)
    values = frame[wt_columns].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Raw WT counts must be finite and nonnegative.")

    seed_names = {
        value.strip()
        for value in seed_file.read_text(encoding="utf-8").splitlines()
        if value.strip()
    }
    seed_mask = genes.isin(seed_names).to_numpy()
    source_gene_names = set(genes)
    positive = values > 0
    observed_all = positive.all(axis=1)
    observed_any = positive.any(axis=1)
    integer_counts = bool(np.equal(values, np.floor(values)).all())

    detection = pd.DataFrame({
        "source_row": np.arange(len(frame), dtype=np.int64),
        "gene": genes,
        "is_seed_identifier": seed_mask,
        "positive_samples_total": positive.sum(axis=1),
        "minimum_raw_count": values.min(axis=1),
        "median_raw_count": np.median(values, axis=1),
        "maximum_raw_count": values.max(axis=1),
    })
    for day in range(5):
        indexes = np.flatnonzero(metadata.Day.to_numpy() == day)
        detection[f"day_{day}_positive_replicates"] = positive[:, indexes].sum(axis=1)
        detection[f"day_{day}_minimum_raw_count"] = values[:, indexes].min(axis=1)
        detection[f"day_{day}_median_raw_count"] = np.median(values[:, indexes], axis=1)
    detection.to_csv(output / "gene_detection.csv", index=False)

    seed_status = pd.DataFrame({"requested_seed_identifier": sorted(seed_names)})
    seed_status["present_in_raw_count_table"] = seed_status.requested_seed_identifier.isin(
        source_gene_names
    )
    detected_identifiers = set(genes[observed_all])
    seed_status["detected_in_every_sample"] = seed_status.requested_seed_identifier.isin(
        detected_identifiers
    )
    seed_status.to_csv(output / "seed_identifier_status.csv", index=False)

    duplicated = genes.duplicated(keep=False)
    duplicate_table = detection.loc[duplicated].copy()
    duplicate_table.insert(
        2, "rows_for_identifier", genes[duplicated].map(genes.value_counts()).to_numpy()
    )
    duplicate_table.sort_values(["gene", "source_row"], kind="stable").to_csv(
        output / "duplicate_gene_identifiers.csv", index=False
    )

    sample_rows = []
    for record in metadata.itertuples(index=False):
        index = wt_columns.index(record.Sample)
        column = values[:, index]
        sample_rows.append({
            "sample": record.Sample,
            "day": int(record.Day),
            "replicate": int(record.Replicate),
            "library_total_all_source_rows": float(column.sum()),
            "positive_source_rows": int((column > 0).sum()),
            "zero_fraction": float((column == 0).mean()),
            **{f"all_rows_{key}": value for key, value in _quantile_record(column).items()},
            **{
                f"universally_detected_{key}": value
                for key, value in _quantile_record(column[observed_all]).items()
            },
        })
    sample_qc = pd.DataFrame(sample_rows)
    sample_qc.to_csv(output / "sample_qc.csv", index=False)
    daily_sample_qc = sample_qc.groupby("day", as_index=False).agg(
        samples=("sample", "size"),
        minimum_library_total=("library_total_all_source_rows", "min"),
        mean_library_total=("library_total_all_source_rows", "mean"),
        maximum_library_total=("library_total_all_source_rows", "max"),
        library_total_standard_deviation=("library_total_all_source_rows", "std"),
        mean_positive_source_rows=("positive_source_rows", "mean"),
        mean_zero_fraction=("zero_fraction", "mean"),
    )
    daily_sample_qc.to_csv(output / "daily_sample_qc.csv", index=False)

    day_rows = []
    for day in range(5):
        indexes = np.flatnonzero(metadata.Day.to_numpy() == day)
        for group, mask in (
            ("all_source_rows", np.ones(len(frame), dtype=bool)),
            ("genes_detected_in_every_sample", observed_all),
            ("seed_rows_detected_in_every_sample", observed_all & seed_mask),
        ):
            selected = values[mask][:, indexes].ravel()
            positive_selected = selected[selected > 0]
            day_rows.append({
                "day": day,
                "group": group,
                "gene_rows": int(mask.sum()),
                "raw_measurements": int(selected.size),
                "zero_measurements": int((selected == 0).sum()),
                **{f"all_values_{key}": value for key, value in _quantile_record(selected).items()},
                **{
                    f"positive_values_{key}": value
                    for key, value in _quantile_record(positive_selected).items()
                },
            })
    pd.DataFrame(day_rows).to_csv(output / "daily_raw_count_quantiles.csv", index=False)

    retention = [
        _retention_row("positive in every one of 35 samples", observed_all, genes, seed_mask),
        _retention_row("positive in at least one sample", observed_any, genes, seed_mask),
        _retention_row("CURRENT: count >= 10 in at least 7 of 35 samples",
                       (values >= 10).sum(axis=1) >= 7, genes, seed_mask),
    ]
    current_filter = (values >= 10).sum(axis=1) >= 7
    for threshold in (1, 5, 10):
        for required in range(1, 8):
            per_day = []
            for day in range(5):
                indexes = np.flatnonzero(metadata.Day.to_numpy() == day)
                per_day.append((values[:, indexes] >= threshold).sum(axis=1) >= required)
            retained = np.logical_and.reduce(per_day)
            retention.append(_retention_row(
                f"count >= {threshold} in at least {required}/7 samples on every day",
                retained, genes, seed_mask,
            ))
    pd.DataFrame(retention).to_csv(output / "eligibility_sensitivity.csv", index=False)

    strictly_positive = values[observed_all]
    log_values = np.log(strictly_positive)
    log1p_values = np.log1p(strictly_positive)
    difference = log1p_values - log_values
    transform_summary = {
        "family": "gene rows with positive raw count in all 35 samples",
        "measurements": int(difference.size),
        "log1p_minus_log_quantiles": _quantile_record(difference.ravel()),
        "measurements_with_absolute_difference_above": {
            str(cutoff): int((difference > cutoff).sum())
            for cutoff in (0.001, 0.01, 0.05, 0.10)
        },
    }
    (output / "log_vs_log1p.json").write_text(
        json.dumps(transform_summary, indent=2) + "\n", encoding="utf-8"
    )

    model_rows = []
    time = metadata.Day.to_numpy(float)
    for transform, matrix in (("log", log_values), ("log1p", log1p_values)):
        for model_name in INTERACTION_MODELS:
            model = QuadraticInteraction(matrix.T, time, backend="cpu_numpy", model=model_name)
            valid = np.asarray(model.predictor_valid)
            model_rows.append({
                "transform": transform,
                "model": model_name,
                "parameters": model.parameters,
                "degrees_of_freedom": model.df,
                "gene_rows": len(matrix),
                "valid_predictor_designs": int(valid.sum()),
                "rank_deficient_predictor_designs": int((~valid).sum()),
                "constant_target_profiles": int((model.target_sum_squares == 0).sum()),
            })
    pd.DataFrame(model_rows).to_csv(output / "design_estimability.csv", index=False)

    duplicate_counts = genes.value_counts()
    minimum_daily_positive_replicates = np.column_stack([
        positive[:, np.flatnonzero(metadata.Day.to_numpy() == day)].sum(axis=1)
        for day in range(5)
    ]).min(axis=1)
    summary = {
        "schema": 1,
        "scope": "raw WT counts; no normalization, transformation or aggregation",
        "source_rows": len(frame),
        "source_unique_gene_identifiers": int(genes.nunique()),
        "duplicated_gene_identifiers": int((duplicate_counts > 1).sum()),
        "source_rows_with_duplicated_identifier": int(duplicated.sum()),
        "raw_counts_are_integer_valued": integer_counts,
        "wt_samples": len(wt_columns),
        "days": 5,
        "independent_biological_samples_per_day": 7,
        "seed_names_in_file": len(seed_names),
        "seed_names_present_in_source": int(len(seed_names & set(genes))),
        "seed_names_absent_from_source": int(len(seed_names - source_gene_names)),
        "source_rows_detected_in_no_samples": int((~observed_any).sum()),
        "source_rows_detected_in_every_sample": int(observed_all.sum()),
        "unique_gene_identifiers_detected_in_every_sample": int(genes[observed_all].nunique()),
        "seed_source_rows_detected_in_every_sample": int((observed_all & seed_mask).sum()),
        "unique_seed_identifiers_detected_in_every_sample": int(
            genes[observed_all & seed_mask].nunique()
        ),
        "current_filter": {
            "criterion": "raw count >= 10 in at least 7 of all 35 samples",
            "retained_source_rows": int(current_filter.sum()),
            "retained_unique_gene_identifiers": int(genes[current_filter].nunique()),
            "retained_with_no_positive_measurement_on_at_least_one_day": int(
                (current_filter & (minimum_daily_positive_replicates == 0)).sum()
            ),
            "retained_positive_in_all_35_samples": int(
                (current_filter & observed_all).sum()
            ),
            "retained_not_positive_in_all_35_samples": int(
                (current_filter & ~observed_all).sum()
            ),
        },
        "library_total_range": {
            "minimum": float(sample_qc.library_total_all_source_rows.min()),
            "maximum": float(sample_qc.library_total_all_source_rows.max()),
            "maximum_over_minimum": float(
                sample_qc.library_total_all_source_rows.max()
                / sample_qc.library_total_all_source_rows.min()
            ),
            "coefficient_of_variation": float(
                sample_qc.library_total_all_source_rows.std(ddof=1)
                / sample_qc.library_total_all_source_rows.mean()
            ),
            "pearson_correlation_with_day": float(
                sample_qc.library_total_all_source_rows.corr(sample_qc.day)
            ),
        },
        "outputs": [
            "sample_qc.csv", "daily_sample_qc.csv", "daily_raw_count_quantiles.csv",
            "eligibility_sensitivity.csv", "gene_detection.csv",
            "duplicate_gene_identifiers.csv", "seed_identifier_status.csv",
            "log_vs_log1p.json",
            "design_estimability.csv",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# Kutsche preprocessing audit\n\n"
        "This audit reads the raw WT counts and does not normalize, transform, "
        "aggregate, impute, or collapse duplicate identifiers. It distinguishes "
        "source rows from unique gene identifiers throughout.\n\n"
        "`sample_qc.csv` describes sequencing totals, zeros, and raw-count distributions "
        "for every independent sample; `daily_sample_qc.csv` summarizes these by day. "
        "`daily_raw_count_quantiles.csv` reports daily "
        "low-tail distributions. `eligibility_sensitivity.csv` compares the production "
        "global 10-in-7-of-35 rule with rules enforced separately on every day. "
        "`gene_detection.csv` makes every eligibility calculation inspectable. "
        "`duplicate_gene_identifiers.csv` identifies source rows that require a documented "
        "gene-level resolution rule. `seed_identifier_status.csv` distinguishes requested "
        "seed names absent from the raw table from present but incompletely detected names. "
        "`log_vs_log1p.json` measures the empirical difference "
        "between the two elementwise transforms on strictly positive data. "
        "`design_estimability.csv` checks predictor-design rank for all three interaction "
        "models under both transforms.\n",
        encoding="utf-8",
    )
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
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/pipeline/kutsche_preprocessing_audit"),
    )
    args = parser.parse_args()
    print(audit(args.expression_file, args.seed_file, args.output))


if __name__ == "__main__":
    main()
