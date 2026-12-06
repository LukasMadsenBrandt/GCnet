#!/usr/bin/env python3
"""Export daily raw-count matrices for genes observed in every WT sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


WT_SAMPLE_PATTERN = re.compile(r"_WT_d(?P<day>\d+)_(?P<replicate>\d+)_R\d+")


def parse_wt_samples(columns: list[str]) -> pd.DataFrame:
    """Parse and validate the expected five-day, seven-replicate WT design."""
    records = []
    for order, column in enumerate(columns):
        match = WT_SAMPLE_PATTERN.search(column)
        if match is not None:
            records.append(
                {
                    "Sample": column,
                    "Day": int(match.group("day")),
                    "Replicate": int(match.group("replicate")),
                    "_sample_order": order,
                }
            )
    metadata = pd.DataFrame(records)
    if metadata.empty:
        raise ValueError("No Kutsche WT sample columns were found.")
    if metadata["Sample"].duplicated().any():
        raise ValueError("Kutsche WT sample column names must be unique.")
    if set(metadata["Day"]) != set(range(5)):
        raise ValueError("Expected Kutsche WT days 0, 1, 2, 3 and 4.")
    counts = metadata.groupby("Day").size()
    if any(int(counts.get(day, 0)) != 7 for day in range(5)):
        raise ValueError("Expected seven independent WT biological samples per day.")
    return metadata


def export_common_raw_counts(
    expression_file: Path,
    seed_file: Path,
    output_dir: Path,
) -> Path:
    """Write five genome and five seed matrices without transforming counts."""
    expression_file = expression_file.resolve()
    seed_file = seed_file.resolve()
    output_dir = output_dir.resolve()

    header = pd.read_csv(expression_file, sep="\t", nrows=0).columns.tolist()
    if not header or header[0] != "Gene":
        raise ValueError(f"{expression_file} must have 'Gene' as its first column.")
    sample_metadata = parse_wt_samples(header[1:]).sort_values(
        ["Day", "Replicate", "_sample_order"], kind="stable"
    )
    wt_columns = sample_metadata["Sample"].tolist()
    counts = pd.read_csv(expression_file, sep="\t", usecols=["Gene", *wt_columns])
    if counts["Gene"].isna().any() or (counts["Gene"].astype(str).str.strip() == "").any():
        raise ValueError("The count matrix contains missing or empty gene identifiers.")
    numeric = counts[wt_columns].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Raw WT counts must be finite.")
    if (values < 0).any():
        raise ValueError("Raw WT counts must be nonnegative.")

    # "Observed in all samples" is defined explicitly as a strictly positive raw
    # count in each of the 35 independent WT biological samples.
    observed_everywhere = (values > 0).all(axis=1)
    genome = counts.loc[observed_everywhere, ["Gene", *wt_columns]].copy()
    seeds = {
        line.strip()
        for line in seed_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    seed = genome.loc[genome["Gene"].astype(str).isin(seeds)].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    detected_gene_counts = genome["Gene"].astype(str).value_counts()
    duplicated_detected = set(detected_gene_counts[detected_gene_counts > 1].index)
    duplicate_rows = genome.loc[
        genome["Gene"].astype(str).isin(duplicated_detected), ["Gene", *wt_columns]
    ].copy()
    duplicate_rows.insert(0, "SourceRow", duplicate_rows.index.astype(np.int64))
    duplicate_rows.to_csv(output_dir / "duplicate_gene_rows.csv", index=False)

    files: dict[str, str] = {}
    for day in range(5):
        columns = sample_metadata.loc[sample_metadata["Day"] == day, "Sample"].tolist()
        for scale, frame in (("genome", genome), ("seed", seed)):
            path = output_dir / f"{scale}_day_{day}_raw_counts.csv"
            frame[["Gene", *columns]].to_csv(path, index=False)
            files[f"{scale}_day_{day}"] = path.name

    genome_gene_counts = detected_gene_counts
    seed_gene_counts = seed["Gene"].astype(str).value_counts()
    source_names = set(counts["Gene"].astype(str))
    summary = {
        "schema": 1,
        "selection_rule": (
            "gene row has a strictly positive raw count in every one of the "
            "35 independent WT biological samples"
        ),
        "expression_file": str(expression_file),
        "seed_file": str(seed_file),
        "wt_samples": len(wt_columns),
        "days": 5,
        "biological_replicates_per_day": 7,
        "source_rows": len(counts),
        "source_unique_gene_identifiers": int(counts["Gene"].astype(str).nunique()),
        "seed_names_in_file": len(seeds),
        "seed_names_present_in_source": len(seeds & source_names),
        "seed_names_absent_from_source": len(seeds - source_names),
        "genome_rows_detected_in_every_sample": len(genome),
        "genome_unique_gene_identifiers_detected_in_every_sample": int(
            len(genome_gene_counts)
        ),
        "genome_detected_rows_with_duplicated_identifiers": int(
            genome_gene_counts[genome_gene_counts > 1].sum()
        ),
        "seed_rows_detected_in_every_sample": len(seed),
        "seed_unique_gene_identifiers_detected_in_every_sample": int(
            len(seed_gene_counts)
        ),
        "seed_detected_rows_with_duplicated_identifiers": int(
            seed_gene_counts[seed_gene_counts > 1].sum()
        ),
        "files": files,
        "duplicate_gene_rows_file": "duplicate_gene_rows.csv",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        "# Raw-count matrices for genes detected in every sample\n\n"
        "A gene row is included only when its raw count is strictly positive in "
        "every one of the 35 independent WT biological samples. No normalization, logarithm, "
        "aggregation, imputation, or duplicate-gene collapsing is applied.\n\n"
        "The five `genome_day_*` files contain the genome-scale gene rows detected "
        "in all 35 samples. The five `seed_day_*` files contain the subset whose gene identifier is "
        "listed in the seed file. Each CSV has one `Gene` identifier column and "
        "seven raw-count columns, one for each independent biological replicate "
        "on that day. Source-row order is preserved. If the source matrix repeats "
        "a gene identifier, those rows remain separate and the duplicate counts are "
        "reported in `summary.json`. `duplicate_gene_rows.csv` lists every such row "
        "with its original source-row number and all 35 raw counts, so the ambiguity "
        "can be resolved without silently averaging or discarding measurements.\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expression-file",
        type=Path,
        default=Path("Data/Kutsche/Kutsche_Counts.txt"),
    )
    parser.add_argument(
        "--seed-file", type=Path, default=Path("Data/Kutsche/unique_genes.txt")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/pipeline/kutsche_common_raw_counts"),
    )
    args = parser.parse_args()
    print(export_common_raw_counts(args.expression_file, args.seed_file, args.output))


if __name__ == "__main__":
    main()
