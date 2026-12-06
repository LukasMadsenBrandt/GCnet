import json

import pandas as pd

from scripts.pipeline.export_common_raw_counts import export_common_raw_counts


def test_exports_untransformed_daily_matrices_for_everywhere_observed_rows(tmp_path):
    columns = [
        f"S_WT_d{day}_{replicate}_R1"
        for day in range(5)
        for replicate in range(1, 8)
    ]
    rows = {
        "ALWAYS": list(range(1, 36)),
        "ONE_ZERO": [0, *range(2, 36)],
        "DUP": [4] * 35,
    }
    expression = tmp_path / "counts.tsv"
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    duplicate = pd.DataFrame([[8] * 35], index=["DUP"], columns=columns)
    pd.concat([frame, duplicate]).rename_axis("Gene").to_csv(expression, sep="\t")
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("ALWAYS\nONE_ZERO\nMISSING\n", encoding="utf-8")

    output = export_common_raw_counts(expression, seeds, tmp_path / "output")

    files = sorted(output.glob("*_day_*_raw_counts.csv"))
    assert len(files) == 10
    genome_day0 = pd.read_csv(output / "genome_day_0_raw_counts.csv")
    seed_day4 = pd.read_csv(output / "seed_day_4_raw_counts.csv")
    assert genome_day0["Gene"].tolist() == ["ALWAYS", "DUP", "DUP"]
    assert genome_day0.shape == (3, 8)
    assert seed_day4["Gene"].tolist() == ["ALWAYS"]
    assert seed_day4.shape == (1, 8)
    assert seed_day4.iloc[0, 1:].tolist() == list(range(29, 36))
    duplicate_rows = pd.read_csv(output / "duplicate_gene_rows.csv")
    assert duplicate_rows["Gene"].tolist() == ["DUP", "DUP"]
    assert duplicate_rows["SourceRow"].tolist() == [2, 3]

    summary = json.loads((output / "summary.json").read_text())
    assert summary["wt_samples"] == 35
    assert summary["genome_rows_detected_in_every_sample"] == 3
    assert summary["genome_unique_gene_identifiers_detected_in_every_sample"] == 2
    assert summary["genome_detected_rows_with_duplicated_identifiers"] == 2
    assert summary["seed_rows_detected_in_every_sample"] == 1
    assert summary["seed_names_in_file"] == 3
    assert summary["seed_names_present_in_source"] == 2
    assert summary["seed_names_absent_from_source"] == 1
    assert summary["duplicate_gene_rows_file"] == "duplicate_gene_rows.csv"
