import json

import pandas as pd

from scripts.pipeline.audit_kutsche_preprocessing import audit


def test_raw_preprocessing_audit_exposes_global_and_per_day_rules(tmp_path):
    columns = [
        f"S_WT_d{day}_{replicate}_R1"
        for day in range(5)
        for replicate in range(1, 8)
    ]
    rows = pd.DataFrame(
        [
            [20] * 35,
            [10] * 7 + [0] * 28,
            [5] * 35,
            [3] * 35,
            [0] * 35,
        ],
        index=["ALWAYS", "GLOBAL_ONLY", "DUP", "DUP", "NEVER"],
        columns=columns,
    )
    expression = tmp_path / "counts.tsv"
    rows.rename_axis("Gene").to_csv(expression, sep="\t")
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("ALWAYS\nGLOBAL_ONLY\nMISSING\n", encoding="utf-8")

    output = audit(expression, seeds, tmp_path / "audit")

    summary = json.loads((output / "summary.json").read_text())
    assert summary["source_rows"] == 5
    assert summary["source_unique_gene_identifiers"] == 4
    assert summary["duplicated_gene_identifiers"] == 1
    assert summary["source_rows_detected_in_every_sample"] == 3
    assert summary["unique_gene_identifiers_detected_in_every_sample"] == 2
    assert summary["unique_seed_identifiers_detected_in_every_sample"] == 1
    assert summary["seed_names_absent_from_source"] == 1
    assert summary["current_filter"][
        "retained_with_no_positive_measurement_on_at_least_one_day"
    ] == 1

    sensitivity = pd.read_csv(output / "eligibility_sensitivity.csv")
    current = sensitivity.loc[
        sensitivity.criterion == "CURRENT: count >= 10 in at least 7 of 35 samples"
    ].iloc[0]
    per_day = sensitivity.loc[
        sensitivity.criterion == "count >= 10 in at least 1/7 samples on every day"
    ].iloc[0]
    assert current.retained_source_rows == 2
    assert per_day.retained_source_rows == 1
    assert len(pd.read_csv(output / "sample_qc.csv")) == 35
    assert len(pd.read_csv(output / "daily_sample_qc.csv")) == 5
    assert len(pd.read_csv(output / "seed_identifier_status.csv")) == 3
    assert len(pd.read_csv(output / "daily_raw_count_quantiles.csv")) == 15
    assert len(pd.read_csv(output / "design_estimability.csv")) == 6
