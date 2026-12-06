import json

import pandas as pd

from scripts.pipeline.pilot_preprocessing_sensitivity import run_pilot


def test_preprocessing_pilot_uses_one_fixed_pair_sample(tmp_path):
    columns = [
        f"S_WT_d{day}_{replicate}_R1"
        for day in range(5)
        for replicate in range(1, 8)
    ]
    rows = pd.DataFrame(
        [[10 + index + day for day in range(35)] for index in range(8)] + [[5] * 35],
        index=["A", "B", "C", "D", "E", "F", "DUP", "DUP", "CONSTANT"],
        columns=columns,
    )
    expression = tmp_path / "counts.tsv"
    rows.rename_axis("Gene").to_csv(expression, sep="\t")
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("A\nB\nMISSING\n", encoding="utf-8")

    output = run_pilot(
        expression, seeds, tmp_path / "pilot.json", pairs=24, seed=7
    )
    result = json.loads(output.read_text())

    assert result["genes"] == 6
    assert result["excluded_source_rows_with_duplicated_identifier"] == 2
    assert result["sampled_directed_pairs"] == 24
    assert result["every_gene_covered_as_predictor"] is True
    assert result["every_gene_covered_as_target"] is True
    assert result["excluded_duplicated_identifiers"] == ["DUP"]
    assert result["excluded_constant_profile_identifiers"] == ["CONSTANT"]
    assert result["identical_expression_profile_groups"] == []
    assert result["seed_mapping"] == {
        "identifiers_in_seed_file": 3,
        "identifiers_present_in_raw_table": 2,
        "identifiers_absent_from_raw_table": 1,
        "identifiers_in_pilot_family": 2,
    }
    assert set(result["models"]) == {"model0", "model1", "model2"}
    assert set(result["models"]["model0"]) == {
        "log_raw", "log1p_raw", "log_sample_local_library_scaled",
        "old_deseq_log1p_on_fixed_family",
    }
