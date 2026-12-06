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
        [[10 + index + day for day in range(35)] for index in range(8)],
        index=["A", "B", "C", "D", "E", "F", "DUP", "DUP"],
        columns=columns,
    )
    expression = tmp_path / "counts.tsv"
    rows.rename_axis("Gene").to_csv(expression, sep="\t")

    output = run_pilot(expression, tmp_path / "pilot.json", pairs=32, seed=7)
    result = json.loads(output.read_text())

    assert result["genes"] == 6
    assert result["excluded_source_rows_with_duplicated_identifier"] == 2
    assert result["sampled_directed_pairs"] == 32
    assert set(result["models"]) == {"model0", "model1", "model2"}
    assert set(result["models"]["model0"]) == {
        "log_raw", "log1p_raw", "log_sample_local_library_scaled",
        "old_deseq_log1p_on_fixed_family",
    }
