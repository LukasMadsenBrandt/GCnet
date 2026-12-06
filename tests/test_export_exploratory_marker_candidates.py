import json

import pandas as pd

from scripts.pipeline.export_exploratory_marker_candidates import export_candidates


def test_exports_formal_and_exploratory_marker_rows(tmp_path):
    run = tmp_path / "run"
    model = run / "model_comparison"
    model.mkdir(parents=True)
    (run / "selection.json").write_text(json.dumps({
        "methods": {"storey": {"cutoff": 1e-4}},
    }))
    rows = pd.DataFrame({
        "pair_id": [1, 2, 3],
        "Genefrom": ["A", "MECP2", "C"],
        "Geneto": ["MECP2", "B", "MECP2"],
        "raw_p_value": [1e-8, 2e-8, 3e-8],
        "bh_adjusted_p_value": [8e-5, 2e-4, 3e-4],
        "storey_q_value": [5e-5, 2e-4, 4e-4],
        "coefficient": [1.0, 2.0, 3.0],
        "standard_error": [.1, .2, .3],
        "statistic": [10.0, 10.0, 10.0],
        "adjusted_r_squared": [.9, .8, .7],
        "aic": [1.0, 2.0, 3.0],
        "bic": [2.0, 3.0, 4.0],
    })
    rows.to_parquet(model / "marker_MECP2_all_pairs.parquet")

    output = tmp_path / "output"
    summary = export_candidates(run, "MECP2", "storey", 1, output)

    formal = pd.read_csv(output / "MECP2_storey_formal.csv")
    exploratory = pd.read_csv(output / "MECP2_storey_exploratory_top1.csv")
    assert summary["formal_connections"] == 1
    assert formal.neighbor_gene.tolist() == ["A"]
    assert formal.selection_status.tolist() == ["formally_selected"]
    assert exploratory.neighbor_gene.tolist() == ["B"]
    assert exploratory.direction.tolist() == ["outgoing"]
    assert exploratory.selection_status.tolist() == ["exploratory_not_selected"]
    assert exploratory.q_to_cutoff_ratio.tolist() == [2.0]
