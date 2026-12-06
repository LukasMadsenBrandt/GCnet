import json

import pandas as pd

import numpy as np

from scripts.pipeline.run_marker_consensus_milestones import _stability, plan, run_one


def test_marker_consensus_uses_one_unweighted_graph_for_all_markers(tmp_path):
    milestone = tmp_path / "milestones"
    milestone.mkdir()
    nodes = pd.DataFrame({
        "gene_id": range(7),
        "gene": ["ZEB2", "ZBTB18", "MECP2", "A", "B", "C", "D"],
        "reference_seed": [True, True, True, False, False, False, False],
    })
    nodes.to_csv(milestone / "largest_component_080pct_nodes.csv", index=False)
    pd.DataFrame({
        "source_id": [0, 1, 1, 2, 2, 3, 4, 4, 5, 6],
        "target_id": [1, 0, 2, 1, 3, 4, 3, 5, 6, 5],
    }).to_parquet(milestone / "largest_component_080pct_directed_edges.parquet", index=False)

    result = run_one(
        milestone, tmp_path / "out", 80,
        initial_runs=2, run_increment=2, max_runs=4, workers=1,
        stability_tolerance=10, top_overlap_threshold=0,
    )

    assert {row["marker"] for row in result} == {"ZEB2", "ZBTB18", "MECP2"}
    summary = json.loads((tmp_path / "out/080pct/summary.json").read_text())
    assert summary["directed_weights_used"] is False
    assert summary["reciprocal_directions_collapsed"] is True
    assert summary["undirected_edges"] == 6
    profile = pd.read_csv(tmp_path / "out/080pct/ZEB2_consensus_profile.csv")
    assert set(profile.gene) == set(nodes.gene)
    assert profile.coassociation_frequency.between(0, 1).all()
    assert plan(milestone, (80,))["milestones"][0]["nodes"] == 7


def test_stability_uses_absolute_change_and_requested_module_overlap():
    previous = np.array([[0.0, 1.0, .9, .8, .6, .1]])
    current = np.array([[.01, 1.0, .91, .81, .61, .1]])
    result = _stability(
        previous,
        current,
        quantile=.9,
        top_fraction=.5,
        relative_tolerance=.05,
        top_overlap_threshold=95,
        absolute_tolerance=.05,
        module_overlap_threshold=90,
        membership_thresholds=(.5, .8, .9),
    )[0]
    assert result["quantile_relative_change"] > 1_000_000
    assert result["quantile_absolute_change"] <= .05
    assert result["minimum_module_overlap_percent"] == 100
    assert result["stable"] is True
