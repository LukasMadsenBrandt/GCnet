import json

import numpy as np
import pandas as pd

from scripts.pipeline.export_seed_coverage_milestones import export_milestones


def test_exports_exact_complete_tie_seed_coverage_milestones(tmp_path):
    run = tmp_path / "run"
    adjusted = run / "adjusted"
    adjusted.mkdir(parents=True)
    genes = pd.DataFrame({
        "gene_id": range(6),
        "gene": ["ZEB2", "ZBTB18", "MECP2", "A", "B", "C"],
        "reference_seed": [True, True, True, True, False, False],
    })
    genes.to_csv(run / "genes.csv", index=False)
    # At q=.01 the largest component contains 2/4 seeds. The tied q=.02 block
    # adds two directions and takes it to 3/4. q=.03 reaches all four seeds.
    pd.DataFrame({
        "pair_id": [0, 1, 2, 3, 4],
        "source_id": [0, 1, 2, 3, 0],
        "target_id": [1, 0, 1, 2, 4],
        "raw_p_value": [1e-4, 2e-4, 3e-4, 4e-4, 5e-4],
        "bh_adjusted_p_value": [.01, .02, .02, .03, .04],
        "storey_q_value": [.01, .02, .02, .03, .04],
    }).to_parquet(adjusted / "part-00000000.parquet", index=False)

    output = tmp_path / "output"
    export_milestones(
        run, output, fractions=(.5, .75, 1.0), maximum_cutoff=.05
    )

    summary = pd.read_csv(output / "seed_coverage_milestones.csv")
    np.testing.assert_allclose(summary.cutoff, [.01, .02, .03])
    assert summary.directed_connections.tolist() == [1, 3, 4]
    np.testing.assert_allclose(
        summary.q_times_selected_directed_connections, [.01, .06, .12]
    )
    assert summary.seed_genes_in_largest_component.tolist() == [2, 3, 4]
    assert summary.largest_component_directed_connections.tolist() == [1, 3, 4]
    assert summary.largest_component_undirected_pairs.tolist() == [1, 2, 3]
    assert summary.zeb2_distinct_neighbors.tolist() == [1, 1, 1]
    assert len(pd.read_parquet(
        output / "largest_component_100pct_directed_edges.parquet"
    )) == 4
    report = json.loads((output / "summary.json").read_text())
    assert report["ties"].startswith("each milestone")
    assert (output / "seed_coverage_q_times_r.png").is_file()
    assert (output / "seed_coverage_q_times_r.svg").is_file()

    summary_output = tmp_path / "summary_only"
    export_milestones(
        run,
        summary_output,
        fractions=(.5, .75),
        maximum_cutoff=.05,
        summary_only=True,
    )
    assert (summary_output / "seed_coverage_milestones.csv").is_file()
    assert (summary_output / "seed_coverage_q_times_r.pdf").is_file()
    assert not list(summary_output.glob("largest_component_*"))
    assert json.loads((summary_output / "summary.json").read_text())["summary_only"] is True
