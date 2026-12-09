import numpy as np
import pandas as pd

from scripts.pipeline.export_cutoff_grid import export_grid, scan_cutoffs


def test_fixed_grid_includes_ties_and_counts_global_edges():
    # Last edge is outside the largest component; it still contributes to R.
    metrics = scan_cutoffs(
        np.array([0, 1, 2, 4], dtype=np.int32),
        np.array([1, 2, 3, 5], dtype=np.int32),
        np.array([.01, .02, .02, .03]),
        np.array([True, True, True, False, False, False]),
        np.array([.005, .01, .019, .02, .03, .04]),
    )
    assert metrics[:, 0].tolist() == [0, 1, 1, 3, 4, 4]
    assert metrics[:, 1].tolist() == [1, 2, 2, 4, 4, 4]
    assert metrics[:, 2].tolist() == [1, 2, 2, 3, 3, 3]


def test_grid_exports_full_diagnostics_and_seed_membership(tmp_path):
    root = tmp_path / 'run'
    (root / 'adjusted').mkdir(parents=True)
    (root / 'model_comparison').mkdir()
    pd.DataFrame({'gene': ['ZEB2', 'A', 'B'], 'reference_seed': [True, False, True]}).to_csv(root / 'genes.csv', index=False)
    adjusted = pd.DataFrame({
        'pair_id': [0, 1], 'source_id': [0, 2], 'target_id': [1, 0],
        'raw_p_value': [.001, .002], 'bh_adjusted_p_value': [.02, .03],
        'storey_q_value': [.01, .02],
    })
    adjusted.to_parquet(root / 'adjusted' / 'part-000.parquet', index=False)
    marker = adjusted.assign(Genefrom=['ZEB2', 'B'], Geneto=['A', 'ZEB2'],
                             aic=[1., 2.], bic=[3., 4.], adjusted_r_squared=[.7, .8])
    marker.to_parquet(root / 'model_comparison' / 'marker_ZEB2_all_pairs.parquet', index=False)
    output = export_grid(root, tmp_path / 'out', [.005, .01, .02], markers=('ZEB2',))
    summary = pd.read_csv(output / 'cutoff_grid_summary.csv')
    np.testing.assert_allclose(summary.seed_coverage_percent, [50, 50, 100])
    np.testing.assert_allclose(summary.q_times_selected_directed_connections, [0, .01, .04])
    rows = pd.read_csv(output / 'marker_lists' / 'q_0.020000000' / 'ZEB2_neighbors.csv')
    assert rows.neighbor_is_reference_seed.tolist() == [False, True]
    assert rows.direction.tolist() == ['outgoing', 'incoming']
    assert rows.aic.tolist() == [1., 2.]
    assert not rows.residual_normality_available.any()
    assert (output / 'cutoff_grid.pdf').is_file()
