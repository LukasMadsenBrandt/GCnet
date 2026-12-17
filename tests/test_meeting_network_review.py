import json

import numpy as np
import pandas as pd
import pytest

from scripts.pipeline.review_coverage_models import selected_median, review


def make_run(root, model):
    (root / 'adjusted').mkdir(parents=True)
    genes = pd.DataFrame({'gene_id': range(4), 'gene': ['ZEB2', 'ZBTB18', 'MECP2', 'D'],
                          'reference_seed': [True] * 4})
    genes.to_csv(root / 'genes.csv', index=False)
    (root / 'manifest.json').write_text(json.dumps({'interaction_model': model, 'samples': 35,
                                                   'tests': 12, 'family': 'test'}))
    (root / 'selection.json').write_text(json.dumps({'methods': {'storey': {'cutoff': .001}}}))
    pd.DataFrame({'pair_id': [0, 4, 8], 'source_id': [0, 1, 2], 'target_id': [1, 2, 3],
                  'storey_q_value': [.001, .002, .003], 'bh_adjusted_p_value': [.002, .004, .006],
                  'raw_p_value': [.0001, .0002, .0003]}).to_parquet(root / 'adjusted/part-000.parquet')
    return root


def test_coverage_review_uses_each_model_and_explicit_cutoffs(tmp_path):
    paths = {m: make_run(tmp_path / m, m) for m in ('model0', 'model1', 'model2')}
    output = review(paths, tmp_path / 'review', maximum=.005)
    frame = pd.read_csv(output / 'model_coverage_tradeoffs.csv')
    assert len(frame) == 30
    assert set(frame.model) == set(paths)
    assert frame.eligible_seed_genes.eq(4).all()
    assert (output / 'model_coverage_tradeoffs.pdf').exists()
    assert json.loads((output / 'review_summary.json').read_text())['stage'].startswith('coverage_complete')
    assert selected_median([.003, .0001, .002]) == .002
    for bad in ([.1, .2], [0, .1, .2], [np.nan, .1, .2]):
        with pytest.raises(ValueError):
            selected_median(bad)
    pd.read_csv(paths['model2'] / 'genes.csv').assign(reference_seed=False).to_csv(
        paths['model2'] / 'genes.csv', index=False)
    with pytest.raises(ValueError, match='seed membership'):
        review(paths, tmp_path / 'bad')


def test_directed_properties_count_reciprocal_edges_and_all_paths():
    ig = pytest.importorskip('igraph')
    from scripts.pipeline.export_network_properties import node_properties
    graph = ig.Graph(n=4, edges=[(0, 1), (1, 0), (1, 2), (2, 3)], directed=True)
    nodes = pd.DataFrame({'gene': ['A', 'ZEB2', 'C', 'D'], 'reference_seed': [True, True, False, False]})
    frame, _ = node_properties(graph, nodes)
    assert frame.in_degree.tolist() == [1, 1, 1, 1]
    assert frame.out_degree.tolist() == [1, 2, 1, 0]
    assert frame.total_degree.tolist() == [2, 3, 2, 1]
    assert frame.distinct_neighbors.tolist() == [1, 2, 2, 1]
    assert frame.reciprocal_neighbors.tolist() == [1, 1, 0, 0]
    assert frame.strong_component_size.tolist() == [2, 2, 1, 1]
    np.testing.assert_allclose(frame.betweenness_raw, [0, 2, 2, 0])
    np.testing.assert_allclose(frame.betweenness_normalized, [0, 1/3, 1/3, 0])
    assert frame.pagerank.sum() == pytest.approx(1)


def test_selected_cutoffs_use_median_and_write_seed_winner_counts(tmp_path, monkeypatch):
    from scripts.pipeline import review_coverage_models as module
    paths = {m: make_run(tmp_path / m, m) for m in ('model0', 'model1', 'model2')}
    for root in paths.values():
        genes = pd.read_csv(root / 'genes.csv').gene
        pairs = pd.read_parquet(root / 'adjusted/part-000.parquet')
        pairs['Genefrom'] = genes.to_numpy()[pairs.source_id]
        pairs['Geneto'] = genes.to_numpy()[pairs.target_id]
        (root / 'model_comparison').mkdir()
        for marker in ('ZEB2', 'ZBTB18', 'MECP2'):
            pairs[(pairs.Genefrom == marker) | (pairs.Geneto == marker)].to_parquet(
                root / 'model_comparison' / f'marker_{marker}_all_pairs.parquet')

    def common(runs, method, cutoff, output):
        assert cutoff == .003
        assert method == 'storey'
        pd.DataFrame({'source_is_reference_seed': [True, False],
                      'target_is_reference_seed': [True, True],
                      'best_aic': ['model1', 'model0'], 'best_bic': ['model0', 'tie'],
                      'best_adjusted_r_squared': ['model1', 'model2']}).to_parquet(output / 'common.parquet')
        return {'parquet': 'common.parquet'}

    monkeypatch.setattr(module, '_common_pairs', common)
    output = review(paths, tmp_path / 'selected', cutoffs=[.002, .004, .003])
    own = pd.read_csv(output / 'selected_model_cutoffs.csv')
    assert own.directed_connections.tolist() == [2, 3, 3]
    assert pd.read_csv(output / 'shared_cutoff_models.csv').cutoff.eq(.003).all()
    seeds = pd.read_csv(output / 'best_model_counts_common_seed.csv').set_index('model')
    assert seeds.loc['model1', 'best_aic'] == 1
    assert seeds.loc['model0', 'best_aic'] == 0


def test_network_exports_and_largest_component(tmp_path):
    pytest.importorskip('igraph')
    from scripts.pipeline.export_network_properties import export_properties
    root = make_run(tmp_path / 'run', 'model1')
    output = export_properties(root, tmp_path / 'network', .002)
    frame = pd.read_csv(output / 'node_properties.csv')
    assert set(frame.gene) == {'ZEB2', 'ZBTB18', 'MECP2'}
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['largest_component_directed_edges'] == 2
    assert summary['seed_coverage_percent'] == 75
    assert summary['reciprocal_edge_fraction'] == 0
    assert (output / 'degree_distributions.pdf').exists()
