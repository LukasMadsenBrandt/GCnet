import json

import numpy as np
import pandas as pd
import pytest

from scripts.pipeline.directed_betweenness_gpu import align_scores, compare_scores


def test_ucx_import_configuration_precedes_cuda_import_and_preserves_override(monkeypatch):
    import builtins
    import os
    from scripts.pipeline.directed_betweenness_gpu import CuGraphBetweenness
    original_import = builtins.__import__
    monkeypatch.delenv('UCX_CUDA_COPY_MAX_REG_RATIO', raising=False)
    expected = '0.1'

    def checked_import(name, *args, **kwargs):
        if name == 'gene_analysis.analysis.cuda_environment':
            assert os.environ['UCX_CUDA_COPY_MAX_REG_RATIO'] == expected
            raise ImportError('test stops before hardware access')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', checked_import)
    with pytest.raises(RuntimeError, match='test stops before hardware access'):
        CuGraphBetweenness()
    expected = '0.25'
    monkeypatch.setenv('UCX_CUDA_COPY_MAX_REG_RATIO', expected)
    with pytest.raises(RuntimeError, match='test stops before hardware access'):
        CuGraphBetweenness()


def test_gpu_edge_alignment_preserves_direction_and_checks_missing_edges():
    edges = np.array([[0, 1], [1, 0], [1, 2]])
    result = pd.DataFrame({'src': [1, 1, 0], 'dst': [2, 0, 1],
                           'betweenness_centrality': np.array([3, 5, 2], dtype=np.float64)})
    assert align_scores(edges, result).tolist() == [2, 5, 3]
    with pytest.raises(ValueError, match='missing, duplicate, reversed'):
        align_scores(edges, result.iloc[:2])
    wrong = result.copy()
    wrong.loc[0, ['src', 'dst']] = [2, 1]
    with pytest.raises(ValueError, match='missing, duplicate, reversed'):
        align_scores(edges, wrong)
    with pytest.raises(ValueError, match='float64'):
        align_scores(edges, result.astype({'betweenness_centrality': 'float32'}))


def test_gpu_validation_rejects_normalization_errors_and_unstable_ties():
    assert compare_scores([1., 2.], [1. + 1e-10, 2.])['passed']
    with pytest.raises(ValueError, match='parity failed'):
        compare_scores([1., 2.], [.5, 1.])
    # Numerically close is insufficient when the chosen removal changes.
    with pytest.raises(ValueError, match='different maximum edges'):
        compare_scores([2., 2.], [2., 2. + 1e-10])
    with pytest.raises(ValueError, match='Nonfinite'):
        compare_scores([1., 2.], [1., np.nan])


def test_gpu_worker_validates_before_committing_and_rejects_backend_change(tmp_path, monkeypatch):
    pytest.importorskip('igraph')
    from scripts.pipeline import directed_betweenness_gpu as adapter
    from scripts.pipeline import benchmark_directed_girvan_newman as gn
    root = tmp_path / 'run'
    (root / 'adjusted').mkdir(parents=True)
    pd.DataFrame({'gene_id': [0, 1, 2], 'gene': ['A', 'B', 'C'],
                  'reference_seed': [True, False, False]}).to_csv(root / 'genes.csv', index=False)
    pd.DataFrame({'source_id': [0, 1], 'target_id': [1, 2],
                  'storey_q_value': [.001, .001]}).to_parquet(root / 'adjusted/part-000.parquet')
    output = tmp_path / 'out'
    output.mkdir()

    class FakeGPU:
        def __init__(self, device):
            self.metadata = {'test_gpu': True, 'device': device}

        def validate_small_graphs(self):
            return {'passed': True}

        def scores(self, graph):
            return np.asarray(graph.edge_betweenness(directed=True)), {
                'gpu_betweenness_seconds': .001, 'gpu_total_seconds': .002}

    monkeypatch.setattr(adapter, 'CuGraphBetweenness', FakeGPU)
    gn.benchmark_worker(root, output, .001, 1, 0, 0, False, None, 'cugraph', 0)
    summary = gn.read_json(output / 'summary.json')
    assert summary['graph']['backend'] == 'cuGraph GPU'
    assert summary['gpu_validation']['full_graph']['cpu_parity']['passed']
    assert summary['gpu_validation']['full_graph']['repeatability']['passed']
    assert summary['committed_removals'] == 1
    saved = (output / 'state.json').read_bytes()
    with pytest.raises(ValueError, match='mismatch'):
        gn.benchmark_worker(root, output, .001, 2, 0, 0, False, None)
    assert (output / 'state.json').read_bytes() == saved

    class WrongGPU(FakeGPU):
        def scores(self, graph):
            scores, timing = super().scores(graph)
            return scores * .5, timing

    bad_output = tmp_path / 'wrong'
    bad_output.mkdir()
    monkeypatch.setattr(adapter, 'CuGraphBetweenness', WrongGPU)
    with pytest.raises(ValueError, match='parity failed'):
        gn.benchmark_worker(root, bad_output, .001, 1, 0, 0, False, None, 'cugraph', 0)
    assert not (bad_output / 'state.json').exists()
    assert gn.read_json(bad_output / 'summary.json')['status'] == 'failed'


def test_gpu_mode_does_not_accept_unvalidated_sampling(tmp_path):
    from scripts.pipeline import benchmark_directed_girvan_newman as gn
    with pytest.raises(ValueError, match='exact all-source'):
        gn.supervise(tmp_path, tmp_path / 'out', backend='cugraph', sources=128)


@pytest.mark.cuda
@pytest.mark.cuda_parity
def test_real_cugraph_directed_parity_and_reciprocal_deletion():
    pytest.importorskip('cugraph')
    ig = pytest.importorskip('igraph')
    from scripts.pipeline.directed_betweenness_gpu import CuGraphBetweenness
    gpu = CuGraphBetweenness()
    assert gpu.validate_small_graphs()['passed']
    graph = ig.Graph(n=6, edges=[(0, 1), (0, 2), (1, 0), (1, 3), (2, 3), (3, 4), (4, 3)], directed=True)
    for _ in range(3):
        reference = np.asarray(graph.edge_betweenness(directed=True, weights=None))
        scores, timing = gpu.scores(graph)
        assert compare_scores(reference, scores)['passed']
        assert timing['gpu_total_seconds'] >= timing['gpu_betweenness_seconds']
        graph.delete_edges(int(np.argmax(scores)))
