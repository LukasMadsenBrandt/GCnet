import json
import time

import networkx as nx
import numpy as np
import pandas as pd
import pytest

ig = pytest.importorskip('igraph')

from scripts.pipeline import benchmark_directed_girvan_newman as gn


def test_exact_directed_scores_match_independent_networkx_reference():
    edges = [(0, 1), (0, 3), (1, 0), (1, 2), (2, 3), (3, 1)]
    graph = ig.Graph(n=4, edges=edges, directed=True)
    reference = nx.DiGraph(edges)
    expected = nx.edge_betweenness_centrality(reference, normalized=False, weight=None)
    actual = graph.edge_betweenness(directed=True, weights=None)
    np.testing.assert_allclose(actual, [expected[edge] for edge in edges])
    # Direction is meaningful on this graph: reciprocal arrows have different scores.
    assert expected[(0, 1)] != expected[(1, 0)]
    edge_id, score, ties, seconds = gn.choose_edge(graph)
    assert edges[edge_id] == min(edge for edge, value in expected.items() if value == max(expected.values()))
    assert score == max(expected.values())
    assert ties >= 1 and seconds >= 0


def test_sampled_sources_use_directed_paths_and_keep_all_vertices():
    edges = [(0, 1), (1, 0), (1, 2), (2, 3)]
    graph = ig.Graph(n=4, edges=edges, directed=True)
    expected = nx.edge_betweenness_centrality_subset(
        nx.DiGraph(edges), sources=[0], targets=list(range(4)), normalized=False)
    actual = graph.edge_betweenness(directed=True, weights=None, sources=[0])
    np.testing.assert_allclose(actual, [expected[e] for e in edges])
    assert graph.vcount() == 4 and graph.ecount() == 4
    # No reachable edges must not be used to select arbitrary zero-score deletions.
    with pytest.raises(ValueError, match='reach no remaining edges'):
        gn.choose_edge(graph, [3])


def write_run(root):
    (root / 'adjusted').mkdir(parents=True)
    # Noncontiguous IDs and unsorted names exercise stable vertex remapping.
    pd.DataFrame({'gene_id': [40, 10, 30, 20, 50, 60],
                  'gene': ['D', 'A', 'C', 'B', 'X', 'Y'],
                  'reference_seed': [True, True, False, False, True, False]}).to_csv(root / 'genes.csv', index=False)
    pd.DataFrame({'source_id': [10, 20, 20, 30, 40, 50, 10],
                  'target_id': [20, 10, 30, 40, 30, 60, 40],
                  'storey_q_value': [.001, .001, .001, .001, .001, .001, .1]}).to_parquet(root / 'adjusted/part-000.parquet', index=False)


def test_loading_uses_largest_weak_component_and_preserves_reciprocals(tmp_path):
    root = tmp_path / 'run'
    write_run(root)
    graph, nodes, info = gn.prepare_graph(root, .001)
    assert nodes.gene.tolist() == ['A', 'B', 'C', 'D']
    assert graph.get_edgelist() == [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2)]
    assert graph.is_directed()
    assert info['selected_network_directed_edges'] == 6
    assert info['largest_component_directed_edges'] == 5
    assert info['largest_component_seed_genes'] == 2
    assert info['strong_component_count'] == 2
    assert info['seed_coverage_percent'] == pytest.approx(200 / 3)


def test_resume_matches_uninterrupted_deletion_sequence_and_rejects_mismatch(tmp_path):
    root = tmp_path / 'run'
    write_run(root)
    resumed = tmp_path / 'resume'
    full = tmp_path / 'full'
    resumed.mkdir()
    full.mkdir()
    gn.benchmark_worker(root, resumed, .001, 1, 0, 0, False, None)
    gn.benchmark_worker(root, resumed, .001, 3, 0, 0, False, None)
    gn.benchmark_worker(root, full, .001, 3, 0, 0, False, None)
    a = gn.read_json(resumed / 'state.json')
    b = gn.read_json(full / 'state.json')
    for key in ('Genefrom', 'Geneto', 'weak_components', 'edge_betweenness'):
        assert [r[key] for r in a['removals']] == [r[key] for r in b['removals']]
    assert a['removals'][0]['Genefrom'] == 'B'
    assert a['removals'][0]['Geneto'] == 'C'
    assert a['removals'][0]['weak_components'] == 2
    partition = pd.read_csv(resumed / 'partition_step_000001.csv')
    assert partition.component_id.tolist() == [1, 1, 2, 2]
    summary = gn.read_json(resumed / 'summary.json')
    assert summary['timing']['first_split_after_removals'] == 1
    assert summary['timing']['estimated_seconds_to_first_split'] is None
    old_state = (resumed / 'state.json').read_bytes()
    with pytest.raises(ValueError, match='mismatch'):
        gn.benchmark_worker(root, resumed, .001, 4, 2, 0, False, None)
    assert (resumed / 'state.json').read_bytes() == old_state


def slow_worker(*args):
    time.sleep(60)


def test_supervisor_enforces_wall_limit_and_preserves_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(gn, 'benchmark_worker', slow_worker)
    output = tmp_path / 'out'
    output.mkdir()
    state = {'specification': {'test': True}, 'removals': []}
    gn.atomic_json(output / 'state.json', state)
    start = time.monotonic()
    result = gn.supervise(tmp_path, output, max_seconds=.2)
    assert time.monotonic() - start < 8
    assert result['status'] == 'paused'
    assert result['reason'] == 'time_limit'
    assert gn.read_json(output / 'state.json') == state


def test_plan_subprocess_does_not_compute_betweenness(tmp_path):
    root = tmp_path / 'run'
    write_run(root)
    output = tmp_path / 'output'
    result = gn.supervise(root, output, cutoff=.001, plan_only=True, max_seconds=40)
    assert result['status'] == 'planned'
    assert result['graph']['largest_component_nodes'] == 4
    assert not (output / 'state.json').exists()
    completed = gn.supervise(root, output, cutoff=.001, max_removals=2, max_seconds=40)
    assert completed['status'] == 'benchmark_complete'
    assert completed['committed_removals'] == 2
    assert completed['timing']['first_split_after_removals'] == 1
