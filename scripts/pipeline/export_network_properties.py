#!/usr/bin/env python3
"""Describe a fixed largest weak component, retaining unit-weight directions."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.pipeline.benchmark_directed_girvan_newman import prepare_graph, atomic_json, MARKERS


def node_properties(graph, nodes):
    """All-source directed betweenness, with no sampling or edge removal."""
    if not graph.is_directed() or not graph.is_simple():
        raise ValueError('Expected a simple directed graph')
    result = nodes.copy()
    result['in_degree'] = graph.indegree()
    result['out_degree'] = graph.outdegree()
    result['total_degree'] = result.in_degree + result.out_degree
    result['distinct_neighbors'] = [len(set(graph.neighbors(i, mode='all')))
                                    for i in range(graph.vcount())]
    result['reciprocal_neighbors'] = result.total_degree - result.distinct_neighbors
    groups = sorted(graph.connected_components(mode='strong'),
                    key=lambda group: (-len(group), min(group)))
    membership = np.zeros(graph.vcount(), dtype=int)
    sizes = np.zeros(graph.vcount(), dtype=int)
    for label, group in enumerate(groups, 1):
        membership[group] = label
        sizes[group] = len(group)
    result['strong_component_id'] = membership
    result['strong_component_size'] = sizes
    print('Network properties: exact directed node betweenness (all sources)', flush=True)
    started = time.perf_counter()
    result['betweenness_raw'] = graph.betweenness(directed=True, weights=None)
    elapsed = time.perf_counter() - started
    denominator = (graph.vcount() - 1) * (graph.vcount() - 2)
    result['betweenness_normalized'] = result.betweenness_raw / denominator if denominator > 0 else 0.
    # PRPACK solves the directed PageRank problem numerically; no stochastic sampling.
    result['pagerank'] = graph.pagerank(directed=True, damping=.85, weights=None,
                                      implementation='prpack')
    result['is_marker'] = result.gene.isin(MARKERS)
    return result, elapsed


def export_properties(root, output, cutoff):
    if not np.isfinite(cutoff) or not 0 < cutoff <= 1:
        raise ValueError('Cutoff must be finite and in (0, 1]')
    root, output = Path(root), Path(output)
    if (root / 'genome_fdr').is_dir():
        root /= 'genome_fdr'
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'summary.json', {'status': 'running', 'cutoff': cutoff})
    start = time.perf_counter()
    print('Network properties: loading largest weak component', flush=True)
    graph, nodes, info = prepare_graph(root, cutoff)
    loading = time.perf_counter() - start
    # Useful degrees are saved before the more expensive centrality calculation.
    degrees = nodes.assign(in_degree=graph.indegree(), out_degree=graph.outdegree())
    degrees['total_degree'] = degrees.in_degree + degrees.out_degree
    degrees.to_csv(output / 'node_degrees.csv', index=False)
    frame, centrality_seconds = node_properties(graph, nodes)
    frame.to_csv(output / 'node_properties.csv', index=False)
    frame.loc[frame.is_marker].to_csv(output / 'marker_properties.csv', index=False)
    frame.loc[frame.reference_seed].to_csv(output / 'seed_properties.csv', index=False)
    distributions = []
    for column in ('in_degree', 'out_degree', 'total_degree', 'distinct_neighbors'):
        counts = frame[column].value_counts().sort_index()
        distributions.extend(dict(measure=column, degree=int(k), nodes=int(v),
                                  fraction=v / len(frame)) for k, v in counts.items())
        frame.sort_values([column, 'gene'], ascending=[False, True]).to_csv(
            output / f'ranked_{column}.csv', index=False)
    for column in ('betweenness_raw', 'pagerank'):
        frame.sort_values([column, 'gene'], ascending=[False, True]).to_csv(
            output / f'ranked_{column}.csv', index=False)
    distribution = pd.DataFrame(distributions)
    distribution.to_csv(output / 'degree_distributions.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, column in zip(axes, ('in_degree', 'out_degree', 'total_degree')):
        rows = distribution[distribution.measure == column]
        ax.scatter(rows.degree, rows.fraction, s=12)
        ax.set(xlabel=column, ylabel='Fraction of component nodes', yscale='log')
        ax.set_xscale('symlog', linthresh=1)
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'degree_distributions.{suffix}', dpi=180)
    plt.close(fig)
    info.update(status='complete', run_directory=str(root.resolve()),
                loading_seconds=loading, node_betweenness_seconds=centrality_seconds,
                total_seconds=time.perf_counter() - start,
                directed_density=graph.ecount() / (graph.vcount() * (graph.vcount() - 1)),
                reciprocal_edge_fraction=float(frame.reciprocal_neighbors.sum() / graph.ecount()),
                betweenness='exact all-source directed; endpoints excluded; normalized by (n-1)*(n-2)',
                pagerank='directed PRPACK numerical solver; damping=0.85; uniform teleportation')
    atomic_json(output / 'summary.json', info)
    (output / 'README.md').write_text(
        '# Fixed-network properties\n\n'
        'All statistics use the largest weak component at the recorded Storey cutoff. '
        'Directions are retained, every edge has weight 1, and no edges are removed. '
        'node_properties.csv contains every gene, eligible-seed membership, in/out/total '
        'degree, distinct and reciprocal neighbors, strong-component membership, exact '
        'directed node betweenness and PageRank. A reciprocal neighbor contributes two '
        'to total degree and one to distinct_neighbors. Strong components are ranked '
        'by size, breaking ties lexicographically. Marker and seed tables are subsets.\n\n'
        'Degree distributions include zero in/out degrees. Rankings are descending, '
        'with gene-name tie breaks. Betweenness uses all ordered source-target paths '
        'inside this component, excluding endpoints; unreachable pairs contribute zero. '
        'PageRank is a numerical stationary-distribution calculation, not a significance '
        'test. Neither measure establishes biological causation. See summary.json for '
        'graph fingerprint, cutoff, density, reciprocity and timings.\n', encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cutoff', type=float, required=True)
    args = parser.parse_args()
    print(export_properties(args.run_dir, args.output, args.cutoff))
