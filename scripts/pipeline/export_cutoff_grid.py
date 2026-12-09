#!/usr/bin/env python3
"""Summarize fixed adjusted-value cutoffs and export full marker diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

# Supports both direct execution and import by the test suite.
try:
    from .export_seed_coverage_milestones import _load_prefix, _root
except ImportError:
    from export_seed_coverage_milestones import _load_prefix, _root


@njit(cache=True)
def scan_cutoffs(source, target, q, reference, cutoffs):
    n = len(reference)
    parent = np.arange(n, dtype=np.int32)
    sizes = np.ones(n, dtype=np.int64)
    seeds = reference.astype(np.int64)
    largest = 0
    cursor = 0
    result = np.zeros((len(cutoffs), 3), dtype=np.int64)
    for k, cutoff in enumerate(cutoffs):
        while cursor < len(q) and q[cursor] <= cutoff:
            a = _root(parent, source[cursor])
            b = _root(parent, target[cursor])
            if a != b:
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parent[b] = a
                sizes[a] += sizes[b]
                seeds[a] += seeds[b]
            largest = _root(parent, largest)
            if sizes[a] > sizes[largest] or (sizes[a] == sizes[largest] and a < largest):
                largest = a
            cursor += 1
        result[k, 0] = cursor
        result[k, 1] = sizes[largest]
        result[k, 2] = seeds[largest]
    return result


def marker_table(root, marker, reference):
    frame = pd.read_parquet(root / 'model_comparison' / f'marker_{marker}_all_pairs.parquet')
    if not ((frame.Genefrom == marker) | (frame.Geneto == marker)).all():
        raise ValueError(f'Unexpected pairs in marker table: {marker}')
    outgoing = frame.Genefrom.eq(marker)
    frame['marker'] = marker
    frame['direction'] = np.where(outgoing, 'outgoing', 'incoming')
    frame['neighbor_gene'] = frame.Geneto.where(outgoing, frame.Genefrom)
    frame['source_is_reference_seed'] = frame.Genefrom.map(reference)
    frame['target_is_reference_seed'] = frame.Geneto.map(reference)
    frame['neighbor_is_reference_seed'] = frame.neighbor_gene.map(reference)
    if frame.neighbor_is_reference_seed.isna().any():
        raise ValueError('Marker genes missing from run gene metadata')
    normality = root / 'model_comparison' / 'residual_normality' / 'residual_normality.parquet'
    if normality.exists():
        import duckdb
        with duckdb.connect() as connection:
            connection.register('marker_pairs', frame[['pair_id']])
            diagnostic = connection.execute(
                'SELECT n.* FROM read_parquet(?) n JOIN marker_pairs m USING (pair_id)',
                [str(normality)],
            ).df()
        extra = [c for c in diagnostic.columns if c == 'pair_id' or c not in frame.columns]
        frame = frame.merge(diagnostic[extra], on='pair_id', how='left', validate='one_to_one')
    frame['residual_normality_available'] = (
        frame.shapiro_p_value.notna() if 'shapiro_p_value' in frame else False
    )
    return frame


def export_grid(root, output, cutoffs=None, markers=('ZEB2', 'ZBTB18', 'MECP2')):
    root = Path(root).resolve()
    if (root / 'genome_fdr').is_dir():
        root /= 'genome_fdr'
    # Integer arithmetic avoids accumulated floating-point drift in grid creation.
    cutoffs = np.asarray(cutoffs if cutoffs is not None else
                         [i / 1_000_000 for i in range(5, 600, 20)], dtype=float)
    if (not len(cutoffs) or not np.isfinite(cutoffs).all()
            or np.any(cutoffs <= 0) or np.any(cutoffs > 1)):
        raise ValueError('Cutoffs must be finite values in (0, 1]')
    cutoffs = np.unique(cutoffs)
    genes = pd.read_csv(root / 'genes.csv')
    if not genes.gene.is_unique:
        raise ValueError('Gene identifiers must be unique')
    flags = genes.reference_seed.astype(str).str.lower()
    if not flags.isin(['true', 'false']).all():
        raise ValueError('Invalid reference_seed values')
    reference = flags.eq('true').to_numpy()
    if not reference.any():
        raise ValueError('No eligible seed genes')
    arrays, q_column = _load_prefix(root, 'storey', float(cutoffs[-1]))
    metrics = scan_cutoffs(
        arrays['source_id'].astype(np.int32), arrays['target_id'].astype(np.int32),
        arrays[q_column], reference, cutoffs,
    )
    summary = pd.DataFrame({
        'cutoff': cutoffs,
        'directed_connections': metrics[:, 0],
        'q_times_selected_directed_connections': cutoffs * metrics[:, 0],
        'largest_component_nodes': metrics[:, 1],
        'seed_genes_in_largest_component': metrics[:, 2],
        'eligible_seed_genes': int(reference.sum()),
        'seed_coverage_percent': 100 * metrics[:, 2] / reference.sum(),
    })
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed_lookup = dict(zip(genes.gene, reference))
    for marker in markers:
        frame = marker_table(root, marker, seed_lookup)
        for k, cutoff in enumerate(cutoffs):
            selected = frame.loc[frame[q_column] <= cutoff].copy()
            selected['selection_cutoff'] = cutoff
            selected['selection_status'] = 'exploratory_fixed_cutoff'
            selected = selected.sort_values([q_column, 'raw_p_value', 'direction', 'neighbor_gene'])
            key = marker.lower()
            summary.loc[k, f'{key}_distinct_neighbors'] = selected.neighbor_gene.nunique()
            summary.loc[k, f'{key}_incoming_neighbors'] = selected.loc[selected.direction == 'incoming', 'neighbor_gene'].nunique()
            summary.loc[k, f'{key}_outgoing_neighbors'] = selected.loc[selected.direction == 'outgoing', 'neighbor_gene'].nunique()
            destination = output / 'marker_lists' / f'q_{cutoff:.9f}'
            destination.mkdir(parents=True, exist_ok=True)
            selected.to_csv(destination / f'{marker}_neighbors.csv', index=False)
        print(f'Cutoff grid: exported full marker tables for {marker}', flush=True)
    summary.to_csv(output / 'cutoff_grid_summary.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, column, label in zip(axes, ['seed_coverage_percent', 'q_times_selected_directed_connections'],
                                   ['Eligible seed genes in largest component (%)', 'q × R (threshold × selected directed edges)']):
        axis.plot(summary.cutoff, summary[column], 'o-', markersize=4)
        axis.set_xlabel('Storey q-value cutoff')
        axis.set_ylabel(label)
        axis.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
        axis.grid(alpha=.3)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'cutoff_grid.{suffix}', dpi=180)
    plt.close(fig)
    (output / 'summary.json').write_text(json.dumps({
        'run_directory': str(root), 'method': 'storey', 'cutoffs': cutoffs.tolist(),
        'eligible_seed_genes': int(reference.sum()),
        'connectivity': 'weak; largest by total node count; equal sizes use lowest root ID',
        'correction_family': 'existing full genome run; no subset readjustment',
    }, indent=2) + '\n', encoding='utf-8')
    (output / 'README.md').write_text(
        '# Fixed-cutoff review\n\n'
        '`cutoff_grid_summary.csv` and `cutoff_grid.png/pdf/svg` show seed coverage '
        'and q × R at each requested Storey cutoff. R counts all selected directed '
        'connections, not only those in the largest component. Coverage uses the '
        'eligible seed set in the run; components are weakly connected.\n\n'
        'The default grid is 0.000005 through 0.000585 in steps of 0.000020. '
        '0.000600 is not on this grid. Coverage at 0.000165 need not reach 80%.\n\n'
        '`marker_lists/q_*/` contains three full marker tables per cutoff, sorted '
        'by adjusted value. Incoming means neighbor to marker; outgoing means '
        'marker to neighbor. Reciprocal neighbors have two directed rows. '
        '`neighbor_is_reference_seed` identifies eligible reference seeds. '
        'All original fit columns (including AIC, BIC and adjusted R-squared) are retained.\n\n'
        'Existing residual normality results are joined when available. Missing '
        'normality values mean not tested in that diagnostic family, not a passed '
        'test. Normality adjustments retain their original diagnostic family. '
        'Interaction adjustments retain the full genome test family.\n\n'
        'These are exploratory cutoff comparisons. q × R is a descriptive '
        'false-discovery estimate, not a guaranteed count or bound for the '
        'data-selected network. Direction describes the regression, not established causation.\n',
        encoding='utf-8',
    )
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cutoffs', type=float, nargs='+')
    args = parser.parse_args()
    print(export_grid(args.run_dir, args.output, args.cutoffs))
