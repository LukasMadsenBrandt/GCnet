#!/usr/bin/env python3
"""Review model-specific coverage trade-offs, then compare at a chosen median cutoff."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.pipeline.export_seed_coverage_milestones import export_milestones
from scripts.pipeline.export_cutoff_grid import export_grid
from scripts.pipeline.package_genome_followup_results import _load_runs, _common_pairs, MODELS
from scripts.pipeline.compare_genome_models import _best_count_table


def selected_median(cutoffs):
    values = np.asarray(cutoffs, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0) or np.any(values > 1):
        raise ValueError('Provide exactly three finite cutoffs in (0, 1], ordered model0 model1 model2')
    return float(np.median(values))


def validate_runs(paths):
    runs = _load_runs(paths, 'storey')
    reference = runs['model0']['genes']
    for model, run in runs.items():
        genes = run['genes']
        if not np.array_equal(genes.gene_id.to_numpy(), np.arange(len(genes))):
            raise ValueError('Coverage scans require ordered contiguous gene IDs')
        if not genes.reference_seed.equals(reference.reference_seed):
            raise ValueError(f'{model} has different eligible seed membership')
    return runs


def plot_tradeoffs(frame, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    specs = [
        ('achieved_seed_coverage_percent', 'q_times_selected_directed_connections', 'linear'),
        ('achieved_seed_coverage_percent', 'q_times_selected_directed_connections', 'log'),
        ('cutoff', 'achieved_seed_coverage_percent', 'linear'),
        ('cutoff', 'q_times_selected_directed_connections', 'linear'),
    ]
    labels = {'achieved_seed_coverage_percent': 'Eligible seed coverage (%)',
              'q_times_selected_directed_connections': 'q × R (descriptive)',
              'cutoff': 'Storey q-value cutoff'}
    for ax, (x, y, scale) in zip(axes.flat, specs):
        for model in MODELS:
            rows = frame[frame.model == model]
            ax.plot(rows[x], rows[y], 'o-', label=model, markersize=4)
        ax.set(xlabel=labels[x], ylabel=labels[y], yscale=scale)
        ax.grid(alpha=.3)
        ax.legend()
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'model_coverage_tradeoffs.{suffix}', dpi=180)
    plt.close(fig)


def review(paths, output, maximum=.005, cutoffs=None):
    runs = validate_runs(paths)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'README.md').write_text(
        '# Coverage-based model review\n\n'
        'The coverage stage independently finds the first complete q-value tied block '
        'reaching each 50–95% eligible-seed coverage target, in 5% steps. Coverage is '
        'measured in the largest weak component; R counts all selected directed edges. '
        'Each model retains its original genome-wide adjustment family.\n\n'
        'model_coverage_tradeoffs.csv and PNG/PDF/SVG plots support discussion of '
        'cutoffs. An elbow is not assumed to exist, and its location depends on axes '
        'and range. No automatic optimal cutoff is claimed. q × R is descriptive, '
        'not a guaranteed bound on false edges in a data-selected network.\n\n'
        'After choosing three model-specific cutoffs, rerun with --selected-cutoffs '
        'in model0/model1/model2 order. The exact numerical median is used to intersect '
        'the three sets of directed pairs. selected_model_cutoffs.csv reports each '
        'model at its own chosen threshold; shared_cutoff_models.csv reports the common '
        'threshold. Full marker exports include fit diagnostics and seed membership. '
        'Common-pair tables and best-model counts compare AIC, BIC and adjusted R² '
        'only within this selected intersection, with seed-to-seed counts separately. '
        'Existing normality diagnostics retain their original correction families; '
        'missing values are untested, not passed. Recompute common-pair normality '
        'with add_common_pair_normality.py if needed.\n', encoding='utf-8')
    if cutoffs is None:
        frames = []
        for model, run in runs.items():
            print(f'Coverage review: {model}', flush=True)
            destination = output / model
            export_milestones(run['root'], destination, fractions=tuple(i / 100 for i in range(50, 100, 5)),
                              maximum_cutoff=maximum, summary_only=True)
            frame = pd.read_csv(destination / 'seed_coverage_milestones.csv')
            frame.insert(0, 'model', model)
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
        frame.to_csv(output / 'model_coverage_tradeoffs.csv', index=False)
        plot_tradeoffs(frame, output)
        metadata = {'stage': 'coverage_complete_awaiting_cutoff_selection', 'maximum_scanned_cutoff': maximum}
    else:
        median = selected_median(cutoffs)
        own, shared = [], []
        for model, cutoff in zip(MODELS, cutoffs):
            root = runs[model]['root']
            for label, value, rows in (('selected', cutoff, own), ('shared', median, shared)):
                destination = output / f'{model}_{label}_cutoff'
                export_grid(root, destination, [value])
                frame = pd.read_csv(destination / 'cutoff_grid_summary.csv')
                frame.insert(0, 'model', model)
                rows.append(frame)
        pd.concat(own).to_csv(output / 'selected_model_cutoffs.csv', index=False)
        pd.concat(shared).to_csv(output / 'shared_cutoff_models.csv', index=False)
        common = _common_pairs(runs, 'storey', median, output)
        import duckdb
        with duckdb.connect() as connection:
            connection.read_parquet(str(output / common['parquet'])).create_view('common_pairs')
            connection.execute('CREATE VIEW seed_pairs AS SELECT * FROM common_pairs '
                               'WHERE source_is_reference_seed AND target_is_reference_seed')
            _best_count_table(connection, 'common_pairs').to_csv(output / 'best_model_counts_common.csv', index=False)
            _best_count_table(connection, 'seed_pairs').to_csv(output / 'best_model_counts_common_seed.csv', index=False)
        metadata = {'stage': 'comparison_complete', 'chosen_cutoffs': dict(zip(MODELS, cutoffs)),
                    'median_common_cutoff': median, 'common': common}
    metadata['runs'] = {model: {'root': str(run['root']), 'fingerprint': run['manifest'].get('fingerprint')}
                        for model, run in runs.items()}
    (output / 'review_summary.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        parser.add_argument('--' + model, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-cutoff', type=float, default=.005)
    parser.add_argument('--selected-cutoffs', type=float, nargs=3)
    args = parser.parse_args()
    print(review({model: getattr(args, model) for model in MODELS}, args.output,
                 args.max_cutoff, args.selected_cutoffs))
