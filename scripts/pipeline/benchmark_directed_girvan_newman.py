#!/usr/bin/env python3
"""Bounded, resumable directed edge-betweenness community feasibility benchmark."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MARKERS = ('ZEB2', 'ZBTB18', 'MECP2')
SCHEMA = 1


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def read_json(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def peak_rss_mib():
    # Linux reports KiB, macOS reports bytes. Includes native igraph allocations.
    amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return amount / (1024 ** 2 if sys.platform == 'darwin' else 1024)


def progress(output, stage, **details):
    atomic_json(output / 'progress.json', dict(stage=stage, started_at=time.time(), **details))
    print(f'Directed GN: stage={stage} ' + ' '.join(f'{k}={v}' for k, v in details.items()), flush=True)


def prepare_graph(root, cutoff):
    import igraph as ig
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    genes = pd.read_csv(root / 'genes.csv', keep_default_na=False)
    required = {'gene_id', 'gene', 'reference_seed'}
    if not required.issubset(genes.columns):
        raise ValueError(f'genes.csv must contain {sorted(required)}')
    if not genes.gene_id.is_unique or not genes.gene.is_unique:
        raise ValueError('Gene IDs and names must be unique')
    flags = genes.reference_seed.astype(str).str.lower()
    if not flags.isin(['true', 'false']).all():
        raise ValueError('reference_seed must contain true/false values')
    genes['reference_seed'] = flags.eq('true')
    genes = genes.sort_values('gene', kind='stable').reset_index(drop=True)
    identifiers = pd.Index(genes.gene_id)
    pieces = []
    previous_q = -np.inf
    paths = sorted((root / 'adjusted').glob('*.parquet'))
    if not paths:
        raise ValueError('No adjusted Parquet shards found')
    for path in paths:
        table = pq.read_table(path, columns=['source_id', 'target_id', 'storey_q_value'])
        q = table['storey_q_value'].to_numpy()
        if not len(q):
            continue
        if not np.isfinite(q).all() or q[0] < previous_q or np.any(np.diff(q) < 0):
            raise ValueError('Expected finite, globally sorted Storey q-values')
        previous_q = q[-1]
        count = int(np.searchsorted(q, cutoff, side='right'))
        if count:
            source = identifiers.get_indexer(table['source_id'].to_numpy()[:count])
            target = identifiers.get_indexer(table['target_id'].to_numpy()[:count])
            if np.any(source < 0) or np.any(target < 0):
                raise ValueError('Edge endpoint absent from genes.csv')
            if np.any(source == target):
                raise ValueError('Self edges are not expected in this run')
            pieces.append(np.column_stack((source, target)))
        if count < len(q):
            break
    if not pieces:
        raise ValueError('No edges pass the requested cutoff')
    edges = np.concatenate(pieces)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    if np.any(np.all(edges[1:] == edges[:-1], axis=1)):
        raise ValueError('Duplicate directed edges found; refusing to count them twice')
    graph = ig.Graph(n=len(genes), edges=edges.tolist(), directed=True)
    components = graph.connected_components(mode='weak')
    chosen = min(components, key=lambda group: (-len(group), min(group)))
    chosen = sorted(chosen)
    graph = graph.induced_subgraph(chosen)
    nodes = genes.iloc[chosen].reset_index(drop=True)
    # Explicit canonical vertex and edge order, including after induced_subgraph.
    graph = ig.Graph(n=len(nodes), edges=sorted(graph.get_edgelist()), directed=True)
    seed_total = int(genes.reference_seed.sum())
    info = {
        'cutoff': cutoff, 'method': 'storey', 'eligible_genes': len(genes),
        'eligible_seed_genes': seed_total, 'selected_network_directed_edges': len(edges),
        'largest_component_nodes': graph.vcount(),
        'largest_component_directed_edges': graph.ecount(),
        'largest_component_seed_genes': int(nodes.reference_seed.sum()),
        'seed_coverage_percent': 100 * int(nodes.reference_seed.sum()) / seed_total if seed_total else None,
        'strong_component_count': len(graph.connected_components(mode='strong')),
        'unit_edge_weights': True, 'directions_preserved': True,
        'initial_component': 'largest weak component; equal sizes use smallest gene name',
        'markers_present': {m: m in set(nodes.gene) for m in MARKERS},
    }
    digest = hashlib.sha256(nodes.to_csv(index=False).encode('utf-8'))
    digest.update(np.asarray(graph.get_edgelist(), dtype='<i8').tobytes())
    info['graph_fingerprint'] = digest.hexdigest()
    return graph, nodes, info


def canonical_partition(graph):
    groups = sorted(graph.connected_components(mode='weak'), key=lambda g: (-len(g), min(g)))
    membership = [0] * graph.vcount()
    for component, group in enumerate(groups, 1):
        for vertex in group:
            membership[vertex] = component
    return groups, membership


def choose_edge(graph, sources=None):
    import numpy as np
    start = time.perf_counter()
    scores = np.asarray(graph.edge_betweenness(directed=True, weights=None, sources=sources))
    seconds = time.perf_counter() - start
    edge_id, maximum, ties = choose_from_scores(scores)
    return edge_id, maximum, ties, seconds


def choose_from_scores(scores):
    import numpy as np
    scores = np.asarray(scores)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError('No finite edge betweenness values')
    maximum = float(scores.max())
    if maximum <= 0:
        raise ValueError('Selected sources reach no remaining edges; use exact mode or more sources')
    # Edges remain in lexicographic source/target order after individual deletions.
    edge_id = int(np.argmax(scores))
    return edge_id, maximum, int(np.count_nonzero(scores == maximum))


def timing_estimate(state):
    records = state.get('removals', [])
    if not records:
        return {'measured_recalculations': 0, 'estimated_seconds_to_first_split': None,
                'note': 'No complete recalculation yet; increase the time budget or benchmark source sampling.'}
    median = statistics.median(r['step_seconds'] for r in records)
    first_split = next((r['step'] for r in records if r['weak_components'] > 1), None)
    return {
        'measured_recalculations': len(records),
        'median_step_seconds': median,
        'minimum_betweenness_seconds': min(r['betweenness_seconds'] for r in records),
        'maximum_betweenness_seconds': max(r['betweenness_seconds'] for r in records),
        'seconds_for_additional_removals_at_observed_rate': {
            str(k): k * median for k in (10, 100, 1000, 10000)
        },
        'full_edge_removal_seconds_at_observed_rate': median * state['initial_edges'],
        'first_split_after_removals': first_split,
        'observed_compute_seconds_to_first_split': (
            sum(r['step_seconds'] for r in records[:first_split]) if first_split is not None else None
        ),
        'estimated_seconds_to_first_split': None,
        'note': 'Constant-rate workload scenarios, not a completion forecast or bound. '
                'Graph fragmentation changes cost. Removals required for a useful partition are unknown. '
                'Sampled timings do not estimate exact runtime.',
    }


def export_partition(graph, nodes, output, step):
    groups, membership = canonical_partition(graph)
    frame = nodes.copy()
    frame['component_id'] = membership
    frame['component_size'] = [len(groups[c - 1]) for c in membership]
    path = output / f'partition_step_{step:06d}.csv'
    temporary = path.with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)
    return path.name


def benchmark_worker(root, output, cutoff, max_removals, sources, sample_seed, plan_only,
                     stop_components, backend='igraph', gpu_device=0):
    try:
        import igraph as ig
        import numpy as np
        begin = time.perf_counter()
        progress(output, 'loading_graph')
        graph, nodes, info = prepare_graph(root, cutoff)
        info['preparation_seconds'] = time.perf_counter() - begin
        info['peak_rss_mib'] = peak_rss_mib()
        info['backend'] = 'cuGraph GPU' if backend == 'cugraph' else 'igraph CPU'
        info['igraph_version'] = ig.__version__
        info['python_version'] = platform.python_version()
        info['machine'] = platform.machine()
        info['processor'] = platform.processor()
        source_vertices = None
        if sources:
            if sources > graph.vcount():
                raise ValueError('--sources exceeds largest-component node count')
            source_vertices = sorted(np.random.default_rng(sample_seed).choice(graph.vcount(), sources, replace=False).tolist())
        gpu = None
        gpu_validation = None
        if backend == 'cugraph' and not plan_only:
            if sources:
                raise ValueError('GPU mode currently validates exact all-source scores only; use --sources 0')
            from scripts.pipeline.directed_betweenness_gpu import CuGraphBetweenness
            progress(output, 'gpu_initialization')
            initialization_start = time.perf_counter()
            gpu = CuGraphBetweenness(gpu_device)
            info['gpu'] = gpu.metadata
            progress(output, 'gpu_small_graph_validation')
            gpu_validation = dict(small_graphs=gpu.validate_small_graphs())
            info['gpu_initialization_and_validation_seconds'] = time.perf_counter() - initialization_start
            atomic_json(output / 'gpu_validation.json', gpu_validation)
        spec = dict(schema=SCHEMA, graph_fingerprint=info['graph_fingerprint'], cutoff=cutoff,
                    igraph_version=ig.__version__, numpy_version=np.__version__,
                    source_vertices=source_vertices, sample_seed=sample_seed,
                    algorithm='directed unit-weight edge betweenness; weak splits',
                    tie_break='lexicographic gene names among exactly equal maximum scores')
        if backend == 'cugraph':
            spec['backend'] = backend
            spec['gpu'] = gpu.metadata if gpu is not None else None
        saved = read_json(output / 'state.json')
        if not plan_only and saved and saved['specification'] != spec:
            raise ValueError('Checkpoint graph/settings/backend mismatch; use a different output directory')
        old_info = read_json(output / 'graph_summary.json')
        if old_info and (old_info['graph_fingerprint'] != info['graph_fingerprint'] or old_info['cutoff'] != cutoff):
            raise ValueError('Output directory belongs to a different graph; use a new directory')
        atomic_json(output / 'graph_summary.json', info)
        if plan_only:
            atomic_json(output / 'summary.json', dict(status='planned', graph=info,
                        computation='no betweenness calculated', sources=sources or 'all'))
            return
        state = saved or dict(specification=spec, initial_edges=graph.ecount(), removals=[])
        for record in state['removals']:
            edge_id = graph.get_eid(record['source_vertex'], record['target_vertex'], directed=True, error=True)
            graph.delete_edges(edge_id)
        step = len(state['removals'])
        progress(output, 'ready', committed_removals=step, nodes=graph.vcount(), edges=graph.ecount())
        partition_file = export_partition(graph, nodes, output, step)
        stop_reason = 'removal_budget'
        first_gpu_pass = True
        while step < max_removals and graph.ecount():
            if stop_components and len(graph.connected_components(mode='weak')) >= stop_components:
                stop_reason = 'component_target'
                break
            progress(output, 'betweenness', committed_removals=step, remaining_edges=graph.ecount(), sources=sources or 'all')
            started = time.perf_counter()
            validation_seconds = 0.0
            gpu_timings = {}
            if gpu is None:
                edge_id, value, ties, computation = choose_edge(graph, source_vertices)
            else:
                from scripts.pipeline.directed_betweenness_gpu import compare_scores
                scores, gpu_timings = gpu.scores(graph)
                edge_id, value, ties = choose_from_scores(scores)
                computation = gpu_timings['gpu_betweenness_seconds']
                if first_gpu_pass:
                    # Check the real graph as well as tiny fixtures before committing
                    # any GPU removal. Report validation outside steady-state timing.
                    progress(output, 'gpu_full_graph_validation', committed_removals=step)
                    validation_started = time.perf_counter()
                    reference = np.asarray(graph.edge_betweenness(directed=True, weights=None))
                    cpu_seconds = time.perf_counter() - validation_started
                    parity = compare_scores(reference, scores)
                    repeated, repeated_timings = gpu.scores(graph)
                    repeatability = compare_scores(scores, repeated)
                    validation_seconds = time.perf_counter() - validation_started
                    gpu_validation['full_graph'] = dict(
                        cpu_parity=parity, repeatability=repeatability,
                        at_committed_removals=step, cpu_betweenness_seconds=cpu_seconds,
                        first_gpu_pass=gpu_timings, repeat_gpu_pass=repeated_timings,
                        cpu_vs_gpu_core_speedup=cpu_seconds / computation if computation else None,
                        cpu_vs_gpu_with_conversion_speedup=cpu_seconds / gpu_timings['gpu_total_seconds'],
                        validation_seconds=validation_seconds,
                    )
                    atomic_json(output / 'gpu_validation.json', gpu_validation)
                    first_gpu_pass = False
            source, target = graph.es[edge_id].tuple
            graph.delete_edges(edge_id)
            groups, membership = canonical_partition(graph)
            step += 1
            marker_sizes = {}
            for marker in MARKERS:
                hits = np.flatnonzero(nodes.gene.to_numpy() == marker)
                marker_sizes[marker] = len(groups[membership[int(hits[0])] - 1]) if len(hits) else None
            record = dict(step=step, source_vertex=source, target_vertex=target,
                          Genefrom=str(nodes.iloc[source].gene), Geneto=str(nodes.iloc[target].gene),
                          edge_betweenness=value, tied_maximum_edges=ties,
                          betweenness_seconds=computation,
                          step_seconds=time.perf_counter() - started - validation_seconds,
                          validation_seconds=validation_seconds, gpu_timings=gpu_timings,
                          weak_components=len(groups), largest_component_nodes=len(groups[0]),
                          marker_component_sizes=marker_sizes, peak_rss_mib=peak_rss_mib())
            state['removals'].append(record)
            atomic_json(output / 'state.json', state)
            partition_file = export_partition(graph, nodes, output, step)
            progress(output, 'checkpointed', committed_removals=step, weak_components=len(groups),
                     betweenness_seconds=round(computation, 3))
        if not graph.ecount():
            stop_reason = 'no_edges_remaining'
        elif stop_components and len(graph.connected_components(mode='weak')) >= stop_components:
            stop_reason = 'component_target'
        atomic_json(output / 'summary.json', dict(
            status='benchmark_complete', stop_reason=stop_reason, graph=info,
            committed_removals=step, mode='sampled_sources' if sources else 'exact',
            invocation_seconds=time.perf_counter() - begin, peak_rss_mib=peak_rss_mib(),
            latest_partition=partition_file, timing=timing_estimate(state), gpu_validation=gpu_validation,
        ))
    except BaseException as error:
        atomic_json(output / 'summary.json', dict(status='failed', error=f'{type(error).__name__}: {error}'))
        traceback.print_exc()
        raise


@contextlib.contextmanager
def output_lock(output):
    import fcntl
    with (output / '.benchmark.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another benchmark is running in this output directory') from error
        yield


def terminate_worker(process):
    process.terminate()
    process.join(3)
    if process.is_alive():
        process.kill()
        process.join(3)


def supervise(root, output, *, cutoff=.000165, max_removals=3, max_seconds=600,
              sources=0, sample_seed=0, plan_only=False, stop_components=None,
              backend='igraph', gpu_device=0):
    root, output = Path(root).resolve(), Path(output).resolve()
    if (root / 'genome_fdr').is_dir():
        root /= 'genome_fdr'
    if not math.isfinite(cutoff) or not 0 < cutoff <= 1:
        raise ValueError('cutoff must be in (0, 1]')
    if max_removals < 1 or sources < 0 or sample_seed < 0:
        raise ValueError('Positive removal budget and nonnegative sources/seed required')
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_seconds must be finite and positive')
    if stop_components is not None and stop_components < 2:
        raise ValueError('stop_components must be at least 2')
    if backend not in ('igraph', 'cugraph') or gpu_device < 0:
        raise ValueError('Choose igraph or cugraph backend and a nonnegative GPU device')
    if backend == 'cugraph' and sources:
        raise ValueError('GPU mode currently validates exact all-source scores only; use --sources 0')
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        atomic_json(output / 'summary.json', dict(status='running'))
        progress(output, 'starting_worker')
        worker = multiprocessing.get_context('spawn').Process(target=benchmark_worker, args=(
            root, output, cutoff, max_removals, sources, sample_seed, plan_only, stop_components,
            backend, gpu_device))
        start = time.monotonic()
        worker.start()
        stopped = None
        last_heartbeat = start
        try:
            while worker.is_alive():
                elapsed = time.monotonic() - start
                if elapsed >= max_seconds:
                    stopped = 'time_limit'
                    break
                worker.join(min(1.0, max_seconds - elapsed))
                if time.monotonic() - last_heartbeat >= 15:
                    current = read_json(output / 'progress.json', {})
                    print(f'Directed GN: elapsed={time.monotonic() - start:.1f}s '
                          f'stage={current.get("stage")} committed_removals={current.get("committed_removals", 0)}', flush=True)
                    last_heartbeat = time.monotonic()
        except KeyboardInterrupt:
            stopped = 'interrupted'
        finally:
            if worker.is_alive():
                terminate_worker(worker)
        if stopped:
            state = read_json(output / 'state.json', {})
            current = read_json(output / 'progress.json', {})
            atomic_json(output / 'summary.json', dict(
                status='paused', reason=stopped, interrupted_phase=current,
                incomplete_betweenness_elapsed_seconds=(
                    max(0, time.time() - current['started_at'])
                    if current.get('stage') == 'betweenness' else None
                ),
                committed_removals=len(state.get('removals', [])),
                invocation_seconds=time.monotonic() - start,
                timing=timing_estimate(state),
                resume='Completed removals are retained. The interrupted calculation restarts.',
            ))
        elif worker.exitcode != 0:
            result = read_json(output / 'summary.json', {})
            if result.get('status') != 'failed':
                atomic_json(output / 'summary.json', dict(status='failed', worker_exitcode=worker.exitcode))
        return read_json(output / 'summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cutoff', type=float, default=.000165)
    parser.add_argument('--max-removals', type=int, default=3, help='Cumulative removal limit including checkpoints')
    parser.add_argument('--max-seconds', type=float, default=600, help='Wall-time budget per invocation, including loading')
    parser.add_argument('--stop-components', type=int, help='Optional weak-component target')
    parser.add_argument('--sources', type=int, default=0, help='0=exact; positive=fixed sampled source count (approximation)')
    parser.add_argument('--sample-seed', type=int, default=0)
    parser.add_argument('--backend', choices=('igraph', 'cugraph'), default='igraph')
    parser.add_argument('--gpu-device', type=int, default=0)
    parser.add_argument('--plan', action='store_true', help='Load and audit graph; no betweenness')
    args = parser.parse_args()
    result = supervise(args.run_dir, args.output, cutoff=args.cutoff, max_removals=args.max_removals,
                       max_seconds=args.max_seconds, sources=args.sources, sample_seed=args.sample_seed,
                       plan_only=args.plan, stop_components=args.stop_components,
                       backend=args.backend, gpu_device=args.gpu_device)
    print(json.dumps(result, indent=2))
    if result['status'] == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
