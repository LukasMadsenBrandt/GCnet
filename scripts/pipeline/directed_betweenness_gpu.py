"""Optional cuGraph adapter with explicit directed edge alignment and parity checks."""
from __future__ import annotations

import os
import time

import numpy as np


def configure_single_gpu_ucx():
    """Avoid UCXX's optional all-device NVML probe in restricted containers.

    UCXX skips BAR1 auto-tuning when this setting is explicit. Retain UCX's
    conservative 0.1 default and preserve any operator-provided value.
    This does not change CUDA device permissions or graph computations.
    """
    return os.environ.setdefault('UCX_CUDA_COPY_MAX_REG_RATIO', '0.1')


def align_scores(edges, result):
    """cuGraph returns unordered external src/dst IDs; align to canonical CPU edges."""
    required = {'src', 'dst', 'betweenness_centrality'}
    if not required.issubset(result.columns):
        raise ValueError(f'Unexpected cuGraph output columns: {list(result.columns)}')
    pairs = result[['src', 'dst']].to_numpy(dtype=np.int64)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    if not np.array_equal(pairs[order], edges):
        raise ValueError('cuGraph returned missing, duplicate, reversed or unexpected directed edges')
    scores = result.betweenness_centrality.to_numpy()[order]
    if scores.dtype != np.float64:
        raise ValueError(f'Expected float64 GPU scores; received {scores.dtype}. Check RAPIDS versions.')
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Nonfinite or negative GPU betweenness scores')
    return scores


def compare_scores(reference, candidate, *, rtol=1e-8, atol=1e-8):
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.shape != candidate.shape or not len(reference):
        raise ValueError('CPU/GPU score shape mismatch')
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError('Nonfinite scores in CPU/GPU comparison')
    maximum_error = float(np.max(np.abs(reference - candidate)))
    if not np.allclose(reference, candidate, rtol=rtol, atol=atol):
        raise ValueError(f'CPU/GPU directed betweenness parity failed; max absolute error={maximum_error}')
    same_edge = int(np.argmax(reference)) == int(np.argmax(candidate))
    if not same_edge:
        raise ValueError('CPU/GPU selected different maximum edges (possibly near-tie rounding). '
                         'No removal committed; inspect numerical tie handling before proceeding.')
    return dict(passed=True, max_absolute_error=maximum_error, rtol=rtol, atol=atol,
                same_selected_edge=same_edge)


class CuGraphBetweenness:
    """One-device exact all-source betweenness. No CPU fallback or source sampling."""

    def __init__(self, device=0):
        ucx_ratio = configure_single_gpu_ucx()
        try:
            from gene_analysis.analysis.cuda_environment import preload_cuda_wheel_libraries
            preload_cuda_wheel_libraries()
            import cupy as cp
            cp.cuda.Device(device).use()
            import cudf
            import cugraph
            cp.zeros(1).sum().get()
        except Exception as error:
            raise RuntimeError(
                'GPU backend initialization failed. Check RAPIDS dependencies and CUDA '
                'access in the active environment. No CPU fallback is used. '
                f'Original error: {error}'
            ) from error
        self.cp, self.cudf, self.cugraph = cp, cudf, cugraph
        props = cp.cuda.runtime.getDeviceProperties(device)
        name = props['name']
        self.metadata = dict(
            cugraph_version=cugraph.__version__, cudf_version=cudf.__version__,
            cupy_version=cp.__version__, device=device,
            gpu_name=name.decode() if isinstance(name, bytes) else str(name),
            compute_capability=f"{props['major']}.{props['minor']}",
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            ucx_cuda_copy_max_reg_ratio=ucx_ratio,
        )

    def scores(self, graph):
        cp, cudf, cugraph = self.cp, self.cudf, self.cugraph
        start = time.perf_counter()
        edges = np.asarray(graph.get_edgelist(), dtype=np.int64)
        if not graph.is_directed() or not len(edges):
            raise ValueError('GPU betweenness requires a nonempty directed graph')
        if not np.array_equal(np.lexsort((edges[:, 1], edges[:, 0])), np.arange(len(edges))):
            raise ValueError('CPU edges must be in canonical order')
        # Explicit float64 unit weights select double graph storage. BFS counts
        # hops; statistical weights never enter this graph or the centrality call.
        frame = cudf.DataFrame({
            'src': cp.asarray(edges[:, 0], dtype=cp.int32),
            'dst': cp.asarray(edges[:, 1], dtype=cp.int32),
            'unit_weight': cp.ones(len(edges), dtype=cp.float64),
        })
        gpu_graph = cugraph.Graph(directed=True)
        gpu_graph.from_cudf_edgelist(frame, source='src', destination='dst',
                                   edge_attr='unit_weight', renumber=True)
        cp.cuda.runtime.deviceSynchronize()
        built = time.perf_counter()
        if not gpu_graph.is_directed() or gpu_graph.number_of_edges() != graph.ecount():
            raise ValueError('GPU conversion changed directed edge count or orientation')
        result = cugraph.edge_betweenness_centrality(
            gpu_graph, k=None, normalized=False, weight=None, result_dtype=np.float64)
        cp.cuda.runtime.deviceSynchronize()
        computed = time.perf_counter()
        scores = align_scores(edges, result[['src', 'dst', 'betweenness_centrality']].to_pandas())
        ended = time.perf_counter()
        free, total = cp.cuda.runtime.memGetInfo()
        return scores, dict(
            gpu_graph_build_seconds=built - start,
            gpu_betweenness_seconds=computed - built,
            gpu_result_transfer_and_alignment_seconds=ended - computed,
            gpu_total_seconds=ended - start,
            device_used_mib_snapshot=(total - free) / 1024**2,
            device_total_mib=total / 1024**2,
        )

    def validate_small_graphs(self):
        import igraph as ig
        fixtures = [
            # Directed reciprocity, branching, fractional paths and an isolate.
            (5, [(0, 1), (0, 3), (1, 0), (1, 2), (2, 3), (3, 1)]),
            (6, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 3)]),
        ]
        checks = []
        for count, edges in fixtures:
            graph = ig.Graph(n=count, edges=edges, directed=True)
            reference = np.asarray(graph.edge_betweenness(directed=True, weights=None))
            first, _ = self.scores(graph)
            second, _ = self.scores(graph)
            checks.append(dict(cpu_parity=compare_scores(reference, first),
                               repeatability=compare_scores(first, second)))
        return dict(passed=True, fixtures=checks,
                    note='Numerical agreement and selected-edge repeatability on these fixtures; '
                         'not a guarantee of bitwise GPU determinism for arbitrary graphs.')
