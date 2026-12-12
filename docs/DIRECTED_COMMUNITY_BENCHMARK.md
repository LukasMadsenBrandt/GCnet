# Directed community-detection feasibility

## Restricted-container GPU initialization

UCXX may inspect every host GPU through NVML during cuGraph import, including
devices unavailable to a container. This can raise `NVMLError_NoPermission`
before computation. The single-GPU adapter now sets
`UCX_CUDA_COPY_MAX_REG_RATIO=0.1` before importing RAPIDS, unless already set.
This retains UCX's default registration ratio and skips optional BAR1 auto-tuning;
it does not alter CUDA permissions, device selection or graph calculations.
The effective value is recorded in GPU metadata. No dependency reinstall is
needed for this fix. Rerun the same benchmark after pulling the update.

Sources: [UCXX import logic](https://github.com/rapidsai/ucxx/blob/branch-0.46/python/ucxx/ucxx/__init__.py)
and [UCX default](https://github.com/openucx/ucx/blob/v1.19.x/src/uct/cuda/cuda_copy/cuda_copy_md.c).

This benchmark operates on the largest **weakly connected component** of an
existing genome-wide Storey network. It preserves each directed arrow and gives
all edges weight 1. Reciprocal arrows remain separate. Neither q-values nor
regression coefficients weight shortest paths. Q-values only select the graph.

The initial proposed cutoff is 0.000165. This differs slightly from the earlier
coverage-selected 80% cutoff: load the graph from the completed genome run at the
specified cutoff rather than substituting an existing 80% edge export.

## Algorithm and reproducibility

The baseline exact mode uses igraph's compiled CPU directed edge-betweenness calculation.
It counts shortest paths following arrows, removes a maximum-betweenness edge,
and recomputes before the next removal. Communities are the weak components
remaining after removals. Strong components are reported initially as a graph
diagnostic; they are not the chosen community definition.

Gene names define canonical vertex order and directed pairs define canonical
edge order. Exactly tied maximum scores are resolved by lexicographic source,
then target gene name. No randomization is used in exact mode. A graph fingerprint,
cutoff, igraph version, NumPy version, and source settings protect checkpoint
compatibility. Near-equal floating-point scores are not merged into ties; identical
results across different software versions or hardware are not promised.

This produces a removal hierarchy, not an automatically optimal partition.
A first split can simply isolate a peripheral gene. Component sizes and marker
membership need interpretation before calling a partition useful. Regression
arrows do not establish causal regulation.

## Install and audit on the analysis machine

Install the optional backend into the same active environment as the pipeline:

```bash
python3 -m pip install -r requirements-community.txt

python3 scripts/pipeline/benchmark_directed_girvan_newman.py \
  --run-dir results/pipeline/kutsche_genome_model1_positive_log_fdr_gpu/genome_fdr \
  --cutoff 0.000165 \
  --output results/pipeline/model1_positive_log_directed_gn_q000165 \
  --plan
```

This reads the existing sorted adjusted shards only as far as the cutoff. It does
not refit models, recompute q-values, or perform community removal steps. It reports
the actual largest-component edge count, separately from all selected edges.

## Bounded exact benchmark

```bash
python3 scripts/pipeline/benchmark_directed_girvan_newman.py \
  --run-dir results/pipeline/kutsche_genome_model1_positive_log_fdr_gpu/genome_fdr \
  --cutoff 0.000165 \
  --output results/pipeline/model1_positive_log_directed_gn_q000165 \
  --max-removals 3 \
  --max-seconds 600
```

The wall-time budget includes child startup and graph preparation. A supervising
process terminates the worker even if it is inside a long native calculation.
Shutdown can add up to a few seconds. Progress is printed at least every 15 seconds
by the supervisor. There is no within-calculation percentage estimate.

A stopped invocation leaves completed removal checkpoints intact. Repeat the
command with a larger time budget to retry the interrupted calculation, or raise
`--max-removals` to continue the hierarchy. This limit is **cumulative**, not the
number of extra steps. An unfinished centrality calculation restarts from scratch.
Only one process may write to an output directory. Ctrl-C pauses the worker.

`--stop-components 2` optionally stops at the first weak split. The default does
not stop at a split, so three successive recalculations can be measured. A timeout
is a valid feasibility outcome and exits successfully with `status: paused`.
Dependency, input and worker errors exit unsuccessfully.

The CPU backend is not GPU accelerated and does not use a worker pool. The GPU
backend below accelerates the centrality calculation while retaining the same
sequential removal hierarchy and CPU component analysis.

## GPU exact benchmark

cuGraph supports directed, unweighted edge betweenness. This optional backend
uses all sources, double-precision unit edge weights and unnormalized scores.
Rebuilds, device synchronization, transfers and edge alignment are timed so that
kernel speed does not hide conversion costs. The graph is rebuilt after each
removal. Isolated vertices stay in the CPU graph used for component reporting;
their absence from a GPU edge list cannot contribute to unnormalized edge scores.

On the existing Python 3.12 / CUDA 12 analysis machine:

```bash
python3 -m pip install -r requirements-community-cuda12.txt

python3 scripts/pipeline/benchmark_directed_girvan_newman.py \
  --run-dir results/pipeline/kutsche_genome_model1_positive_log_fdr_gpu/genome_fdr \
  --cutoff 0.000165 \
  --backend cugraph \
  --output results/pipeline/model1_positive_log_directed_gn_q000165_gpu \
  --max-removals 3 \
  --max-seconds 600
```

The optional requirements pin cuGraph and cuDF to the same CUDA 12 RAPIDS release.
This GPU installation is separate from the CPU requirements. Missing CUDA/RAPIDS
or invalid GPU results cause an explicit error; there is no silent CPU fallback.
`--gpu-device 0` selects a device among the CUDA-visible devices. The benchmark
uses one GPU. `--plan` audits the graph without initializing CUDA.

Use a **new output directory** for GPU measurements: CPU and GPU checkpoint
specifications are intentionally incompatible. The original CPU benchmark stays
available for comparison. Each GPU invocation validates small directed fixtures,
then checks the first actual network calculation against igraph and repeats the
GPU calculation. Every edge score must agree within rtol=atol=1e-8, and the
selected edge must agree exactly. No GPU edge is removed before these checks
pass. The full-network CPU check adds approximately one CPU recalculation to
startup; the repeat adds one GPU recalculation. These validation costs are recorded
separately and excluded from steady-state step timing. Invocation time includes
them. Failure to validate is an error, not a CPU fallback.

`gpu_validation.json` and the final summary contain parity and repeatability
results and measured CPU/GPU speed ratios, both for the centrality call and with
GPU conversion/transfer overhead. Each committed step contains `gpu_timings`.
The device-memory number is a whole-device snapshot, **not peak process GPU
memory**, and may include other processes. Host peak RSS remains separate.

GPU reductions may have floating-point order differences. Stable gene ordering
and exact tie breaking are retained, but passing the repeated first-pass check
does not guarantee bitwise determinism of every later pass or on other hardware.
If nearly tied edges produce inconsistent winners, the run stops before its first
removal and the numerical policy needs review. No tolerance-based tie rule is
silently introduced. Sampled-source GPU mode is not enabled until its score
scaling and sampling semantics receive their own validation; `--sources` must be
zero with `--backend cugraph`.

GPU parity tests can be run on the analysis machine with:

```bash
python3 -m pytest tests/test_directed_betweenness_gpu.py -m cuda -q
```

The development environment has no usable GPU driver or RAPIDS installation;
local adapter tests use controlled fixtures and do not establish GPU performance.
Actual GPU validation occurs on the analysis machine before removal begins.

## Outputs and runtime interpretation

- `graph_summary.json`: cutoff, graph fingerprint, node/edge/seed counts, strong
  components, software versions, loading time and peak resident memory.
- `progress.json`: current stage, start time and last completed removal count.
- `state.json`: authoritative completed removal log and reproducibility settings.
  Each record includes removed genes, betweenness, exact-tie count, computation
  time, weak-component count, largest size and marker-component sizes.
- `partition_step_*.csv`: gene and seed metadata, component ID and size for a
  completed step. Components are ranked by size, with gene-order tie breaking.
  Step zero describes the original largest component. After abrupt termination,
  an export may lag the checkpoint; resuming regenerates the checkpoint partition.
- `summary.json`: completion/pause/error status, timings and workload scenarios.

Step timing includes betweenness, GPU conversion/transfers when selected, removal
and component analysis, but excludes checkpoint/export I/O and startup parity
validation. Invocation timing includes those operations. Peak RSS is
the worker's lifetime high-water memory usage, including native allocations.

Scenario estimates multiply the median observed step time by 10, 100, 1,000 or
10,000 additional removals. The full-edge-removal number is the same constant-rate
scenario extended to the initial edge count. **Neither is a completion prediction
or an upper bound**: fragmentation changes cost, and the number of removals needed
for a useful partition is unknown. The first split is recorded when observed;
its runtime is not predicted from the initial centrality pass. Early unweighted
exact centrality has O(V E) worst-case work per pass, and a complete standard
removal hierarchy has O(V E²) worst-case work.

## Optional approximation, only after reviewing the exact benchmark

Use a new output directory and add `--sources 128 --sample-seed 0` to benchmark
betweenness from a fixed subset of source vertices. All vertices and edges remain
in the graph; only the shortest-path source set is reduced. The chosen source
indices are saved. Scores are source-subset sums, not normalized estimates of the
exact all-source scores. The subset is reused after each removal.

If no sampled source can reach any remaining edge, the run stops with an explicit
error instead of deleting arbitrary zero-score edges. Use more sources or exact
mode in a new directory. Fixed sampling is reproducible but remains approximate;
it is not equivalent to exact deterministic Girvan–Newman. Compare source counts
and alternate seeds, and validate against exact removal sequences on smaller
graphs before interpreting sampled modules. Sampled runtime does not by itself
predict exact runtime.

## Validation and sources

Small-graph tests compare native directed betweenness with independent NetworkX
calculations; verify reciprocal directions, unit weights, exact cutoff inclusion,
largest-component extraction, resume parity, incompatible-checkpoint rejection,
and supervisor time limits. No full-size analysis is needed for these tests.

- [igraph directed edge-betweenness API](https://python.igraph.org/en/0.11.9/api/igraph.GraphBase.html#edge_betweenness)
- [igraph centrality complexity](https://igraph.org/c/html/0.10.17/igraph-Structural.html)
- [igraph community algorithms](https://igraph.org/c/html/0.10.17/igraph-Community.html)
- [cuGraph directed edge betweenness](https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.centrality.edge_betweenness_centrality/)
- [RAPIDS installation](https://docs.rapids.ai/install/)
