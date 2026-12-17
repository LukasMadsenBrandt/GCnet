# Coverage-based model comparison and network properties

Use the three `positive_log` runs: identical eligible genes, 35 biological samples,
log(raw count), and the original full-family Storey adjustments. Do not mix in
earlier normalization, log1p, or library-size sensitivity runs. Community detection
is deferred. These commands read existing results and do not rerun regressions.

## 1. Prepare coverage curves for discussion

From the repository root on the machine holding the completed runs:

```bash
python3 scripts/pipeline/review_coverage_models.py \
  --model0 results/pipeline/kutsche_genome_model0_positive_log_fdr_gpu/genome_fdr \
  --model1 results/pipeline/kutsche_genome_model1_positive_log_fdr_gpu/genome_fdr \
  --model2 results/pipeline/kutsche_genome_model2_positive_log_fdr_gpu/genome_fdr \
  --output results/pipeline/positive_log_coverage_model_review
```

Inspect `model_coverage_tradeoffs.csv` and `model_coverage_tradeoffs.png/pdf/svg`.
Each model is evaluated independently at 50%, 55%, …, 95% eligible-seed coverage.
The denominator should be 2,104 for these runs. Exact tied q-value blocks are
included. The default scan stops at q=0.005; if a coverage target is not reached,
the command reports that rather than inventing a cutoff. Increase `--max-cutoff`
only if needed; larger scans require more memory and time. Completed per-model
tables remain available if a subsequent model fails.

The graph is the largest weak component, selected by total node count. R includes
all selected directed edges, including edges outside that component. q × R is a
descriptive selection quantity, not a guaranteed false-edge count or bound after
data-dependent threshold selection. Linear and log-scale plots are both provided;
there need not be a unique elbow. Discuss three model-specific cutoffs before
claiming a preferred threshold or finalizing model selection.

For finer inspection of a model, `export_cutoff_grid.py --run-dir ... --output ...
--cutoffs ...` accepts an explicit grid and exports full marker tables.

## 2. Describe the existing Model 1 candidate network now

This uses the previously reviewed q=0.000165, explicitly as a candidate. If the
meeting changes it, rerun with the chosen cutoff in a separate output directory.

```bash
python3 scripts/pipeline/export_network_properties.py \
  --run-dir results/pipeline/kutsche_genome_model1_positive_log_fdr_gpu/genome_fdr \
  --cutoff 0.000165 \
  --output results/pipeline/model1_positive_log_network_q000165
```

This is CPU analysis; install `requirements-community.txt` if igraph is missing.
Exact node betweenness is computed once on the fixed graph, without source sampling
or edge removal. Its runtime must be measured independently of the earlier edge
betweenness benchmark. No full-size inputs are available in the local development
workspace; production results require running these commands on the data machine.

Files to review:

- `node_properties.csv`: all component genes, eligible-seed membership, in/out/total
  degree, distinct and reciprocal neighbors, strong-component membership,
  betweenness, and PageRank.
- `degree_distributions.csv` and PNG/PDF: count/fraction at every observed degree,
  including zero incoming or outgoing degree.
- `marker_properties.csv`, `seed_properties.csv`: subsets of the same table.
- `ranked_*.csv`: complete gene rankings, with gene-name tie breaks.
- `summary.json`: exact cutoff, graph fingerprint, node/edge/seed counts, density,
  reciprocity, and measured timing.
- `README.md`: definitions and interpretation.

All edges retain direction and weight 1. Total degree counts a reciprocal neighbor
twice; distinct neighbor count counts it once. Betweenness uses directed paths and
excludes endpoints. PageRank uses a numerical solver with damping 0.85 and uniform
teleportation. These are descriptive network properties, not tests of biological
regulation. Strongly connected components describe mutual directed reachability;
they are not inferred communities.

## 3. Finalize comparison after selecting the three cutoffs

Repeat the review command above with `--selected-cutoffs Q0 Q1 Q2`, replacing the
three placeholders with the chosen numeric values. This skips curve generation.
It computes their exact median and writes:

- `selected_model_cutoffs.csv`: each model at its own chosen threshold.
- `shared_cutoff_models.csv`: each model at the common median threshold.
- `model*_selected_cutoff/marker_lists/`: full marker tables at own thresholds.
- `common_pairs_storey_shared_cutoff.csv/parquet`: directed pairs selected by all
  three models at the median, with each model's AIC/BIC/adjusted R².
- `best_model_counts_common.csv`, `best_model_counts_common_seed.csv`: winner
  counts across all common pairs and the seed-to-seed subset.
- `review_summary.json`: chosen thresholds, exact median and source fingerprints.

The common-pair export reuses existing diagnostic joins. Existing Shapiro values
retain their original diagnostic correction families. Missing diagnostics mean
not tested. For comparable normality diagnostics, run
`add_common_pair_normality.py` on the new common-pair Parquet with the three
`positive_log` configs/runs; do not compare old-family normality q-values as if
they were adjusted over this new intersection. Model-fit winner counts describe
the selected common pairs, not all genome pairs.
