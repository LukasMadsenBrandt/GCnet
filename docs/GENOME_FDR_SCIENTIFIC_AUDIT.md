# Scientific audit of the genome-wide interaction workflow

## Status

The existing genome-wide network results are exploratory. Their computational
feasibility and file-generation results remain useful, but biological counts,
cutoffs, components, marker neighbours, and model rankings must be regenerated
after the preprocessing specification is settled.

This document records each material decision, its purpose, its assumptions, and
the evidence required before the result can be treated as final. The raw-data
figures below are reproduced by `scripts/pipeline/audit_kutsche_preprocessing.py`.

## Raw input and sample design

| Decision or fact | Purpose | Audit result | Consequence |
|---|---|---|---|
| Use WT columns only | Analyse the intended condition | 35 WT samples were found: 5 days with 7 independent biological samples per day | Correct for the current question |
| Keep all samples separate | Preserve biological replication | No replicate aggregation occurs in the FDR workflow | Correct; regression has 35 observations |
| Treat day as numeric 0, 1, 2, 3, 4 | Fit linear and quadratic time trends | This assumes equally spaced and meaningfully ordered collection times | Confirm the actual collection spacing before final analysis |
| Use gene symbols as identifiers | Join expression, seed, and marker files | 56,269 source rows contain 56,267 unique identifiers | Identifier handling must be documented |
| Resolve duplicate identifiers by their mean | Produce one profile per identifier | Only `Mar-01` and `Mar-02` are duplicated, with two distinct profiles each | Determine what these rows represent; averaging raw counts is not automatically justified |
| Use `unique_genes.txt` as the seed list | Mark the reference genes | The file has 2,415 names; 2,321 occur in the raw table and 94 do not. The 94 absent names appear to be additional aliases, but this requires confirmation | Refer to the matched reference set by its measured size instead of calling the file a 2,310-gene list |

## Preprocessing

### Cross-sample normalization

The completed genome runs used DESeq-style median-ratio size factors, followed
by `log1p`. Median-ratio normalization constructs a shared gene-wise reference
from the sample collection and estimates each sample's factor relative to that
reference. It preserves 35 separate columns, but the transformed value in one
sample depends on other samples. It therefore conflicts with a strict
sample-local preprocessing requirement.

Removing this normalization has a separate risk. Raw library totals range from
26,233,929 to 35,326,100 reads, a 1.347-fold range, and their Pearson
correlation with day is -0.689. Mean totals decline from approximately 32.1 and
32.9 million on days 0 and 1 to 28.8 and 28.0 million on days 3 and 4. Because
the predictor and target come from the same sample, sequencing depth can create
shared variation between them. The time terms can absorb an average time trend,
but they do not necessarily remove sample-to-sample depth variation within each
day.

The primary rerun can follow a pure elementwise-log specification, but a
sample-local depth sensitivity analysis is required. Suitable candidates are a
library-size covariate in the regression or a scaling factor computed only from
the sample being transformed. Each has assumptions and must be labelled as a
sensitivity analysis rather than silently added to the primary model.

### Eligibility

The completed runs used this rule:

> Retain a gene when its raw count is at least 10 in at least 7 of all 35
> samples.

This is a global rule. It is not "at least 5 of 7 samples on every day" or any
other per-day rule. It retained 24,597 unique identifiers. Among the retained
source rows:

- 165 have no positive count on at least one complete day;
- 2,990 contain at least one zero among the 35 samples;
- 21,609 are positive in all 35 samples.

The rule can therefore retain a gene because of support concentrated within a
small part of the time course. That matters for an interaction model intended
to compare expression trajectories.

The raw-data sensitivity grid shows the size of the choice:

| Per-day criterion, required on every day | Unique identifiers | Matched seed identifiers |
|---|---:|---:|
| Positive in 1/7 samples | 33,033 | 2,272 |
| Positive in 3/7 samples | 28,321 | 2,217 |
| Positive in 5/7 samples | 25,460 | 2,169 |
| Positive in 7/7 samples | 22,156 | 2,104 |
| Count >= 10 in 5/7 samples | 18,517 | 2,015 |
| Count >= 10 in 7/7 samples | 17,195 | 1,962 |

The universally detected set has daily raw-count quantiles that are stable in
the low tail: the 1st percentile is 2 on every day, the 5th percentile is 6 or
7, and the 10th percentile is 11 to 14. These values support a data-driven
discussion, but a quantile is descriptive evidence rather than an automatic
reliability threshold.

### `log(x)` and `log(1+x)`

`log(x)` is defined only for positive counts. It can be used without imputation
on the 22,156 unique identifiers detected in all 35 samples. `log(1+x)` also
handles zero and reduces the impact of the arbitrary pseudocount as counts grow.

On the universally detected source rows, `log(1+x) - log(x)` has:

- median 0.00312;
- 95th percentile 0.154;
- maximum 0.693, attained at count 1;
- 60,920 of 775,530 measurements above 0.10.

The transforms are nearly identical for moderate and large counts, but not for
the low-count tail. The transform and eligibility rule must therefore be chosen
together. A strict positive-in-all-samples family permits `log(x)`; a broader
family requires `log(1+x)` or an explicitly justified treatment of zeros.

A deterministic pilot on 65,536 unique directed pairs from the strict family
supports this distinction. All four rows belonging to the duplicated `Mar-01`
and `Mar-02` identifiers were excluded. `RPS24P18`, whose count is exactly 1 in
all 35 samples, was also excluded because a constant profile is not estimable.
The resulting pilot family contains 22,153 genes, and the pair sample covers
every gene as both predictor and target. Across the three models, the Spearman
correlation between the raw p-value rankings from `log(x)` and `log(1+x)` is
0.995 to 0.998, and 13 to 110 pairs change sides at raw p <= 1e-6. In contrast, sample-local
library scaling gives correlations of 0.621 to 0.875 with `log(x)`, and the old
DESeq route gives 0.518 to 0.778. Sequencing-depth treatment is therefore a
larger sensitivity than the choice between the two log transforms once the
family is restricted to universally detected genes. These sampled raw-p counts
are diagnostics only; they are not adjusted results or full-network estimates.

Seven groups, containing 25 genes in total, have exactly identical expression
profiles across all 35 samples. The sampled tests between members of these
groups were rejected by the numerical residual guard, as expected, because an
identical predictor and target profile produces zero residual variance. Model 1
also has a small number of predictor-squared designs that are rank deficient.
Every failed pair in the pilot was explained by one of these two known causes;
there were no unexplained numerical failures and no p-value underflow to zero.

## Regression models

For source gene `Predictor` and target gene `Target`, the three full models are:

- Model 0: `Target ~ 1 + T + T^2 + Predictor + T*Predictor`
- Model 1: Model 0 plus `Predictor^2`
- Model 2: Model 0 without `T^2`

The tested term is `T*Predictor`. With 35 observations, Models 0, 1, and 2 have
30, 29, and 31 residual degrees of freedom respectively. The implementation
residualizes predictor terms against the baseline time design and checks design
rank before fitting.

Under both raw-count log transforms on the universally detected rows, only one
predictor design is rank deficient for Models 0 and 2 and eight are rank
deficient for Model 1. This indicates that the strict family is computationally
estimable for almost every predictor, but it does not validate the linear-model
error assumptions.

The direction `Predictor -> Target` means that one gene is placed in the
predictor position and the other in the target position. There is no time lag,
intervention, or causal identification design. Results should be described as
directed interaction regressions or directed associations, not causal or
Granger-causal edges.

### Numerical residual guard

Earlier unfiltered runs produced near-perfect fits for extremely sparse target
profiles, including adjusted R-squared values of exactly 1 and enormous test
statistics. The residual guard rejects fits whose residual sum of squares is at
the floating-point noise scale relative to target variation. This removed the
known numerical artefacts. It prevents numerically meaningless tests from
entering the FDR procedure; it does not make sparse biological profiles
reliable, so eligibility is still required.

### Fit diagnostics

AIC, BIC, adjusted R-squared, and Shapiro-Wilk diagnostics are useful descriptive
checks. They have limits:

- AIC and BIC compare models fitted to the same response observations and use a
  Gaussian likelihood approximation.
- Adjusted R-squared measures in-sample fit and is not evidence of direction or
  causality.
- Shapiro-Wilk is run after selecting significant pairs. Its adjusted values
  belong to a separate, post-selection diagnostic family.
- A large normality p-value does not prove normality; a small value is evidence
  against the normality assumption.
- Residual normality does not test homoscedasticity, independence, influential
  samples, or functional-form correctness.

## Multiple testing and q-values

The genome family consists of every retained directed non-self pair, giving
`N*(N-1)` tests for `N` retained genes. Non-estimable tests are treated
conservatively as p=1 in the family size and cannot be selected.

BH and Storey values answer related but different questions. BH adjusted values
use the complete family size. Storey values multiply the BH-style adjustment by
an estimated null proportion `pi0`. Storey can gain power, but introduces an
additional estimate and assumptions. BH should therefore remain a primary or
at least mandatory sensitivity result.

Pooling the p-values defines the multiple-testing family. It does not alone
prove that BH controls FDR for these highly dependent tests. The original BH
result is for independent tests, with later results covering specified positive
dependence structures. Here, many tests share genes and the same 35 samples, so
the dependence structure needs explicit discussion. The Benjamini-Yekutieli
correction is a conservative arbitrary-dependence sensitivity option.

Log-space p-values are good defensive engineering for preserving the ranking of
extremely small probabilities. The filtered runs did not exhibit underflow:
their minimum positive p-values remained representable. Log space would not fix
the sparse-profile perfect-fit artefact because that problem arose before p-value
storage, in the regression residual variance. It should still be considered for
the revised implementation, especially if a broader gene family is tested.

The automatic rule chooses the largest complete q-value tie block satisfying
`q * R < 1`, where `R` is the number of selected directed connections. This is
an interpretable screening heuristic. It is not a literal guarantee that the
expected number of false edges is below one, because FDR controls an expected
false-discovery proportion and `R` is itself random. Reports must call it the
automatic q-value rule rather than an error-count guarantee.

## Networks and model comparison

Weak components ignore edge direction when determining connectivity. A marker
can therefore be in the largest component without having a direct selected
edge. Marker-neighbour tables and component membership answer different
questions and must not be interchanged.

The proposed consensus modules also use an undirected, unweighted projection.
This can identify stable communities, but it discards direction and q-value
magnitude. Consensus stability depends on the community algorithm, random
seeds, resolution, number of repeats, and stopping rule. It must be evaluated
across the chosen cutoff sequence before module memberships are interpreted.

The previous model comparison counted which model had the best AIC, BIC, or
adjusted R-squared among pairs significant in all three models. This is a
conditional comparison of a selected subset, not an unconditional statement
that one model is best genome-wide. A revised comparison should report:

1. selection size and seed coverage for each model under its own declared rule;
2. common-pair diagnostic comparisons as a conditional analysis;
3. sensitivity to a common fixed cutoff;
4. preferably, predictive or held-out performance if the sample size permits a
   defensible resampling design.

## What remains valid from the completed runs

The following engineering conclusions remain useful:

- all 35 WT samples were retained separately;
- GPU fitting, checkpointing, resumption, sorting, adjustment, and exports work;
- the complete directed genome family is computationally feasible;
- CPU/GPU numerical comparisons passed on benchmark batches;
- the residual guard removed the diagnosed floating-point perfect-fit artefact;
- the output formats for marker lists, components, and model comparisons are
  reusable.

The following scientific outputs must be rerun after preprocessing is fixed:

- all p-values and q-values;
- automatic and fixed cutoffs;
- edge and gene counts;
- components and seed coverage;
- marker neighbours;
- residual-normality tables;
- model rankings;
- consensus modules.

## Recommended decision path

The revised run plan is now fixed as follows:

1. Remove all source rows belonging to the duplicated identifiers `Mar-01` and
   `Mar-02`, require a positive raw count in all 35 samples, and remove the one
   constant profile. This produces one ordered family of 22,153 unambiguous and
   estimable genes for every run.
2. Use `log(x)` without DESeq normalization as the primary preprocessing.
3. Use `log(1+x)` on exactly the same 22,153 genes as a transformation
   sensitivity analysis.
4. Use full-table sample library totals as a separate sequencing-depth
   sensitivity: divide each sample by its own total relative to the median total,
   then apply `log(x)`. The common median only sets the unit and is absorbed by
   the regression intercept; the varying correction uses the individual
   sample's own library total.
5. Report that 2,321 of 2,415 seed identifiers map to the raw table and 2,104 of
   those belong to the final family. The 94 absent identifiers remain explicitly
   reported.
6. Treat directed tests between exactly identical expression profiles as
   non-estimable through the existing residual guard; retain them conservatively
   as p=1 placeholders in the multiple-testing family.
7. Run deterministic pilots for all three models. Check design rank,
   residual floor failures, p-value calibration diagnostics, underflow, leverage,
   heteroscedasticity, and influential observations.
8. Run the three models under the primary preprocessing, then repeat them for
   both sensitivities. All nine configurations plan 490,733,256 directed tests.
9. Report BH and Storey side by side, with a dependence sensitivity analysis.
10. Recreate network summaries and marker lists only from the revised runs.
11. Perform model comparison and consensus analysis after the revised edge
   families pass the statistical checks.

## Statistical references

- Benjamini Y, Hochberg Y. *Controlling the False Discovery Rate: A Practical
  and Powerful Approach to Multiple Testing* (1995).
- Benjamini Y, Yekutieli D. *The Control of the False Discovery Rate in Multiple
  Testing Under Dependency* (2001).
- Storey JD. *A Direct Approach to False Discovery Rates* (2002).
- Anders S, Huber W. *Differential expression analysis for sequence count data*
  (2010), for the median-ratio normalization definition.
