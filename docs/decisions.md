# Project Decisions and Rationale

This file records decisions made for the microarray and pathway-informed
feature-selection work, why they were made, and what the experiments showed.
It separates implemented work from ideas that are still proposals. Results
below are exploratory and apply to the stated dataset and validation setup.

## Dataset and identifiers

### Add an external GPL96 cohort for bone-event transfer

- **Decision:** Prepare the 82 patient samples in GSE2603 with a usable binary
  `bm event` value and evaluate a model trained on GSE2034 once on GSE2603.
  Map `1` to positive bone event and `0` to negative bone event; exclude the
  39 of 121 GEO entries whose outcome is absent or `--`.
- **Why:** GSE2603 and GSE2034 share GPL96, and published cohort summaries
  describe 82 GSE2603 and 286 GSE2034 primary breast tumor samples with bone
  metastasis outcomes. This makes a same-platform external transfer check
  possible without mixing the cohorts for tuning.
- **Protocol:** Align the exact shared probe IDs; fit imputation, feature
  selection, scaling, and classifier settings using GSE2034 only. Select
  settings by inner stratified CV on GSE2034, then evaluate the chosen model
  on GSE2603 once. Do not use GSE2603 to tune or select features.
- **Outcome:** On 82 GSE2603 samples (14 positive, 68 negative), balanced
  accuracy was 0.4506 for univariate F-score, 0.4485 for hypergraph
  centrality, 0.4947 for mRMR, and 0.4317 for LASSO. Hypergraph accuracy was
  0.7439, illustrating why accuracy alone is misleading with this imbalance.
- **Limit:** The positive test class has only 14 samples. GSE2034's recorded
  bone relapse label and GSE2603's `bm event` label are treated as related
  binary endpoints, not guaranteed identical event/follow-up definitions.
  This is a directional exploratory transfer test, not clinical validation.
- **Evidence:** The GEO records are [GSE2034](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE2034)
  and [GSE2603](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE2603).
  A published analysis reports 286 and 82 samples, respectively, with the
  bone-metastasis endpoint ([study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4161863/)).


### Validate a third cohort on GPL96 without changing the endpoint meaning

- **Decision:** Register NCBI's GPL96 annotation and prepare GSE2034 using its
  exact GEO label characteristic, `bone relapses (1=yes, 0=no)`. Map the
  observed values to `bone_relapse` and `no_bone_relapse`; do not call the
  latter generally relapse-free.
- **Why:** GSE2034 adds a third cohort on another Affymetrix platform and
  checks that dataset configuration controls the same input, mapping, pathway,
  and selector workflow. Its target differs from the ALL/AML, breast-cancer vs
  normal, and TB tasks, so results must remain per dataset.
- **Input evidence:** The converted matrix contains 286 samples × 22,283 GPL96
  probes: 69 samples with recorded bone relapse and 217 without recorded bone
  relapse. GEO sample descriptions state that array images were globally
  scaled to a target intensity of 600. No extra expression transform was
  applied.
- **Annotation evidence:** 21,156/22,283 probes mapped (94.9%), 1,127 were
  unmapped, and 1,223 mapped to multiple symbols. KEGG incidence contains
  373 pathways and 66,214 memberships.
- **Nested-CV outcome:** With 5 outer folds × 3 repeats and 2 inner folds, mean
  balanced accuracy was 0.5890 for univariate F-score, 0.5788 for hypergraph
  centrality, 0.5646 for mRMR, and 0.6288 for LASSO. The hypergraph selector did
  not exceed the univariate baseline on this task. These within-cohort results
  are exploratory and not clinical or cross-cohort validation.
- **Status and limit:** Input conversion, annotation, pathway incidence, and
  nested selector evaluation passed. The target is a bone-relapse outcome, not
  a general breast-cancer diagnosis. It must not be pooled with the other
  datasets as if they share the same label definition.

### Preserve sample covariates and account for study sites

- **Decision:** Keep selected GEO sample characteristics in a separate table
  keyed by sample ID. For GSE37250, retain HIV status and geographical region
  when forming the active-TB versus latent-TB subset.
- **Why:** HIV status and site can affect measured expression and can be
  distributed differently across outcome classes. Preserving them makes later
  stratified or site-aware evaluation possible without sending sample data to
  the LLM agents or biological lookup services.
- **Evidence:** The prepared GSE37250 subset contains 195 active-TB and 167
  latent-TB samples. HIV status is nearly balanced within labels (active: 97
  negative/98 positive; latent: 83/84). Region is less balanced (active: 102
  Malawi/93 South Africa; latent: 71/96).
- **Status and limit:** Implemented in the GEO converter as an optional
  `sample_metadata.csv`, joined by sample ID. GSE37250 has only two study
  regions, so ordinary repeated random CV does not establish transfer to a
  held-out region. A two-direction leave-one-region-out experiment is now
  available; it is evidence about transfer between these two regions only.

### Evaluate selectors with each GSE37250 region held out

- **Decision:** Evaluate univariate F-score, hypergraph centrality, mRMR, and
  LASSO with Malawi and South Africa each used once as the held-out test group.
  Imputation, selection, scaling, and classifier tuning are fit only on the
  other region; selector and classifier settings are tuned by three-fold
  stratified inner CV within that training region.
- **Why:** Random splits can place samples from both regions in training and
  test sets, hiding site shift. Holding out a complete region is a direct first
  check of transfer to an unseen acquisition site.
- **Outcome:** Mean held-out-region balanced accuracy was 0.7959 for the
  univariate F-score baseline, 0.8043 for hypergraph centrality, 0.8024 for
  mRMR, and 0.7388 for LASSO. Jaccard overlap between the two region-specific
  selected sets was 0.0417, 0.0753, 0.0714, and 0.0101, respectively. Per-region
  results and selected probe IDs are recorded in
  `data/processed/GSE37250/site_transfer_results.json`.
- **Limit:** There are only two held-out tests, one per region; these are
  exploratory transfer results, not a stable estimate across many sites.
  Hypergraph centrality's 0.0084 mean balanced-accuracy difference from the
  baseline does not establish a reliable gain. Low selected-set overlap also
  indicates that the feature lists change substantially by training region.
  More independent sites and prospective cohorts are needed.

### Add GPL10558 and GSE37250 as a second-platform input validation

- **Decision:** Register the official NCBI GEO GPL10558 annotation and convert
  GSE37250 into the canonical sample-by-feature matrix and separate labels.
  For the initial two-class input, explicitly map active tuberculosis and
  latent TB infection and exclude the 175 other-disease samples.
- **Why:** This adds an Illumina platform and infectious-disease cohort to the
  Affymetrix examples, exercising the annotation registry on a different
  platform and disease group.
- **Input evidence:** The resulting subset has 362 samples and 47,323 probe
  features. GEO reports GenomeStudio processing with background subtraction
  and quantile normalization; no additional transformation was applied.
- **Mapping evidence:** 31,266/47,323 probes mapped to symbols (66.1%); 16,057
  were unmapped and 13 ambiguous. The current KEGG snapshot produced an
  incidence matrix of 47,323 features × 373 pathways with 65,235 memberships.
- **Status and limit:** Input parsing, ID-joined labels, platform mapping, and
  pathway-incidence validation passed. The cohort includes Malawi and South
  Africa sites; report site-aware limitations before any predictive evaluation.
  GPL10558 support is validated for this dataset, not yet a claim of universal
  support for all Illumina arrays.

### Resolve microarray annotations through a platform registry

- **Decision:** Store platform accession, array title, organism, source URL,
  local cache path, and probe/symbol column names together in
  `data/annotation/platforms.json`. Download a missing official annotation
  only when explicitly requested, and report its SHA-256 and exact-ID coverage.
- **Why:** Probe IDs and table schemas vary by array platform. A filename or a
  user's assumed platform is not enough to safely select a gene mapping.
- **What helped:** The shared loader now accepts compressed GEO annotation
  tables with comment preambles. GPL80 remains the Golub mapping; GPL570 has
  its own U133 Plus 2.0 schema (`ID` / `Gene symbol`). Unknown accessions fail
  with a request for a reviewed registry entry.
- **Validation:** A five-row GPL570 sample from NCBI GEO GSE18370 checks the
  source schema. The full GPL570 annotation was then parsed and checked against
  GSE42568, including exact-ID coverage and KEGG pathway incidence.
- **Limit:** GSE42568 is one cohort with imbalanced labels. Its nested-CV
  results do not establish external-cohort or clinical performance, and the
  agent graph was not run on it.

### Use the Golub leukemia data for the current binary experiment

- **Decision:** Use the Golub microarray data to distinguish ALL from AML.
- **Why:** It is the current project benchmark and has known sample labels.
- **What it means:** ALL and AML are labels for patient samples, not groups into
  which genes are divided.
- **Status:** Implemented in the notebook experiments. The matrix has 72
  samples, 7,129 GPL80 probe features, 47 ALL samples, and 25 AML samples.

### Preserve real probe IDs and use platform-matched annotation

- **Decision:** Keep original probe-set IDs in the expression matrix and use
  the annotation matching that array platform when resolving genes.
- **Why:** Generic names such as `GENE_1` cannot be reliably looked up, and
  probe IDs from different platforms are not interchangeable.
- **What helped:** Restoring IDs makes the pipeline reproducible and supports
  biologically meaningful NCBI/KEGG lookups. It improves traceability; it is
  not itself an accuracy improvement.
- **Status:** Implemented for the Golub Hu6800/GPL80 data. Its annotation is
  stored at `data/annotation/gpl80_probe_to_gene_symbol.tsv`. Colon `att_n`
  feature labels are source positions, not verified gene IDs.

### Use GSE42568 as the first full GPL570 validation dataset

- **Decision:** Convert GSE42568's GEO Series Matrix into the canonical
  sample-by-feature matrix and a separate sample-ID-joined label file. Keep
  the platform's probe IDs and use the full GPL570 annotation.
- **Why:** It adds a real, independent breast-tissue cohort while exercising
  the GPL570 registry on a second platform relative to the Golub GPL80 data.
- **Input evidence:** GEO provides 121 samples on GPL570: 104 breast cancer
  and 17 normal breast samples. The matrix declares GC-RMA processing. The
  converter verifies platform accession, aligns sample IDs, preserves 54,675
  probe IDs, and applies no additional expression transform.
- **Mapping evidence:** 45,118/54,675 probes mapped (82.5%), 9,557 were
  unmapped, and 2,214 had multiple gene-symbol candidates. KEGG incidence
  contained 373 pathways and 99,183 probe-pathway memberships.
- **Exploratory selector results:** With 5-fold outer CV repeated 3 times and
  2-fold inner CV, hypergraph centrality had accuracy 0.9671, balanced accuracy
  0.9118, macro-F1 0.9254, and Jaccard stability 0.6186. mRMR had 0.9699,
  0.9135, 0.9298, and 0.5530; LASSO had 0.9728, 0.9083, 0.9324, and 0.2753.
- **Limit:** The class ratio is 104:17 and these are one-cohort nested-CV
  estimates, not an external test cohort. Do not compare the accuracy directly
  with Golub's ALL-versus-AML scores or claim that one selector is superior
  from these small metric differences. No agent run was performed here.

## Prediction and evaluation

### Keep a simple gene-based model as the benchmark

- **Decision:** Compare pathway and hypergraph methods with a regularized
  logistic-regression baseline using statistically ranked genes.
- **Why:** A baseline shows whether added biological structure provides
  predictive value beyond a simpler model.
- **What helped:** The baseline gives a clear, reproducible comparison point.
  In the expanded classifier search, logistic regression was selected in each
  outer fold.
- **Accuracy outcome:** More complex approaches did not consistently beat this
  baseline in the recorded runs.

### Keep feature learning inside cross-validation folds

- **Decision:** Fit supervised gene scoring, feature selection, scaling,
  correlation estimates, and model tuning using training folds only.
- **Why:** Letting test-fold labels influence these steps can inflate the
  measured score, especially with thousands of features and few samples.
- **Status:** This is the required evaluation rule for the reusable experiment
  estimators and all future comparisons. Audit the Colab notebook to confirm
  every preprocessing and selection step follows it.

### Treat current scores as exploratory, not clinical evidence

- **Decision:** Do not claim the project is ready to diagnose patients based on
  cross-validation scores from this small dataset.
- **Why:** 72 samples provide limited evidence about generalization. An
  independent cohort and clinical validation would be required before any
  clinical use.
- **Evidence:** The earlier hybrid-vs-univariate comparison had the same
  repeated nested-CV scores (0.9483 accuracy and 0.9507 balanced accuracy for
  both). Newer activity, redundancy, and Laplacian experiments were reported
  on one five-fold outer partition and need repeated validation.

## Hypergraph design and experiments

### Represent pathways as hyperedges

- **Decision:** Treat each gene/probe as a node and each biological pathway as
  a hyperedge connecting all of its member genes.
- **Why:** A pathway can relate many genes together, while an ordinary edge
  represents a pair. The incidence matrix records membership: rows are
  features, columns are pathways, and a nonzero entry means membership.
- **Status:** Implemented in the Colab analysis and represented by the `H`
  pathway-incidence input used by `src/agentfs/hypergraph_experiments.py`.

### Combine statistical and pathway evidence

- **Decision tested:** Blend a gene-level statistical rank with a
  pathway-propagated rank, then select features.
- **Formula:** `score = alpha * gene_rank + (1 - alpha) * pathway_rank`.
- **Why:** Statistical evidence reflects separation of ALL/AML in training
  samples; pathway evidence favors genes connected to relevant pathway groups.
- **Outcome:** The tested blend did not improve accuracy over the matched
  univariate baseline. It remains useful as an interpretable experiment, not a
  demonstrated accuracy gain.

### Add a separate pathway-coverage-greedy selector

- **Decision:** Keep the existing complementary/redundancy selector as a
  baseline and add a separate coverage-greedy selector.
- **Formula:** For a selected set \(S\), use
  `F(S) = sum(relevance(g) for g in S) + lambda_c * sum(w_e for covered pathways e)`,
  where the default `sqrt` weighting uses `w_e = 1 / sqrt(|e|)`. The
  implementation also supports inverse (`1 / |e|`) and uniform (`1`) weights.
  The greedy marginal gain for adding gene `g` is
  `relevance(g) + lambda_c * sum(w_e for pathways newly covered by g)`.
- **Implementation:** `src/agentfs/coverage_greedy.py` provides a pure
  `coverage_greedy` function and a sklearn-compatible
  `CoverageGreedySelector`. The selector supports normalized F-score relevance
  and the existing hypergraph-propagated relevance as separate variants.
- **Nested-CV integration:** `examples/benchmark_feature_selectors.py` adds the
  propagated-relevance selector to the existing repeated nested-CV runner with
  the same outer splits, inner splits, imputation, scaling, classifier, and
  random state as the other selectors. The initial grid tunes
  `lambda_c` over `0.0`, `0.1`, and `0.5`, and separate fixed-coefficient
  runs report the accuracy/coverage trade-off.
- **Status:** Implemented as a separate experiment. It does not replace or
  modify `BioStatSoftRedundancySelector`; both selectors can be compared on the
  same nested-CV splits.

### Conduct the M1-M5 ablation study

- **Decision:** Compare fixed M1-M5 configurations on the same repeated
  nested-CV splits, then compare real, degree-preserving randomized, and
  absent hypergraphs for M5.
- **Methods:** M1 uses F-score top-k relevance; M2 uses the existing
  hypergraph-centrality selector; M3 uses the existing complementary
  redundancy-aware selector; M4 uses coverage greedy with normalized F-score
  relevance; M5 uses coverage greedy with hypergraph-propagated relevance.
- **Comparisons:** M1 vs M2 tests propagation; M1 vs M4 tests the coverage
  reward; M2 vs M5 tests coverage against the existing hypergraph selector;
  M3 vs M5 tests the new objective against the existing complementary
  approach; M4 vs M5 tests propagation; real vs randomized vs absent M5
  hypergraphs tests whether genuine pathway structure contributes.
- **Implementation:** `examples/ablation_feature_selectors.py` runs the
  experiment and prints paired balanced-accuracy and macro-F1 differences.
  The randomized hypergraph preserves gene membership counts and pathway
  sizes through degree-preserving edge swaps.
- **Observed Golub result:** The full 5-fold × 3-repeat run gave mean balanced
  accuracy of 0.9656 for M1, 0.9689 for M2, 0.9278 for M3, 0.9526 for M4,
  0.9444 for M5 real, 0.9474 for M5 randomized, and 0.9656 for M5 absent.
  Paired balanced-accuracy differences were M1-M2 +0.0033, M1-M4 -0.0130,
  M2-M5 -0.0244, M3-M5 +0.0167, M4-M5 -0.0081, real-random +0.0030, and
  real-no-hypergraph +0.0211. The differences were small relative to their
  fold-level variability; the run does not establish a predictive gain from
  coverage or genuine pathway structure.
- **Complete metric result:** The corrected full metric run reported
  Jaccard/Kuncheva/Nogueira
  stability of   0.5470/0.7029/0.7029 for M1, 0.6091/0.7533/0.7533 for M2,
  0.3292/0.4896/0.4896 for M3, 0.4155/0.5811/0.5811 for M4,
  0.6093/0.7529/0.7529 for M5 real, 0.6363/0.7740/0.7740 for M5 randomized,
  and 0.5470/0.7029/0.7029 for M5 absent.
  M4 had the lowest mean absolute selected-feature correlation (0.2668) and
  highest mean pathway coverage (0.9195), while M5 real had 0.2765 correlation
  and 0.7472 pathway coverage. M3 selected only unannotated genes in the
  reported fold aggregates, with an unannotated-gene proportion of 1.0000.
  M5 absent now uses the original KEGG matrix for coverage evaluation; its
  0.1947 unannotated-gene proportion matches M1 because the two methods
  selected identical feature sets in all 15 folds. Runtime was approximately
  0.13-0.15 seconds per outer fold in this local environment.
- **Nogueira correction:** The original implementation used population
  variance (`ddof=0`) and a Bernoulli denominator, producing approximately
  zero for every method. The reference formula uses sample variance
  (`ddof=1`) with `q = mean_k / n_features`. A full-Golub M1 diagnostic
  confirmed a `(15, 7129)` matrix, 50 ones in every row, valid original
  indices, and exact equality between Nogueira and mean pairwise Kuncheva:
  `0.7028684169811448`. The old zero-valued Nogueira results must not be used.

### Investigate M3 and no-hypergraph annotation results

- **M5 no-hypergraph:** The selector receives an empty incidence matrix, but
  coverage is evaluated with the original KEGG matrix. M1 and M5 no-hypergraph
  selected identical feature indices in all 15 outer folds. Their balanced
  accuracy, correlation, coverage, and unannotated-gene proportions therefore
  match.
- **M3:** The selector receives the original KEGG matrix and retains original
  feature indices. A full-Golub first-fold diagnostic showed that all 150
  candidate genes in M3's candidate pool were unannotated, and all 50 selected
  genes were unannotated. The result is therefore genuine selector behavior,
  not an evaluation-matrix bug.
- **Likely mechanism:** `_rank_scores` falls back to the original gene score
  for genes with no pathway membership. In M3's blended relevance, those
  unannotated genes can receive a higher score than annotated genes whose
  propagated pathway score is lower. The candidate pool is then entirely
  unannotated, and the redundancy penalty cannot recover annotated candidates.
- **Status:** M5 no-hypergraph evaluation is corrected. M3's unannotated
  selection is documented as a behavior requiring a future design decision;
  it should not be described as an annotation-evaluation bug.
- **Status:** Implemented and executed on the Golub benchmark. The result is
  exploratory and does not establish generalization or clinical validity.

### Evaluate selection quality with the complete metric set

- **Decision:** Report balanced accuracy, macro-F1, Jaccard stability,
  Kuncheva stability, Nogueira stability, mean absolute selected-feature
  correlation, unique pathway coverage, weighted pathway coverage,
  unannotated-gene proportion, and runtime.
- **Fold-local rule:** Correlations are calculated from the outer training
  fold after its fitted median imputer. Selected indices come from the
  fold-local selector. The KEGG incidence matrix is fixed external annotation
  and is reused across folds.
- **Coverage denominator:** Available pathways are non-empty pathways in the
  feature universe. Pathway coverage is the fraction of available pathways
  touched by the selected set. Weighted coverage normalizes the sum of
  selected pathway weights by the sum of all available pathway weights.
- **Stability:** Jaccard and Kuncheva remain available. Nogueira stability
  uses the selection-indicator matrix and the Bernoulli variance denominator,
  so it supports variable-size selected sets.
- **Implementation:** `src/agentfs/evaluation.py` computes per-fold metrics
  and aggregate means. `examples/ablation_feature_selectors.py` prints the
  complete ablation table.
- **Status:** Implemented. No Ollama or Llama setup is required because these
  metrics are deterministic NumPy/SciPy/sklearn calculations.

### Evaluate pathway-level stability

- **Decision:** Compute pathway-level Jaccard and chance-corrected Nogueira
  stability for `min_hits=1,2,3`, using the original KEGG matrix for every
  method, including randomized and no-hypergraph controls.
- **Baselines:** Compare each method with uniform random feature panels and
  annotation-degree-matched random panels of the same panel size. The degree
  matched baseline preserves each reference panel's annotation-degree
  distribution as closely as possible.
- **Interpretation:** Raw pathway Jaccard is not interpreted alone because
  broad pathway coverage can create naturally high overlap. Nogueira and
  random-panel baselines provide chance-corrected and null comparisons.
- **Implementation:** `src/agentfs/evaluation.py` builds a run-by-pathway
  selection matrix and computes one-, two-, and three-hit stability.
  `examples/ablation_feature_selectors.py` prints the actual method,
  uniform-random panel, and degree-matched panel results.
- **Observed Golub result:** M1 pathway Jaccard at `min_hits=1,2,3` was
  `0.7432/0.6079/0.5640`; M4 was `0.9445/0.7785/0.6206`; M5 real was
  `0.9730/0.9167/0.9299`. M3 was `nan` because all selected genes were
  unannotated. Uniform random-panel Jaccard was
  `0.3483/0.1921/0.1461`. These values show that broad pathway coverage can
  create high raw overlap and must be interpreted against the baselines.
- **Status:** Implemented and executed on the Golub benchmark. No Ollama or
  Llama setup is required.

### Diagnose annotation bias and multi-hit coverage

- **Decision:** Report annotation-degree diagnostics and multi-hit coverage
  without changing the coverage-greedy optimization objective.
- **Metrics:** Mean, maximum, and median pathways per selected gene; selected
  genes with at least two or three pathways; unique mapped genes; and
  single-, two-, and three-hit pathway coverage fractions `C1/C2/C3`.
- **Controls:** Random 50-feature panels and annotation-degree-matched panels
  use the same original KEGG matrix for coverage evaluation.
- **Observed Golub result:** M4 selected genes with mean annotation degree
  `15.1813`, maximum `121`, and median `8.2667`. It had `48.27` selected genes
  with at least two pathways and `45.60` with at least three. Its
  `C1/C2/C3` was `0.9195/0.5423/0.2776`. The degree-matched control had
  `C1/C2/C3` `0.7102/0.5155/0.3373`.
- **Interpretation:** M4's very high single-hit coverage is consistent with
  its explicit coverage objective and with selecting heavily annotated genes.
  However, its three-hit coverage is below the degree-matched control. This
  indicates that high single-hit coverage alone does not establish broad,
  deeply represented biological evidence. It may be spreading selections
  thinly across pathways rather than representing many pathways by multiple
  genes.
- **Status:** Implemented and executed. These metrics are diagnostic only;
  they do not change the selector objective.

### Complete P0 randomized-hypergraph and sensitivity checks

- **Decision:** Run M5 randomized across independent topology seeds and
  evaluate M4/M5 over the full lambda grid, while keeping the random topology
  fixed across all 15 folds within one seed.
- **Randomized-seed results:** Seed 42 had 15 unique feature panels, 1 unique
  pathway mask, 28 features in every panel, 203 pathways covered every fold,
  171 never covered, and mean/min/max pathway coverage of 0.5472. Seed 43 had
  15 panels, 6 masks, 27 common features, 216 always-covered pathways, and
  150 never-covered pathways. Seed 44 had 15 panels, 3 masks, 27 common
  features, 207 always-covered pathways, and 165 never-covered pathways.
- **Mechanism check:** Seed 42's feature panels differed, but every fold
  produced the same pathway mask. Its mean relevance was 0.8430 and mean
  coverage reward was 0.4776; relevance dominated 554 of 750 greedy steps,
  while coverage dominated 196. The top annotated selected feature contributed
  59.61% of covered pathways on average and the top five contributed 86.70%.
- **Randomization check:** Each seed preserved gene and pathway degrees,
  reused one topology across all folds, and changed 54,272-54,532
  memberships (about 1.72 times the original nonzero count).
- **Lambda sensitivity:** M4's C1 coverage rose from 0.4352 at lambda 0 to
  0.9457 at lambda 1; M5's C1 rose from 0.0000 at lambda 0/0.01 to 0.9008 at
  lambda 1. M5's 0.05/0.10 settings selected only unannotated features in the
  reported fold aggregates.
- **Status:** Implemented and executed. The P0 table is printed by
  `examples/ablation_feature_selectors.py` and includes the consolidated,
  lambda-sensitivity, and randomization-seed outputs.

### Resolve lambda-zero equivalence

- **Finding:** M4 at `lambda_c=0` was identical to M1 in every one of the 15
  outer folds. M5 at `lambda_c=0` was identical to the matched propagated
  top-k baseline in every fold, but was not identical to M2.
- **Why:** M2 uses spectral hypergraph centrality, whereas M5's
  `lambda_c=0` form ranks propagated relevance and selects the top k. M2 and
  M5 are therefore intentionally different configurations.
- **Coverage:** M5 at `lambda_c=0` reported zero pathway coverage in every
  fold because its propagated relevance selected only unannotated genes.
  M2 retained non-empty pathway representation.
- **Status:** Implemented a `PropagatedTopKSelector` matched baseline and
  fold-level lambda-zero diagnostics. Regression tests verify M1/M4 equality
  and M5/matched propagated top-k equality.

### Run reduced P1 feature-budget and weighting experiments

- **Feature budgets:** M4/M5 were evaluated at k=20, 50, and 100 with
  `lambda_c=0.5` and sqrt weighting.
- **Observed k=50:** M4 balanced accuracy was 0.9526 and M5 was 0.9444.
  M4 C1/C2/C3 was 0.9195/0.5423/0.2776; M5 was 0.7472/0.3278/0.1112.
- **Weighting:** At k=50 and lambda=0.5, uniform weighting gave M4 C1 0.9540
  and M5 C1 0.9641. Sqrt gave M4 0.9195 and M5 0.7472. Inverse gave M4
  0.8284 and M5 0.3127. These results show that weighting changes both
  coverage and predictive metrics; no weighting scheme establishes a general
  predictive gain.
- **Complete report:** The P1 table includes balanced accuracy, macro-F1,
  feature and pathway stability, C1/C2/C3, correlation, concentration,
  unique mapped genes, unannotated proportion, runtime, and random controls.

### Implement M6 diminishing-return coverage

- **M6a:** Logarithmic coverage without degree correction.
- **M6b:** Degree-corrected capped-linear coverage.
- **M6c:** Degree-corrected logarithmic coverage:
  `F(S) = sum relevance(g) + lambda_c * sum w_e * log(1 + sum a_g)`
  with `a_g = 1/sqrt(max(1,d_g))`.
- **Implementation:** `src/agentfs/diminishing_coverage.py` provides a
  sparse sklearn-compatible selector, incremental marginal gains, raw-score
  output, and `coverage_normalization="max_initial"`.
- **Status:** Implemented separately from M4 and existing selectors.

### Evaluate M4/M6 fixed and inner-CV-tuned coefficients

- **Fixed lambda=0.5:** M4 balanced accuracy was 0.9526; M6a 0.9489; M6b
  0.9726; M6c 0.9726. M6b/M6c had the highest fixed-lambda balanced accuracy
  in this run, but this is one small Golub experiment and does not establish
  generalization.
- **Fixed C1/C2/C3:** M4 0.9195/0.5423/0.2776; M6a
  0.7563/0.5863/0.4566; M6b 0.8036/0.6616/0.5288; M6c
  0.7968/0.6379/0.5119.
- **Inner-CV tuned:** M4 selected mean lambda 0.1733; M6a 0.4133; M6b
  0.1140; M6c 0.3500. M6a/M6b/M6c tuned balanced accuracies were
  0.9689/0.9622/0.9656.
- **Stability:** M6 fixed variants had higher feature Jaccard/Kuncheva/Nogueira
  than M4 in this run. M6c fixed feature stability was
  0.6275/0.7677/0.7677.
- **Limitations:** These results are exploratory, use one dataset and one
  validation setup, and do not demonstrate predictive improvement or clinical
  validity.

### Reduce redundant selected genes

- **Decision tested:** Add hard correlation pruning or a soft redundancy
  penalty so the selected set contains less repetitive expression patterns.
- **Why:** Several highly correlated genes may carry overlapping information.
- **Outcome:** Both variants reduced average pairwise correlation, but scored
  lower than the matched baseline in the reported partition. This helped
  diversify the selected set, not prediction accuracy in that run.

### Add pathway activity and hypergraph smoothness

- **Decision tested:** Summarize pathway expression as mean standardized
  expression, and add a hypergraph-Laplacian penalty to logistic regression.
- **Why:** These methods ask whether group-level pathway signals or pathway
  membership smoothness help prediction.
- **Outcome:** Pathway activity was lower than the gene-only baseline in the
  reported split. Laplacian tuning selected `lambda_h = 0` in all five folds,
  effectively ignoring the graph penalty. Neither showed an accuracy gain.

### Choose the hypergraph penalty from training folds

- **Decision:** Tune `lambda_h` among candidate values with inner
  `GridSearchCV`, scored by balanced accuracy, rather than selecting one value
  before evaluation.
- **Why:** The amount of pathway smoothing should be selected using training
  data only. Including zero lets the model fall back to the gene-only form if
  pathway smoothing does not help.
- **Implementation:** This is already in the Colab hypergraph-Laplacian
  experiment (Approach 3, Cell 24). It searches candidate graph strengths
  inside each outer training fold, then evaluates the refitted choice on the
  held-out outer fold.
- **Outcome:** In the initial five-fold run, `lambda_h = 0` was selected in all
  five folds. The repeated nested-CV comparison (3 repeats × 5 outer folds)
  also selected `lambda_h = 0` in all 15 folds. Mean balanced accuracy was
  0.9522 for the adaptive estimator and 0.9507 for the matched gene-only
  baseline; paired mean differences by repeat were +0.0111, -0.0089, and
  +0.0022. Since the graph penalty was zero in every fold, these small score
  differences do not show a benefit from pathway regularization. They may
  reflect implementation or optimizer differences and should not be claimed
  as a hypergraph gain.
- **Runtime fix:** Colab raised `BrokenProcessPool` because process workers
  could not deserialize the notebook-defined `expit` reference when the
  Laplacian `GridSearchCV` used `n_jobs=-1`. Both searches in the repeated
  comparison now use `n_jobs=1`, which avoids that serialization path. A prior
  `NameError: X is not defined` was due to a restarted Colab runtime; rerunning
  prerequisite cells restored the variables.
- **Status:** Implemented and evaluated in Colab Approach 3, Cell 24 and
  Approach 4, Cell 25. A readable output summary was added in Cell 26. The
  notebook edits are saved; no repository estimator or source code was
  changed.

### Score genes and pathways for the ALL-versus-AML distinction

- **Decision:** Add a binary class-aware selector that ranks probes by the
  absolute ALL-versus-AML effect size, then blends that rank with a pathway
  score derived from member-gene effects.
- **Formula:** Per probe, signed Cohen's `d` is
  `(mean_AML - mean_ALL) / pooled_standard_deviation`. The signed value shows
  which class has higher expression; its absolute value ranks separation. A
  pathway score is the mean of the strongest 25% absolute member-gene effects.
  The selector blends normalized gene and pathway ranks as
  `alpha * gene_rank + (1 - alpha) * propagated_pathway_rank`.
- **Why:** This makes the selection target explicit: genes and pathways should
  help distinguish ALL from AML. If further cancer classes are added later,
  the scoring rule will need a multi-class extension.
- **Validation:** The scores are calculated inside each model's training fold.
  `alpha`, selected feature count, and logistic-regression `C` are tuned by
  inner CV. The matched F-score/logistic baseline uses identical repeated
  outer folds (3 repeats × 5 folds).
- **Outcome:** Mean balanced accuracy was 0.9552 for class-aware gene plus
  pathway selection and 0.9544 for the baseline. Paired mean differences by
  repeat were +0.0111, 0.0000, and -0.0089. This small, inconsistent change
  does not establish an accuracy improvement. The 20 most frequently selected
  probes appeared in all 15 outer folds in this run; selection consistency
  alone does not establish biological or clinical validity.
- **Status:** Implemented and evaluated in Colab Approach 5, Cell 27. The
  notebook changes are saved; no repository estimator or source code was
  changed.

### Reward complementary genes and discount repeated expression signals

- **Decision:** Add a greedy selector that starts from fold-local ALL/AML gene
  and pathway relevance, then reduces a candidate's score when it correlates
  strongly with a gene already selected.
- **Formula:** `score(g | S) = relevance(g) * (1 - gamma *
  max_{s in S} |corr(g,s)|)`. Here `relevance` blends normalized absolute
  Cohen's-d gene ranks and pathway-propagated ranks; `gamma` controls the
  redundancy penalty and is selected in inner CV. The first gene is selected
  by relevance alone. This pairwise-correlation proxy is an mRMR-style
  approximation; it does not model all higher-order interactions.
- **Why:** A large differential signal is useful, but a gene that repeats the
  expression pattern of an already selected gene may add little information.
  Greedy selection favors relevant genes that contribute a less redundant
  signal.
- **Validation:** Compared with a matched F-score/logistic baseline on the same
  3-repeat × 5-fold outer splits. Feature count, pathway blend, redundancy
  penalty, and classifier strength were tuned within inner CV. Redundancy was
  summarized as mean absolute pairwise correlation among selected probes,
  calculated on outer training folds only.
- **Outcome:** Mean balanced accuracy was 0.9589 for complementary gene plus
  pathway selection versus 0.9507 for the baseline; paired differences by
  repeat were +0.0111, +0.0111, and +0.0022. Mean selected-set correlation was
  0.3395 versus 0.4701 for the top-k F-score genes at matched feature count
  (about 27.8% lower). The inner search selected a nonzero `gamma` in 8 of 15
  folds. This is a promising result on one small dataset, not independent or
  clinical validation and not proof of a general accuracy gain.
- **Status:** Implemented and evaluated in Colab Approach 6, Cell 28. The
  notebook changes are saved; no repository estimator or source code was
  changed.

### Test for nonlinear gene-combination patterns

- **Decision:** Compare regularized logistic regression with an RBF-kernel
  support-vector machine (SVM) on the same Golub data and repeated outer
  folds. Both models use the same fold-local F-score gene selector,
  imputation, scaling, and nested tuning. The SVM's `C` and `gamma` are chosen
  using inner CV only.
- **Why:** Logistic regression learns a linear boundary. An RBF SVM can learn
  curved boundaries and interactions among the selected genes, so this is a
  first check for patterns the linear model may miss.
- **Validation:** Colab Approach 7, Cell 29; Golub ALL/AML (72 samples,
  7,129 probes), 3 repeats × 5 stratified outer folds, with 3-fold inner CV
  for tuning. On each outer training fold, both models tune the selected gene
  count from `[50, 100, 200, 500]` and `C` from `[0.01, 0.1, 1, 10]`; the RBF
  model also tunes `gamma` from `['scale', 0.001, 0.01, 0.1]`. The outer test
  fold is held out for scoring.
- **Outcome:** Mean accuracy was 0.9533 for both models. Mean balanced
  accuracy was 0.9552 for logistic regression and 0.9522 for RBF SVM; mean
  macro F1 was 0.9494 and 0.9488, respectively. Repeat-wise paired balanced-
  accuracy differences (RBF minus linear) were 0.0000, -0.0100, and +0.0011.
  This experiment did not show a predictive gain from using the nonlinear
  classifier on the selected genes.
- **Limitation:** The F-score preselection favors genes with individual
  class-separation signals. It can discard genes that are useful only through
  interactions. Therefore this result does not rule out nonlinear patterns
  among genes outside that candidate set, or nonlinear effects within a
  pathway-aware selected set. The next useful comparison is to apply the RBF
  model to the fold-local class-aware/complementary hypergraph-selected genes
  and compare against logistic regression using the same selected features and
  outer folds.
- **Status:** Implemented and evaluated in Colab Approach 7, Cell 29. This is
  a notebook experiment; no repository source code was changed.

### Direct non-linear comparison with complementary hypergraph selection

- **Decision:** Test whether an RBF SVM helps when both nonlinear and linear
  classifiers receive features from the same fold-local complementary
  hypergraph selector.
- **Why:** The earlier nonlinear screen used only univariate F-score selection
  and could have excluded genes useful through interactions. This direct test
  checks the classifier on genes selected with the pathway-aware,
  class-aware, redundancy-reducing method already evaluated in Approach 6.
- **Validation:** Colab Approach 8, Cell 30; Golub ALL/AML (72 samples,
  7,129 probes), 3 repeats × 5 stratified outer folds, with 2-fold inner CV.
  Both pipelines used fold-local median imputation, the same
  `ComplementaryGeneSelector(H=H)`, and standard scaling. The displayed output
  reports tuning feature count, pathway blend, redundancy weight, and
  classifier settings with balanced accuracy as the inner-CV metric; outer
  folds were used for final scoring. The exact feature-count grid needs
  reconciliation with the current cell source before the run is reproducible.
- **Outcome:** Linear logistic regression averaged 0.9584 accuracy (SD
  0.0510), 0.9589 balanced accuracy (SD 0.0482), and 0.9550 macro F1 (SD
  0.0539). RBF SVM averaged 0.9540 accuracy (SD 0.0552), 0.9459 balanced
  accuracy (SD 0.0693), and 0.9477 macro F1 (SD 0.0646). Paired outer-fold
  balanced-accuracy differences (RBF minus logistic), averaged within each
  repeat, were +0.0211, -0.0300, and -0.0300. The nonlinear model did not
  improve the overall average; logistic regression was higher on all three
  aggregate metrics.
- **Limitation:** This is an exploratory repeated-CV estimate on one small
  dataset, not independent or clinical validation. Repeated folds overlap in
  their training samples, so they are not 15 independent experiments. The
  result does not show that all nonlinear gene interactions are absent.
- **Reproducibility check:** The completed Cell 30 output reports inner-CV
  selections with `selector__top_k=200`, but the currently visible cell source
  searches only `[50, 100]`. The displayed output therefore does not match the
  current source. The scores below are provisional until Cell 30 is rerun with
  the source and output aligned; confirm the selected feature-count grid in
  that run before treating these metrics as reproducible.
- **Status:** A run completed in Colab Approach 8, Cell 30, but source/output
  reconciliation and a matching rerun are pending. No repository source code
  was changed.

## Month 2 selectors and benchmark implementation (2026-11-16)

### Add mRMR and explicit L1 selectors

- **Decision:** Compare F-score selection with mRMR and L1-regularized logistic
  feature ranking.
- **Why:** mRMR trades off ALL/AML relevance against correlated duplicate
  signals. L1 logistic regression provides a sparse-model-based ranking.
- **Implementation:** `MRMRSelector` learns ANOVA relevance and feature
  correlations in `fit`; `LassoSelector` standardizes training features and
  explicitly sets `penalty="l1"` with the `liblinear` solver. Both expose
  sklearn-compatible `transform` and `get_support` methods.
- **Status:** Implemented in `src/agentfs/baseline_selectors.py`. This change
  does not claim either selector improves accuracy; results must come from the
  repeated nested-CV benchmark.

### Evaluate selectors using repeated nested cross-validation

- **Decision:** Keep imputation, selection, scaling, model tuning, and
  classifier fitting inside nested CV. Report accuracy, balanced accuracy,
  macro F1, and feature stability across repeated outer folds.
- **Why:** With 7,129 probes and only 72 samples, fitting selection on all
  samples before splitting would leak label information into evaluation.
- **Implementation:** `run_repeated_nested_cv` uses 3 inner folds and repeated
  stratified outer folds by default. It records selected indices, Jaccard
  stability, and the best settings per fold. The benchmark separately
  calculates Kuncheva stability for fixed-size selections.
- **Status:** Implemented in `src/agentfs/evaluation.py` and
  `examples/benchmark_feature_selectors.py`. No benchmark run is recorded by this code
  change.

### Treat screened knockoffs as exploratory

- **Decision:** Do not report formal FDR control for a workflow that first
  selects candidates using ANOVA or mutual information computed with class
  labels.
- **Why:** The label-informed screen and unverified Gaussian Model-X
  assumptions do not establish a formal FDR guarantee. Forcing a minimum
  number of selected probes would also break fidelity to knockoff rejections.
- **Implementation:** `TwoStageKnockoffFilter` reports the threshold as a
  requested value, sets `formal_fdr_control_` to false, and returns exactly the
  knockoff rejections without a minimum-feature fallback. `knockpy` is an
  optional analysis dependency.
- **Status:** Implemented in `src/agentfs/knockoff_selector.py` and
  `pyproject.toml`. It is an exploratory selector, not a validated biomarker
  or diagnostic method.

### Preserve KEGG inputs and make the joint report explicitly exploratory

- **Decision:** Cache the KEGG API responses used to make pathway memberships,
  and label the full-data probe report as exploratory.
- **Why:** Live pathway data can change between runs, and the joint report uses
  the full Golub labels to choose probes; it is not a held-out performance
  estimate. It must not be described as clinical evidence.
- **Implementation:** `benchmark_feature_selectors.py` saves the KEGG responses and
  prints their SHA-256 hashes. `generate_gene_pathway_report.py` records its full-data
  selection status, requested knockoff threshold, and absence of formal FDR
  control in the JSON report. Live NCBI lookup requires `NCBI_EMAIL` from the
  environment.
- **Dependency boundary:** The joint example currently uses the existing
  `BioStatSoftRedundancySelector` from `main`. It does not depend on or change
  the centrality selector being brought in separately by `e35d11d`; it can be
  switched to that selector after the planned merge.
- **Status:** Implemented in the two Month 2 examples. No live API request or
  output report was generated during implementation.

## Four-agent orchestration (2026-11-17)

### Build a validated Planner, Bio-Refiner, Challenger, and Judge graph

- **Decision:** Use LangGraph to coordinate four roles around local selector
  tools: Planner proposes selector configurations, Bio-Refiner reviews the
  executed feature candidates with supplied gene/pathway context, Challenger
  examines measured validation and stability evidence, and Judge chooses among
  executed candidates or requests revision.
- **Why:** Role separation makes proposals, biological review, criticism, and
  final selection traceable. Pydantic V2 output models prevent malformed
  configurations from silently entering the handoff.
- **Fallback policy:** Retry invalid agent outputs up to the input's
  `max_agent_retries`. Judge revision requests loop through the graph up to
  `max_revision_rounds`; after that, select the best executed candidate by
  nested-CV balanced accuracy, macro-F1, stability, and pathway coverage, and
  mark the result as a fallback.
- **Data boundary:** Agent state and runner context carry dataset metadata,
  candidate feature IDs, measured summaries, and supplied Bio-RAG records.
  Expression values and sample-level labels stay in the local selector
  executor closure and never enter model context.
- **Status:** Implemented across `agent_graph.py`, `agent_state.py`,
  `schemas.py`, `ollama_runners.py`, and `selection_pipeline.py`. The demo now
  executes candidate selectors inside nested CV, fits final exploratory
  feature lists locally, resolves a bounded set of selected IDs through
  optional Bio-RAG, and prints all agent/tool outputs. This integrated path has
  not yet been run end-to-end after the change.
- **Ollama setup:** Ollama was installed with Homebrew and its `llama3.2` model
  was pulled successfully. The runner uses Ollama's local chat endpoint with
  each role's Pydantic JSON schema and validates responses again in the graph.
  Live Bio-RAG requires a platform annotation and `NCBI_EMAIL`.
- **Demo visibility:** Print each validated role output in the example so the
  audience can inspect each handoff, rather than only seeing the Judge's final
  decision. This makes the agent workflow auditable and helps distinguish
  measured feature selection from a medical diagnosis.
- **Execution failure behavior:** If a local executor was configured but no
  candidate completed, return a zero-confidence fallback with no selected IDs
  or CV metrics. Do not label a configuration-only recommendation as completed
  feature selection.

### Generalize the project around supervised numeric feature selection

- **Decision:** Accept labeled numeric tabular CSV inputs with any number of
  classes. Keep microarray platform annotations optional; enable KEGG
  hypergraph selection only when the user supplies a matching annotation.
- **Why:** This makes the selector workflow reusable beyond one cancer dataset
  without claiming that the current code supports every medical modality.
- **Data flow:** The local Python executor owns the feature matrix and target.
  LLM agents receive feature identifiers, compact nested-CV results, and
  bounded biological contexts only.
- **Evaluation boundary:** The Judge uses candidate CV summaries to select a
  method, so the winning candidate score is for agent review and is not a
  separate unbiased estimate. A separate outer evaluation is required for
  final performance claims.
- **Status:** Generic numeric CSV arguments and optional annotation support
  are implemented in the demo. Categorical encoders, images, clinical text,
  unsupervised selection, and external-cohort evaluation remain future work.

## Decided but not implemented

The following are accepted as **future experiments to investigate**, based on
the professor's suggestions. Recording an idea here does not mean it has been
coded, evaluated, or shown to improve accuracy.

| Decision | Why we want to investigate it | Implementation/evaluation still needed | Status |
| --- | --- | --- | --- |
| A different adaptive penalty rule beyond the existing CV grid | The current CV grid chose zero in each fold; a richer rule may be worth exploring only if it has a clear rationale. | Specify a distinct formula first, then compare it with the current inner-CV-tuned method and zero-penalty baseline using repeated nested CV. | Deferred; no distinct method implemented |
| Non-linear model on hypergraph-selected features | The first RBF-SVM screen on F-score-selected genes did not outperform logistic regression, but F-score preselection can miss interaction-only genes. | Align Cell 30 source and output, rerun the direct comparison, then use the matching result as exploratory evidence and seek external validation. | Run completed; reproducibility check and source-aligned rerun pending |
| Gene-selection stability | Genes repeatedly selected across resamples may be more reliable than genes selected in only one split. | Track selection frequency across repeated nested CV and, if available, a separate cohort. | Decided; not implemented |
| Classifier-aware selection | A gene set useful to one classifier may not be useful to another. | Consider joint selector/classifier tuning after the preceding experiments; guard against an overly large search. | Deferred; not implemented |

### Order for future work

1. Audit the notebook to confirm preprocessing and feature selection are
   training-fold-only, then freeze the baseline and evaluation splits.
2. Review why the inner search selects zero in every fold; inspect the
   objective, penalty scale, and candidate grid before claiming pathway
   regularization is contributing.
3. Only if justified, define a distinct adaptive-penalty rule and compare it
   with the existing inner-CV grid on the same repeated outer splits.
4. Measure selection stability across repeats and independent data when
   available.
5. Revisit classifier-aware selection after these results are understood.

Do not describe any item above as an accuracy improvement until repeated
nested evaluation supports that conclusion.

## Presentation delivery

### Use a visual animation film for the project demonstration

- **Decision:** Lead with a short, locally hosted animated film, then keep the
  detailed walkthrough available for presenters. The film animates the sample
  matrix, pathway hyperedges, feature ranking, and a hand-off among four
  illustrated human-like agents.
- **Why:** The project should be understood through visible movement and
  relationships, not a sequence of text-heavy panels. The animated hypergraph
  shows shared probe membership, while the agent scene makes each role's work
  and hand-offs visible.
- **Motion refinement:** Remove looping movement from agent illustrations,
  arrows, nodes, and pathway outlines after review found them flickery. Keep
  only one-time scene, data, bar, and shortlist entrances that explain the
  workflow. Remove presenter names and talk timings from the website.
- **Evidence shown:** The page uses the verified GPL80/KEGG incidence counts,
  the selector formula from `HypergraphCentralitySelector`, and the recorded
  3-repeat × 5-fold Colab result for the class-aware complementary selector.
  It labels that Colab method separately from the repository's current
  `hypergraph_centrality` tool.
- **Scope boundary:** The film is an explanatory animation, not a recording or
  live execution of feature selection, Ollama, or Bio-RAG. Illustrative rank
  bars are identified as illustrative. The live agent demo remains
  `python examples/run_local_agent_graph.py`.
- **Status:** Implemented in `demo/index.html` with play, pause, replay, and
  scene seeking; local launch instructions are in `README.md`.

## Decision log maintenance

When adding a decision, record its date, status (`decided; not implemented`,
`implemented`, `deferred`, or `rejected`), rationale, and evidence. Link to the
code/notebook and state the validation setup for any reported score. Keep
exploratory and external-test results distinct.

### Define a versioned input contract before generalizing the pipeline

- **Decision:** Generalize first across labeled, tabular microarray expression
  datasets with preserved sample IDs and feature IDs, explicit data/platform
  metadata, and platform-matched annotations for biological context.
- **Why:** Preprocessing and identifier meaning vary by platform and modality.
  A clearly bounded contract prevents accidental use of a Golub-specific
  assumption on another dataset and avoids claiming support for all medical
  data.
- **Implementation plan:** Validate shape, orientation, ID uniqueness, numeric
  values, missing/non-finite data, label alignment/class counts, and whether
  the requested stratified CV folds are feasible. Preserve feature IDs, report
  annotation coverage, and disable pathway/Bio-RAG features when a verified
  matching annotation is unavailable. Fit learned preprocessing within each
  training fold.
- **Baseline before this work:** The agent demo accepted a numeric CSV with
  samples as rows and an embedded target column. The default Golub path has
  GPL80 annotation and KEGG context. The new loader extends this input path,
  but does not yet validate other platforms end to end.
- **Implementation:** `src/agentfs/dataset_input.py` loads CSV/TSV inputs,
  aligns separate labels by sample ID, reports aggregate validation metadata,
  and checks class counts against the requested nested-CV folds. The CLI accepts
  `--labels-file`, `--sample-id-column`, `--labels-id-column`, declared scale,
  and preprocessing history. The old Golub file uses a warned row-order mode
  because it has no sample-ID field.
- **Status:** Input validation and the initial tabular loader are implemented;
  platform adapters, fold-local preprocessing, independent-platform
  validation, and machine-readable annotation coverage remain open. The CLI
  reports annotation coverage as text and trusts the supplied platform ID.

### Parse current KEGG gene-list records by their names field

- **Decision:** When a KEGG `list/{organism}` row has four tab-separated
  fields, parse the gene symbols from the fourth (names) field; retain the
  two-column fallback for older or alternate cached responses.
- **Why:** Treating the second field as the description read the gene type or
  genomic position as a symbol and severely undercounted probe-to-pathway
  memberships.
- **Evidence:** The recorded Golub mapping changed from 473 to 4,555 covered
  probes when rebuilt from the November 2026 KEGG snapshot. This supports the
  parser correction; it does not imply improved predictive accuracy.
- **Status:** Implemented in `src/agentfs/kegg.py`. The large KEGG snapshots
  and generated benchmark/report artifacts from the source commit are kept
  local and excluded from the new implementation commit.

### Show a recorded agent run with explicit Bio-RAG limitations

- **Decision:** Include a slide with outputs copied from the saved local run transcript, and label the run as a historical snapshot.
- **Why:** A presentation should show what each agent actually emitted, while keeping an empty Bio-Refiner pathway result visible instead of implying Bio-RAG resolved biology in that run.
- **Evidence:** The saved `demo-output.txt` reports Planner proposals, an empty `pathway_supported_feature_ids` list, no Challenger objections or revision request, and a Judge selection with `fallback_used: false`. The run predates the KEGG parser correction, so its Bio-RAG outcome is not evidence of the corrected live lookup.
- **Status:** Implemented as the final slide of the Spaces implementation deck. Metrics are labeled as this recorded CV run, not external validation.

### Present actual agent outputs as visual transcript excerpts

- **Decision:** Add visual console-style excerpts for Planner, Bio-Refiner, Challenger, and Judge, with each excerpt labeled as coming from the saved run transcript.
- **Why:** The audience should be able to see the concrete agent return values at presentation size, not only read a summary of them.
- **Evidence:** The excerpts reproduce the run's proposals, empty `pathway_supported_feature_ids`, Challenger review flags, Judge selection, metrics, and example IDs from `demo-output.txt`. They are styled transcript excerpts rather than direct terminal screenshots because the available source is the saved text transcript.
- **Status:** Excerpt artwork is prepared in `demo/output-snapshots/`. The Canva presentation has a new blank output slide; image upload is pending the Chrome extension's local-file access setting.

### Connect degree-aware selection to configured datasets

- Reuse platform-specific annotation manifests and retain exact probe order when building incidence matrices. Record unmapped and ambiguous IDs separately without dropping expression columns.
- Compare M6b and M6c with the existing selectors on the same explicit outer splits. Fit imputation, selection, scaling and tuning within training folds.
- Report pathway-based methods as skipped when the compatible incidence matrix is empty. Current pathway support is limited to registered human platforms.

### Complete the four-cohort configured benchmark

- **Decision:** Compare F-score, hypergraph centrality, mRMR, LASSO, M6b and M6c using the same five outer folds repeated three times per cohort and two inner folds for tuning.
- **Evidence:** Results and split records are in `data/results/configured_benchmark/`. M6c had the highest mean balanced accuracy on GSE2034 and GSE2603, M6b on GSE42568, and F-score on GSE37250. Corrected paired comparisons against F-score did not establish a significant gain after Holm adjustment.
- **Limits:** Coverage counts probe memberships, so several probes may represent one gene. The runs estimate within-cohort performance. The small positive class in GSE2603 and overlapping folds limit precision.
- **Next:** Assess distinct-gene pathway coverage and investigate external transfer using compatible cohorts. Preserve the fixed splits and record the mapping policy.

### Audit distinct genes and external transfer

- Count each mapped gene once per pathway in saved outer-fold panels. The primary audit excludes ambiguous probes. A sensitivity report includes all candidate symbols. Both M6 variants exceeded F-score on distinct-gene C3 in all four cohorts.
- Evaluate GSE2034 and GSE2603 in both directions using exact GPL96 probe alignment and training-only tuning. M6b balanced accuracy was 0.4265 forward and 0.5324 reverse. M6c was 0.4506 and 0.5483.
- The related endpoints may differ in follow-up. Distinct GEO IDs do not establish patient independence. The results do not establish reliable external transfer.

### Fixed M6 replication on five priority datasets

- Ran F-score, M6b and M6c on Golub, GSE42568, GSE37250, GSE2034 and GSE2603 with k=50, lambda=0.5, square-root pathway weights and max-initial coverage normalization.
- Used the same 5-fold, 3-repeat outer splits for each selector and 3-fold inner classifier tuning. Golub uses the reference row order because its table has no sample IDs.
- M6b/M6c exceeded F-score balanced accuracy on Golub, GSE42568, GSE2034 and GSE2603. Both scored lower on GSE37250. Probe coverage can count multiple probes for one gene. These are exploratory within-cohort results.
- Results are in data/results/fixed_m6/. The Alon benchmark remains deferred because its source-position identifiers lack verified pathway mappings.

### Step 5 research experiments

- Compared M4, M6a, M6b and M6c with fixed k=50 and lambda=0.5, matched 5×3 outer splits and 3 inner folds for classifier tuning. Compared F-score, mRMR, LASSO and hypergraph propagation on the same splits.
- Used exact probe-degree-matched random panels and degree-preserving edge swaps as separate controls. Reported both probe and unambiguous distinct-gene coverage, feature stability and training-fold redundancy.
- Evaluated GSE2034 and GSE2603 in both transfer directions with training-only tuning. Related event labels and different follow-up protocols limit interpretation.
- Results and corrected paired comparisons are in data/results/step5_summary and reports/Step5_Research_Experiments.docx. These exploratory experiments do not establish a universal accuracy gain.
