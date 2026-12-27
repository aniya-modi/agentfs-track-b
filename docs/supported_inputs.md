# Supported Input Contract

This document defines the target input contract for generalizing AgentFS across
microarray datasets. It distinguishes the intended contract from support that
is already implemented. A dataset must not be described as fully supported
until it passes validation, annotation, selection, and evaluation checks.

## Initial scope

Version 1 targets **labeled, tabular microarray expression data**. It does not
claim support for every medical dataset or data modality. RNA-seq counts,
images, clinical text, and other inputs require separate modality-specific
preprocessing and validation before they can be added.

The expression matrix and sample labels remain in local Python. Biological
annotation services receive only mapped feature identifiers needed for
lookups, never expression values or sample-level labels.

## Required inputs

| Input | Contract |
| --- | --- |
| Expression matrix | CSV or TSV table; one sample per row and one measured feature per column. Values must be numeric. |
| Sample identity | A stable, unique sample ID is preferred and is required when labels are in a separate file. If labels are embedded in the same file and IDs are absent, the current loader can explicitly fall back to row order and reports this limitation. |
| Labels | One non-empty categorical label per sample. Separate label files are joined by sample ID, never by row position. The initial evaluation target is supervised classification; at least two classes are required. |
| Feature identity | Every feature column must have a non-empty, unique, source-provided feature ID. Generated placeholders are not valid biological identifiers. |
| Dataset configuration | Dataset name, organism, platform accession when known, expression scale/type, orientation, and any preprocessing already applied. |
| Platform annotation | Required for gene resolution, Bio-RAG, and pathway hypergraph selection. It must identify its source, version/date, platform, feature-ID column, and gene-symbol column. |

For validation and evaluation, the number of samples in each class must be
sufficient for the requested stratified outer and inner folds. The workflow
must reject a split configuration that cannot be formed rather than silently
changing it.

## Expression values and preprocessing

The input must declare whether values are raw intensities, log-transformed,
normalized, or otherwise processed. The workflow must not infer a transform
from the file name or apply a universal `log2(x + 1)` operation to every array.
Raw scanner files such as CEL are outside the initial tabular-input contract;
they need a platform-specific preprocessing step that produces a documented
expression matrix.

The current loader accepts `.csv`, `.tsv`, `.csv.gz`, and `.tsv.gz` tables.
It rejects non-numeric values, infinities, and missing expression values with
a clear error. If missing-value handling is
added, its imputation parameters must be learned on each training fold only.
Scaling, variance filtering, feature selection, and any other learned
preprocessing must also stay inside the training fold during cross-validation.

## Annotation and mapping behavior

- Preserve the original feature IDs throughout loading, selection, and output.
- Require an exact platform match before using a platform-specific annotation.
- Report matched, unmatched, and ambiguous feature mappings, including the
  mapping coverage denominator.
- Do not guess gene symbols from opaque probe IDs or source-position labels.
- Allow non-biological local selectors to run without an annotation when the
  input is otherwise valid. Disable pathway hypergraph selection and Bio-RAG
  in that case and explain why.
- Build pathway memberships only from a recorded organism- and
  platform-compatible annotation source. Record its source/version and cache
  provenance.

## Compatibility status in the current repository

| Dataset/input | Current status | Biological context status |
| --- | --- | --- |
| Golub Hu6800, 72 samples, 7,129 features, GPL80 | Implemented reference/demo input; compressed CSV with target column; legacy row-order sample alignment is reported | GPL80 probe-to-symbol annotation and KEGG pathway snapshot are present |
| GSE42568 breast cancer vs normal, GPL570, 121 samples × 54,675 probes | Converted from the GEO Series Matrix to sample-by-feature TSV plus ID-joined labels; input validation and 3 × 5 nested-CV selector run completed | Full GPL570 annotation loaded; 45,118 probes mapped, 9,557 unmapped, 2,214 ambiguous; KEGG incidence has 373 pathways and 99,183 memberships |
| GSE37250 active TB vs latent TB, GPL10558, 362 samples × 47,323 probes | Converted from GEO with ID-joined labels; 175 other-disease samples explicitly excluded; HIV status and geographical region retained; leave-one-region-out selector evaluation completed | Full GPL10558 annotation loaded; 31,266 probes mapped (66.1%), 16,057 unmapped, 13 ambiguous; KEGG incidence has 373 pathways and 65,235 memberships |
| GSE2034 breast cancer bone-relapse outcome, GPL96, 286 samples × 22,283 probes | Converted with ID-joined labels; the matrix target is specifically bone relapse yes/no, not all cancer relapse; 5 × 3 repeated nested-CV benchmark completed | Full GPL96 annotation loaded; 21,156 probes mapped (94.9%), 1,127 unmapped, 1,223 ambiguous; KEGG incidence has 373 pathways and 66,214 memberships |
| GSE2603 breast cancer bone-metastasis event, GPL96, 82 labeled samples × 22,283 probes | Converted from the GEO Series Matrix; 39 of 121 entries without a usable binary `bm event` label were excluded (22 missing, 17 `--`); MAS 5.0 source processing recorded | Same GPL96 mapping and KEGG incidence as GSE2034; independent transfer from GSE2034 evaluated once, with tuning confined to the training cohort |
| Other labeled numeric CSV/TSV with real feature IDs | Loader accepts target-in-table or separate labels joined by IDs; CLI input path is implemented. Independent datasets are not yet fully validated end to end. | Requires a user-supplied matching annotation and explicit platform accession; otherwise Bio-RAG and hypergraph selection are unavailable |
| Colon `.mat` export with `att_1`…`att_n` source-position names | Exploratory numeric data only; those names are not verified probe or gene IDs | No platform lookup or pathway interpretation until authentic feature IDs and matching annotation are obtained |
| Other unregistered platforms | Not yet registered or validated | Add a source- and schema-reviewed annotation entry, then validate it on a real matrix |
| RNA-seq counts, images, clinical text, or unlabeled data | Not supported by the current workflow | Not applicable |

This table describes input loading and current biological-context capability.
The registry verifies that a declared platform has a reviewed annotation
source and schema; it cannot infer the actual array platform from arbitrary
expression columns. Confirm the dataset's GEO platform accession before using
the registered mapping. GSE42568 and GSE37250 have passed input and annotation
validation on GPL570 and GPL10558, respectively. GSE42568 has an exploratory
nested-CV selector comparison. GSE37250 has an initial two-direction
leave-one-region-out evaluation. Mean balanced accuracy was 0.7959 for
univariate F-score, 0.8043 for hypergraph centrality, 0.8024 for mRMR, and
0.7388 for LASSO. There are only two held-out-region tests and selected-set
overlap was low, so this does not establish a reliable accuracy gain or broad
site generalization. GSE2034 has a 5-fold × 3-repeat nested-CV comparison on
its distinct bone-relapse outcome. Its mean balanced accuracies were 0.5890
for univariate F-score, 0.5788 for hypergraph centrality, 0.5646 for mRMR,
and 0.6288 for LASSO. These different targets cannot be pooled or directly
compared as if they measured the same prediction task. None of these cohorts
establishes clinical performance.

## Validation report requirements

Each run should produce a machine-readable and human-readable report containing:

- dataset ID, file format, dimensions, orientation, expression scale, and
  declared preprocessing;
- sample-ID and feature-ID uniqueness checks;
- label alignment, class counts, and whether the requested CV folds are valid;
- numeric type, missing-value, non-finite-value, constant-feature, and
  near-zero-variance counts;
- platform/organism annotation identity, source URL, file checksum, and
  matched, unmatched, and ambiguous feature counts;
- enabled and disabled workflow components, with reasons;
- warnings that could affect interpretation or reproducibility.

The implemented report includes dataset and declared platform metadata, table
format, dimensions, orientation, class counts and imbalance, sample-ID mode,
observed expression-value range, missing and non-finite counts, constant and
near-zero-variance feature counts, and warnings. Researchers can declare
dataset-specific expected minimum and maximum expression values; values outside
those bounds stop loading. Invalid missing values, non-numeric values,
mismatched label IDs, duplicate IDs, or infeasible fold counts also stop
loading with a specific error.
The platform annotation registry binds supported accessions to reviewed source
URLs and column schemas; the CLI prints the annotation checksum and exact-ID
coverage. Dataset/platform identity still comes from verified dataset metadata,
not from guessing based on probe names.

## Future additions

Support for another platform begins by adding a reviewed registry entry and
its provenance, validating its annotation schema and mapping coverage, then
running an independent dataset end to end. GPL570 passes input loading,
annotation, pathway incidence, and an exploratory selector comparison on
GSE42568. GPL10558 passes input loading, annotation, pathway incidence, and an
initial two-direction site-transfer evaluation on GSE37250. GPL96 passes input
loading, annotation, pathway incidence, and repeated nested selector evaluation
on GSE2034. Its bone-relapse target is distinct from the other dataset targets;
these results validate configurable workflow execution, not a single model
transferring across all cohorts. GSE2034 was also used as the training cohort
for a one-direction external transfer to GSE2603. All 22,283 GPL96 probe IDs
were shared. On GSE2603, balanced accuracy was 0.4506 for univariate F-score,
0.4485 for hypergraph centrality, 0.4947 for mRMR, and 0.4317 for LASSO.
Hypergraph accuracy was 0.7439, but the low balanced accuracy shows that this
accuracy was driven by the larger negative class. This single small external
cohort (14 positive samples) is exploratory and does not establish clinical
generalization. GSE2034's `bone relapses` and GSE2603's `bm event` are
harmonized as related binary bone-event outcomes, but may differ in follow-up
and event ascertainment.
Support for another measurement modality
requires a separate input contract and preprocessing design; it must not be
added by treating its columns as if they were microarray probes.
