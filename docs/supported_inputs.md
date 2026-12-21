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
| GPL570 annotation adapter | Registry entry and source-specific parser implemented; mapping behavior checked against a five-row NCBI GEO sample | Full official annotation is downloadable and cached on request; a full independent GPL570 dataset has not yet been run end to end |
| Other labeled numeric CSV/TSV with real feature IDs | Loader accepts target-in-table or separate labels joined by IDs; CLI input path is implemented. Independent datasets are not yet fully validated end to end. | Requires a user-supplied matching annotation and explicit platform accession; otherwise Bio-RAG and hypergraph selection are unavailable |
| Colon `.mat` export with `att_1`…`att_n` source-position names | Exploratory numeric data only; those names are not verified probe or gene IDs | No platform lookup or pathway interpretation until authentic feature IDs and matching annotation are obtained |
| Other microarray platforms | Registry rejects unregistered accessions. GPL570 has a source-bound adapter and sample-level mapping check, but no full independent dataset benchmark yet. | Select a dataset whose GEO platform matches the accession; record exact-ID coverage and annotation checksum before pathway use |
| RNA-seq counts, images, clinical text, or unlabeled data | Not supported by the current workflow | Not applicable |

This table describes input loading and current biological-context capability.
The registry verifies that a declared platform has a reviewed annotation
source and schema; it cannot infer the actual array platform from arbitrary
expression columns. Confirm the dataset's GEO platform accession before using
the registered mapping. A mapping-parser check does not establish end-to-end
selector or predictive validation on a second dataset.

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
missing and non-finite counts, constant and near-zero-variance feature counts,
and warnings. Invalid missing values, non-numeric values, mismatched label IDs,
duplicate IDs, or infeasible fold counts stop loading with a specific error.
The platform annotation registry binds supported accessions to reviewed source
URLs and column schemas; the CLI prints the annotation checksum and exact-ID
coverage. Dataset/platform identity still comes from verified dataset metadata,
not from guessing based on probe names.

## Future additions

Support for another platform begins by adding a reviewed registry entry and
its provenance, validating its annotation schema and mapping coverage, then
running an independent dataset end to end. GPL570 currently reaches the
schema-and-mapping stage only. Support for another measurement modality
requires a separate input contract and preprocessing design; it must not be
added by treating its columns as if they were microarray probes.
