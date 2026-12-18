# Reference dataset inputs

## Golub leukemia / Hu6800

`golub_hu6800.csv.gz` is a small, compressed reference export of the
`Golub_Merge` ExpressionSet from Bioconductor's `golubEsets` 1.54.0 package.
It contains 72 samples, 7,129 expression features, the original Hu6800 probe
set IDs as feature headers, and the `ALL.AML` labels renamed to `target`.
Rows are samples and feature columns retain the feature order in the package.

This checked-in export makes the IDs and their order travel with the project.
The upstream scikit-feature `ALLAML.mat` file contains only `X` and `Y`; it
does not contain feature names, so it is not used for Golub ingestion.

To recreate the export, install Bioconductor `golubEsets` 1.54.0 and its
`Biobase` dependency, then run `Rscript scripts/export_golub_reference.R`:

```sh
Rscript -e 'if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager"); BiocManager::install("golubEsets")'
Rscript scripts/export_golub_reference.R
```

Sources:

- Bioconductor package: <https://bioconductor.org/packages/release/data/experiment/html/golubEsets.html>
- Package object documentation: <https://bioconductor.org/packages/release/data/experiment/manuals/golubEsets/man/golubEsets.pdf>
- Original study: Golub et al., *Molecular Classification of Cancer: Class Discovery and Class Prediction by Gene Expression Monitoring*, Science (1999).

## CuMiDa processed cohorts

`GSE10797_CuMiDa.csv` and `GSE45827_CuMiDa.csv` were downloaded from the
author-linked Zenodo record [10.5281/zenodo.4846212](https://zenodo.org/records/4846212),
which describes the files as processed microarray datasets with genes mapped by
Entrez ID. The CSVs contain `gene_<Entrez ID>` columns and a `Class` column.

- GSE10797: the checked-in CuMiDa file has 32 rows and 7,897 gene columns
  (27 Tumor, 5 Normal). GEO identifies platform GPL571.
- GSE45827: the downloaded CuMiDa file has 158 rows and 7,897 gene columns
  (122 Tumor, 36 Normal). GEO identifies platform GPL570. The benchmark loader
  averages rows sharing the same GSM accession after confirming their class
  labels agree, resulting in 136 evaluation units (105 Tumor, 31 Normal).

The expression values and class labels are preserved from the processed files.
For inputs with more than 1,000 features, the benchmark fits the top-variance
screen separately within each training fold. Feature-to-pathway incidence is
built from the saved KEGG REST mapping snapshot and the Entrez IDs in the CSV
headers.

## KEGG snapshot

`kegg_hsa_mapping_snapshot.json` stores the human gene-to-pathway and gene-list
responses used for the current benchmark. It was retrieved at
2026-12-18 12:06:23 UTC. The snapshot is reused by the runners so that later
comparisons use the same mapping inputs.

The Colon `.mat` source does not contain feature names. The notebook gives its
columns stable `att_1` through `att_2000` source-position identifiers. These
are dataset feature indices, not verified microarray probe IDs or gene IDs;
Bio-RAG must not resolve them without a matching platform annotation.
