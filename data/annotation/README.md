# Platform annotations

`platforms.json` is the reviewed registry for platform-specific feature
annotation. Each entry binds a GEO platform accession to its official source,
organism, expected probe and symbol columns, and local cache filename. Add a
new platform only after checking its accession and table schema against the
dataset metadata.

`gpl80_probe_to_gene_symbol.tsv` contains the `ID` and `Gene symbol` columns
from NCBI GEO's platform annotation for **GPL80**, renamed to `Probe Set ID`
and `Gene Symbol` for use with `load_probe_annotation(...)`.

GPL80 is `[Hu6800] Affymetrix Human Full Length HuGeneFL Array`, the platform
used by the Golub Hu6800 reference matrix. Its table contains 7,129 probe set
IDs. The annotation identifies 6,434 rows with a non-empty gene-symbol field;
blank and multi-symbol rows are retained so Bio-RAG can report unmapped or
ambiguous mappings instead of guessing.

**Do not use GPL91 for this matrix.** NCBI identifies GPL91 as the distinct
HG-U95A platform. Platform accessions must match the dataset's actual array.

Source: [NCBI GEO GPL80](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL80)
and the GEO annotation file:
<https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL80/annot/GPL80.annot.gz>.
The source annotation table reports build 35 and annotation date 2016-08-09.

The Golub context example resolves this file through the registry, checks
exact-ID mapping coverage, and passes probe IDs to
`BioRAGClient.resolve_probe(..., platform="GPL80")`. Expression values and
sample labels are not loaded or sent to NCBI/KEGG.

## Second platform: GPL570

The registry includes GPL570, the Affymetrix Human Genome U133 Plus 2.0 Array,
with its source column names (`ID`, `Gene symbol`) and official NCBI GEO
annotation URL. The full NCBI file is currently cached here as
`GPL570.annot.gz` (annotation date Aug 09 2016); if it is removed, request it
with `--download-annotation`. The loader skips GEO's annotation metadata
preamble and reports a SHA-256 checksum for reproducible runs.

`fixtures/gpl570_annotation_sample.tsv` is a small schema test based on rows
visible in NCBI GEO's GSE18370 data table. The full official annotation was
then loaded against GSE42568, a 121-sample GPL570 Series Matrix, and its
coverage and pathway incidence are recorded in the validation report. Source:
[NCBI GEO GSE18370](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE18370),
[NCBI GEO GSE42568](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42568),
and [NCBI GEO GPL570](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570).

When the cached file is absent, the CLI can retrieve it with
`--platform GPL570 --download-annotation`. This downloads the annotation only;
it does not obtain or preprocess an expression dataset.

## Second additional platform: GPL10558

GPL10558 is the Illumina HumanHT-12 V4.0 expression beadchip. Its registry
entry uses NCBI GEO's `ID` and `Gene symbol` columns and the official platform
annotation file. The full annotation is cached as `GPL10558.annot.gz`, with
the downloaded file checksum recorded in each validation report.

The annotation was validated against GSE37250 (Active Tuberculosis versus
Latent TB infection): 31,266 of 47,323 retained probe IDs mapped to gene
symbols, 16,057 were unmapped, and 13 had ambiguous mappings. The KEGG snapshot
provided 65,235 probe-pathway memberships across 373 pathways. This establishes
input and annotation compatibility for this dataset; it does not yet establish
predictive generalization to a held-out site or other Illumina datasets.
Sources: [NCBI GEO GSE37250](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37250)
and [NCBI GEO GPL10558](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10558).

## Additional platform: GPL96

GPL96 is the Affymetrix Human Genome U133A Array. The registry uses the GEO
annotation columns `ID` and `Gene symbol`; the official GPL96 annotation file
is cached as `GPL96.annot.gz` and its run-time SHA-256 is recorded in reports.
GSE2034 was used to validate the mapping. Its 22,283 expression probe IDs
include 21,156 mapped IDs, 1,127 unmapped IDs, and 1,223 probes with multiple
gene-symbol candidates. The KEGG mapping contains 66,214 memberships across
373 pathways.

The GSE2034 input uses the GEO sample characteristic `bone relapses (1=yes,
0=no)`. Its target is therefore **bone relapse recorded vs no bone relapse
recorded**; do not relabel it as all relapse vs relapse-free, since a no-bone-
relapse label does not rule out another recurrence type. Source: [NCBI GEO
GSE2034](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE2034) and [NCBI
GEO GPL96](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL96).
