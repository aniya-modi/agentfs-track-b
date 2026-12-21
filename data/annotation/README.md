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
with its source column names (`ID`, `Gene Symbol`) and official NCBI GEO
annotation URL. If the full annotation file is not already cached, request it
explicitly with `--download-annotation`. The loader supports GEO's gzip file
and leading comment metadata, and reports a SHA-256 checksum for reproducible
runs.

`fixtures/gpl570_annotation_sample.tsv` contains five probe-to-symbol rows
visible in NCBI GEO's GSE18370 data table. That Series is explicitly assigned
to GPL570 on its GEO record. The fixture checks platform-specific column
handling and coverage reporting; it is **not** a substitute for the complete
GPL570 annotation. The full file is obtained from the official platform source
above. Source: [NCBI GEO GSE18370](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE18370)
and [NCBI GEO GPL570](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570).

After obtaining a labeled expression table with the original GPL570 probe IDs,
run the local workflow with `--platform GPL570 --download-annotation` and the
appropriate label/sample-ID options. Confirm that the reported platform title,
annotation checksum, and mapping coverage are plausible before interpreting
Bio-RAG or pathway results. The downloader only supplies the annotation; it
does not download or preprocess an expression dataset.
