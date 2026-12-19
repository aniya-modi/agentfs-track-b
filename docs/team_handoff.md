# Team Handoff

## Repository state

The checkpoint branch contains the implemented selectors, nested-CV framework,
tests, ablation experiment runner, and Phase 2/3 documentation. Historical
Phase 2 outputs remain outside Git under `.phase2-results/`.

## Required resources

- Golub expression/reference data
- GPL80 annotation
- KEGG cached link/list snapshots
- Python 3.11+
- project `.venv`

## Data formats

The expression table uses samples by features. Feature IDs must be stable and
unique. Platform annotations map probe IDs to gene symbols. Exact KEGG
gene-to-pathway records are derived from the cached KEGG link/list snapshots.

## Reproduction

Run the experiment script from the repository root with the command in
`experiment_protocol.md`. Do not reuse a checkpoint from a different dataset,
grid, incidence matrix, split definition, or code version.

## Interpretation

Do not claim predictive superiority from one Golub run. M4/M6 coverage
differences show mechanism behavior, not biological usefulness. M2 is spectral
centrality and M5 is propagated-relevance top-k; they are not equivalent.

## Outstanding work

Independent datasets, external cohort validation, annotation-quality audit,
and larger Monte Carlo controls remain required before generalization claims.
