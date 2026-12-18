# Pathway-Aware Feature Selection Method Specification

## Methods

### M4 original raw

The historical M4 objective is:

`F(S) = sum(r_g for g in S) + lambda_c * sum(w_e for e covered by S)`

The greedy marginal gain is:

`Delta(g | S) = r_g + lambda_c * sum(w_e for e in memberships(g) and S ∩ e = empty)`

The raw implementation uses `w_e = 1/sqrt(|e|)`.

### M4 normalized

M4 normalized uses the same objective but divides coverage gains by the fixed
maximum initial marginal coverage gain:

`normalization = 1 / max_g coverage_gain(g, empty)`

The denominator is fixed before selection. If it is zero, relevance-only
selection is used.

### M6a

M6a uses logarithmic diminishing coverage without degree correction:

`F(S) = sum(r_g) + lambda_c * sum w_e * log(1 + hits_e(S))`

### M6b

M6b uses degree-corrected capped-linear coverage:

`a_g = 1/sqrt(max(1,d_g))`

`F(S) = sum(r_g) + lambda_c * sum w_e * min(1, sum a_g for g in S ∩ e)`

### M6c

M6c uses degree-corrected logarithmic coverage:

`F(S) = sum(r_g) + lambda_c * sum w_e * log(1 + sum a_g for g in S ∩ e)`

## Monotonicity and approximation

The M4 binary coverage objective is monotone submodular when relevance is
non-negative and the coverage coefficient is non-negative. Greedy
cardinality-constrained maximization has the `(1-1/e)` approximation
guarantee for this form.

M6a/M6b/M6c are diminishing-return objectives. The logarithmic form is
monotone submodular when all weights and degree corrections are non-negative.
M6b's capped-linear form is monotone submodular. The approximation statement
does not apply to a redundancy penalty or arbitrary non-monotone extension.

## Inputs and outputs

Selectors accept:

- `relevance`: one-dimensional non-negative scores
- `H`: sparse or dense gene-by-pathway incidence matrix
- `k`: positive feature budget
- `lambda_c`: non-negative coverage coefficient

They return selected original feature indices, covered pathways, objective
diagnostics, and per-step history.

## Limitations

The methods are exploratory. Coverage does not prove biological usefulness,
and Golub-only results do not establish generalization or clinical validity.
