# Selector benchmark: GSE2034

**Platform:** GPL96
**Input:** 286 samples × 22283 features; classes `{'no_bone_relapse': 217, 'bone_relapse': 69}`
**CV:** 5 outer folds × 3 repeats; 2 inner folds.
**Annotation coverage:** 21156/22283 (94.9%); 1223 ambiguous.

| Selector | Accuracy | Balanced accuracy | Macro-F1 | Jaccard stability | Kuncheva stability |
| --- | ---: | ---: | ---: | ---: | ---: |
| univariate_f_score | 0.6784 ± 0.0601 | 0.5890 ± 0.0872 | 0.5787 ± 0.0773 | 0.2003 | 0.3528 |
| hypergraph_centrality | 0.6479 ± 0.0459 | 0.5788 ± 0.0744 | 0.5623 ± 0.0603 | 0.1990 | 0.3498 |
| mrmr | 0.6597 ± 0.0402 | 0.5646 ± 0.0636 | 0.5561 ± 0.0531 | 0.2117 | 0.3619 |
| lasso | 0.7529 ± 0.0457 | 0.6288 ± 0.0771 | 0.6317 ± 0.0816 | 0.1350 | 0.2451 |

This is an exploratory within-cohort nested-CV estimate, not external or clinical validation.
