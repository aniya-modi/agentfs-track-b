# External cohort transfer: GSE2034 → GSE2603

**Platform:** GPL96

**Endpoint:** harmonized binary bone-metastasis event

**Samples:** train 286 (negative 217, positive 69), test 82 (negative 68, positive 14)

**Shared probes:** 22283

**Pathway memberships:** 66214

Hyperparameters were selected by stratified inner CV on the training cohort only. The external test cohort was evaluated once and was not used for feature selection, scaling, or model tuning.

| Selector | Accuracy | Balanced accuracy | Macro-F1 | Train inner-CV balanced accuracy | Features |
| --- | ---: | ---: | ---: | ---: | ---: |
| univariate_f_score | 0.5122 | 0.4506 | 0.4246 | 0.6015 | 100 |
| hypergraph_centrality | 0.7561 | 0.4842 | 0.4750 | 0.6120 | 50 |
| mrmr | 0.6829 | 0.4685 | 0.4697 | 0.5996 | 50 |
| lasso | 0.5488 | 0.4727 | 0.4483 | 0.5636 | 100 |
| m6b | 0.7073 | 0.4265 | 0.4143 | 0.6099 | 50 |
| m6c | 0.5122 | 0.4506 | 0.4246 | 0.6015 | 100 |

## Interpretation limits

This is a directional transfer experiment on two public cohorts. The small positive class in the external cohort and differences in source processing limit precision. Harmonized labels represent a related bone-metastasis event endpoint; they do not guarantee identical follow-up or ascertainment definitions. This is not clinical validation.
