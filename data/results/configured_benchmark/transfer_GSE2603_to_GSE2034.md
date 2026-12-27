# External cohort transfer: GSE2603 → GSE2034

**Platform:** GPL96

**Endpoint:** harmonized binary bone-metastasis event

**Samples:** train 82 (negative 68, positive 14), test 286 (negative 217, positive 69)

**Shared probes:** 22283

**Pathway memberships:** 66214

Hyperparameters were selected by stratified inner CV on the training cohort only. The external test cohort was evaluated once and was not used for feature selection, scaling, or model tuning.

| Selector | Accuracy | Balanced accuracy | Macro-F1 | Train inner-CV balanced accuracy | Features |
| --- | ---: | ---: | ---: | ---: | ---: |
| univariate_f_score | 0.4545 | 0.5368 | 0.4467 | 0.5377 | 50 |
| hypergraph_centrality | 0.4510 | 0.5592 | 0.4475 | 0.5710 | 100 |
| mrmr | 0.4825 | 0.4514 | 0.4337 | 0.6037 | 50 |
| lasso | 0.4720 | 0.5483 | 0.4620 | 0.5710 | 100 |
| m6b | 0.5979 | 0.5324 | 0.5204 | 0.5707 | 100 |
| m6c | 0.4720 | 0.5483 | 0.4620 | 0.6008 | 50 |

## Interpretation limits

This is a directional transfer experiment on two public cohorts. The small positive class in the external cohort and differences in source processing limit precision. Harmonized labels represent a related bone-metastasis event endpoint; they do not guarantee identical follow-up or ascertainment definitions. This is not clinical validation.
