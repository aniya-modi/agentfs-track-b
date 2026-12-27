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
| hypergraph_centrality | 0.7439 | 0.4485 | 0.4266 | 0.6192 | 50 |
| mrmr | 0.5854 | 0.4947 | 0.4720 | 0.5772 | 100 |
| lasso | 0.6220 | 0.4317 | 0.4370 | 0.6165 | 100 |

## Interpretation limits

This is a directional transfer experiment on two public cohorts. The small positive class in the external cohort and differences in source processing limit precision. Harmonized labels represent a related bone-metastasis event endpoint; they do not guarantee identical follow-up or ascertainment definitions. This is not clinical validation.
