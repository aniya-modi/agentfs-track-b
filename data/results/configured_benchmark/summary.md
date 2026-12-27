# Multi-dataset benchmark

Within-cohort nested CV. All selectors share the same outer splits within each dataset.
Coverage is probe-incidence based. C1/C2/C3 are fractions of pathways hit by at least 1/2/3 selected probes.
Repeated folds overlap and their standard deviations are not independent confidence intervals.

| Dataset | Selector | Balanced accuracy | Macro-F1 | Jaccard | C1 | C2 | C3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSE2034 | univariate_f_score | 0.5890 | 0.5787 | 0.2003 | 0.4420 | 0.2041 | 0.0958 |
| GSE2034 | hypergraph_centrality | 0.5802 | 0.5664 | 0.2110 | 0.5895 | 0.4609 | 0.3657 |
| GSE2034 | mrmr | 0.5912 | 0.5784 | 0.1047 | 0.3743 | 0.1541 | 0.0597 |
| GSE2034 | lasso | 0.5898 | 0.5879 | 0.1814 | 0.5115 | 0.3106 | 0.1750 |
| GSE2034 | m6b | 0.6025 | 0.5852 | 0.3431 | 0.8098 | 0.6481 | 0.5289 |
| GSE2034 | m6c | 0.6282 | 0.6098 | 0.2709 | 0.7108 | 0.5217 | 0.4213 |
| GSE2603 | univariate_f_score | 0.5413 | 0.5238 | 0.1760 | 0.3669 | 0.1955 | 0.1153 |
| GSE2603 | hypergraph_centrality | 0.5668 | 0.5733 | 0.1927 | 0.6032 | 0.4368 | 0.3330 |
| GSE2603 | mrmr | 0.5682 | 0.5618 | 0.0555 | 0.3964 | 0.1487 | 0.0581 |
| GSE2603 | lasso | 0.5263 | 0.5012 | 0.1737 | 0.4138 | 0.1975 | 0.0926 |
| GSE2603 | m6b | 0.5509 | 0.5453 | 0.1173 | 0.6356 | 0.4860 | 0.3912 |
| GSE2603 | m6c | 0.5715 | 0.5578 | 0.1486 | 0.6309 | 0.4815 | 0.3961 |
| GSE37250 | univariate_f_score | 0.8831 | 0.8808 | 0.5843 | 0.3307 | 0.1394 | 0.0522 |
| GSE37250 | hypergraph_centrality | 0.8688 | 0.8669 | 0.5697 | 0.6136 | 0.4699 | 0.3437 |
| GSE37250 | mrmr | 0.8642 | 0.8624 | 0.3707 | 0.3251 | 0.1147 | 0.0492 |
| GSE37250 | lasso | 0.8566 | 0.8550 | 0.3433 | 0.3112 | 0.0835 | 0.0331 |
| GSE37250 | m6b | 0.8783 | 0.8762 | 0.5034 | 0.3694 | 0.1845 | 0.0922 |
| GSE37250 | m6c | 0.8750 | 0.8733 | 0.3955 | 0.4461 | 0.2695 | 0.1743 |
| GSE42568 | univariate_f_score | 0.9087 | 0.9154 | 0.5171 | 0.2382 | 0.0840 | 0.0349 |
| GSE42568 | hypergraph_centrality | 0.9087 | 0.9154 | 0.5142 | 0.3151 | 0.1197 | 0.0552 |
| GSE42568 | mrmr | 0.9151 | 0.9324 | 0.1970 | 0.2608 | 0.0679 | 0.0231 |
| GSE42568 | lasso | 0.9151 | 0.9354 | 0.4128 | 0.2209 | 0.0661 | 0.0214 |
| GSE42568 | m6b | 0.9186 | 0.9265 | 0.3682 | 0.7221 | 0.5811 | 0.4624 |
| GSE42568 | m6c | 0.9071 | 0.9098 | 0.3153 | 0.6495 | 0.5053 | 0.4193 |
