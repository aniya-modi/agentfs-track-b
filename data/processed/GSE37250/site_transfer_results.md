# Site-transfer evaluation: GSE37250

**Groups:** Malawi, South Africa
**Protocol:** Each group is held out once. The other group(s) are used for all imputation, feature selection, scaling, and inner-CV model tuning.

| Selector | Mean accuracy | Mean balanced accuracy | Mean macro-F1 | Jaccard across site-specific selections |
| --- | ---: | ---: | ---: | ---: |
| univariate_f_score | 0.7829 | 0.7959 | 0.7829 | 0.0417 |
| hypergraph_centrality | 0.7942 | 0.8043 | 0.7938 | 0.0753 |
| mrmr | 0.7942 | 0.8024 | 0.7939 | 0.0714 |
| lasso | 0.7607 | 0.7388 | 0.7394 | 0.0101 |

## Per-group results

### univariate_f_score

- Held out **Malawi**: accuracy 0.7457, balanced accuracy 0.7715, macro-F1 0.7457; train n=189, test n=173.
- Held out **South Africa**: accuracy 0.8201, balanced accuracy 0.8202, macro-F1 0.8201; train n=173, test n=189.

### hypergraph_centrality

- Held out **Malawi**: accuracy 0.7630, balanced accuracy 0.7840, macro-F1 0.7629; train n=189, test n=173.
- Held out **South Africa**: accuracy 0.8254, balanced accuracy 0.8246, macro-F1 0.8247; train n=173, test n=189.

### mrmr

- Held out **Malawi**: accuracy 0.7630, balanced accuracy 0.7798, macro-F1 0.7625; train n=189, test n=173.
- Held out **South Africa**: accuracy 0.8254, balanced accuracy 0.8251, macro-F1 0.8252; train n=173, test n=189.

### lasso

- Held out **Malawi**: accuracy 0.7225, balanced accuracy 0.6791, macro-F1 0.6801; train n=189, test n=173.
- Held out **South Africa**: accuracy 0.7989, balanced accuracy 0.7986, macro-F1 0.7987; train n=173, test n=189.
