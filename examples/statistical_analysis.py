"""Review matched-fold and exploratory across-cohort comparisons."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

root=Path("data/results")
out=root/"statistical_analysis"
out.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def write(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def holm(ps):
    order=np.argsort(ps); adjusted=np.zeros(len(ps)); prev=0.
    for rank,i in enumerate(order):
        prev=max(prev,min(1.,(len(ps)-rank)*ps[i])); adjusted[i]=prev
    return adjusted
metrics=read(root/"research_metrics/metrics.csv")
datasets=list(dict.fromkeys(r["dataset"] for r in metrics))
methods=list(dict.fromkeys(r["method"] for r in metrics))
values={(r["dataset"],r["method"]):float(r["balanced_accuracy"]) for r in metrics}
assert all((d,m) in values for d in datasets for m in methods)
matrix=np.array([[values[d,m] for m in methods] for d in datasets])
ranks=np.array([rankdata(-row,method="average") for row in matrix])
stat,p=friedmanchisquare(*matrix.T)
# Monte Carlo within-block label permutation, with ties retained.
rng=np.random.default_rng(42); exceed=0; draws=100000
obs=float(np.sum((ranks.mean(axis=0)-(len(methods)+1)/2)**2))
for _ in range(draws):
    perm=np.array([rng.permutation(row) for row in ranks])
    exceed+=int(np.sum((perm.mean(axis=0)-(len(methods)+1)/2)**2)>=obs-1e-12)
pairs=[]
for i,j in itertools.combinations(range(len(methods)),2):
    diff=matrix[:,i]-matrix[:,j]
    pv=1. if np.allclose(diff,0) else float(wilcoxon(diff,zero_method="wilcox",method="auto").pvalue)
    pairs.append({"method_a":methods[i],"method_b":methods[j],"cohorts":len(datasets),
                  "mean_difference":float(diff.mean()),"wilcoxon_p":pv})
for row,adj in zip(pairs,holm([r["wilcoxon_p"] for r in pairs])): row["holm_p"]=float(adj)
write("across_cohort_posthoc.csv",pairs)
write("mean_ranks.csv",[{"method":m,"mean_rank":float(ranks[:,i].mean())} for i,m in enumerate(methods)])
paired=read(root/"step5_summary/paired_corrected.csv")
write("paired_corrected.csv",paired)
degree=read(root/"step5_summary/degree_controls.csv")
write("degree_controls.csv",degree)
topology=read(root/"step5_summary/topology_controls.csv")
write("topology_controls.csv",topology)
summary={"datasets":datasets,"methods":methods,"friedman_statistic":float(stat),
         "friedman_asymptotic_p":float(p),"permutation_p":(exceed+1)/(draws+1),
         "permutations":draws,"seed":42,"posthoc":"paired Wilcoxon signed-rank, Holm across all method pairs",
         "limitations":"Five cohorts are few and may not be independent. Tasks and platforms differ; ranks are exploratory. Repeated folds are dependent. Corrected fold tests are approximate. Degree-control mean fold p values are descriptive, not pooled p values. Three rewires are insufficient for precise inference."}
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
