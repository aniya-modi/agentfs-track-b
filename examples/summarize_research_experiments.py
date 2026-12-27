"""Summarize completed Step 5 results and audit distinct-gene coverage."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from agentfs.bio_rag import load_probe_annotation
from agentfs.kegg import build_gene_pathway_memberships
from agentfs.platform_annotations import get_platform_annotation
from run_research_baselines import load_cohort


DATASETS=["Golub","GSE2034","GSE2603","GSE42568","GSE37250"]
PLATFORMS={"Golub":"GPL80","GSE2034":"GPL96","GSE2603":"GPL96","GSE42568":"GPL570","GSE37250":"GPL10558"}


def gene_incidence(ids, platform):
    spec=get_platform_annotation(platform)
    mapping=load_probe_annotation(spec.path,probe_column=spec.probe_column,gene_symbol_column=spec.gene_symbol_column)
    pathways,hashes=build_gene_pathway_memberships()
    genes=[]
    for probe in ids:
        symbols={s.strip().upper() for s in mapping.get(probe,[]) if s.strip()}
        genes.append(next(iter(symbols)) if len(symbols)==1 else None)
    universe=sorted({p for g in genes if g for p in pathways.get(g,())})
    cols={p:i for i,p in enumerate(universe)}
    symbols=sorted({g for g in genes if g})
    gi={g:i for i,g in enumerate(symbols)}
    rows=[]; cs=[]
    for g in symbols:
        for p in pathways.get(g,()):
            if p in cols: rows.append(gi[g]); cs.append(cols[p])
    G=sparse.csr_matrix((np.ones(len(rows)),(rows,cs)),shape=(len(symbols),len(universe)))
    return np.array([gi.get(g,-1) for g in genes]),G,hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("data/results/step5_summary"))
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    rows=[]; audit={}
    for name in DATASETS:
        paths=[Path("data/results/coverage_designs")/(name+".json"),
               Path("data/results/research_baselines")/(name+".json")]
        if not all(x.exists() for x in paths): continue
        X,y,ids,_,H,_=load_cohort(name)
        gene_index,G,hashes=gene_incidence(ids,PLATFORMS[name])
        audit[name]={"gene_pathways":G.shape[1],"unique_unambiguous_genes":G.shape[0],
                     "unmapped_or_ambiguous_probes":int(np.sum(gene_index<0)),"hashes":hashes}
        index={str(v):i for i,v in enumerate(ids)}
        ref=None
        for path in paths:
            report=json.loads(path.read_text())
            if report.get("smoke"): continue
            for method,result in report["methods"].items():
                folds=result["folds"]
                if len(folds)!=15: continue
                split=[(f["outer_train_indices"],f["outer_test_indices"]) for f in folds]
                if ref is None: ref=split
                assert split==ref, (name,method,"split mismatch")
                gene_cov=[]; uniq=[]
                for f in folds:
                    idx=np.array([index[str(v)] for v in f["selected_probe_ids"]])
                    g=np.unique(gene_index[idx]); g=g[g>=0]; uniq.append(len(g))
                    counts=np.asarray(G[g].sum(axis=0)).ravel()
                    gene_cov.append([float(np.mean(counts>=n)) if counts.size else 0. for n in (1,2,3)])
                gc=np.mean(gene_cov,axis=0)
                rows.append({"dataset":name,"method":method,"folds":len(folds),
                    "balanced_accuracy":result["mean_balanced_accuracy"],"macro_f1":result["mean_macro_f1"],
                    "jaccard":result["jaccard_stability"],"kuncheva":result["kuncheva_stability"],
                    "nogueira":result["nogueira_stability"],"mean_abs_correlation":result["mean_absolute_correlation"],
                    "probe_c1":float(np.mean([f["c1"] for f in folds])),
                    "probe_c2":float(np.mean([f["c2"] for f in folds])),
                    "probe_c3":float(np.mean([f["c3"] for f in folds])),
                    "distinct_gene_c1":gc[0],"distinct_gene_c2":gc[1],"distinct_gene_c3":gc[2],
                    "mean_unique_mapped_genes":float(np.mean(uniq))})
    if rows:
        with (a.output/"metrics.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    (a.output/"mapping_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("Summarized",len(rows),"dataset-method pairs")


if __name__=="__main__": main()
