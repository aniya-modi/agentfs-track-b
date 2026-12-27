"""Degree-matched panel controls and degree-preserving topology experiments."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.model_selection import RepeatedStratifiedKFold
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.research_cache import CachedSupportSelector
from run_research_baselines import load_cohort, compact


def coverage(H, indices):
    counts = np.asarray(H[np.asarray(indices,dtype=int)].sum(axis=0)).ravel()
    available = np.asarray(H.sum(axis=0)).ravel() > 0
    return np.array([np.sum((counts >= k) & available) / max(1,available.sum()) for k in (1,2,3)])


def rewire(H, seed, swaps_per_edge=10):
    """Swap two memberships, preserving row and column degrees exactly."""
    H = sparse.csr_matrix(H, dtype=float)
    row = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr))
    col = H.indices.copy()
    membership = [set(H.indices[H.indptr[i]:H.indptr[i+1]]) for i in range(H.shape[0])]
    rng = np.random.default_rng(seed)
    accepted = 0
    for _ in range(swaps_per_edge * H.nnz):
        a,b = rng.integers(0,H.nnz,size=2)
        r,s,c,d = row[a],row[b],col[a],col[b]
        if r == s or c == d or d in membership[r] or c in membership[s]:
            continue
        membership[r].remove(c); membership[r].add(d)
        membership[s].remove(d); membership[s].add(c)
        col[a],col[b] = d,c
        accepted += 1
    W = sparse.csr_matrix((np.ones(len(row)),(row,col)),shape=H.shape)
    assert np.array_equal(H.getnnz(axis=0),W.getnnz(axis=0))
    assert np.array_equal(H.getnnz(axis=1),W.getnnz(axis=1))
    return W, {"seed":seed,"attempted_swaps":swaps_per_edge*H.nnz,"accepted_swaps":accepted,
               "retained_edge_fraction":float(H.multiply(W).nnz/max(1,H.nnz))}


def degree_controls(name, H, ids, root, draws):
    source = json.loads((Path("data/results/coverage_designs") / (name+".json")).read_text())
    if source["smoke"] or len(source["methods"]) != 4:
        raise ValueError("Complete full coverage study first")
    index = {str(v):i for i,v in enumerate(ids)}
    degree = np.asarray(H.getnnz(axis=1)).ravel()
    strata = {int(d):np.flatnonzero(degree==d) for d in np.unique(degree)}
    rng = np.random.default_rng(1701)
    output = {"dataset":name,"draws_per_fold":draws,"seed":1701,
              "definition":"Exact probe-degree histogram, sampling without replacement from full universe; selected probes may recur.",
              "methods":{}}
    for method, result in source["methods"].items():
        rows=[]
        for fold in result["folds"]:
            selected = np.array([index[str(v)] for v in fold["selected_probe_ids"]])
            target = degree[selected]
            counts = {int(d):int(np.sum(target==d)) for d in np.unique(target)}
            null=[]
            for _ in range(draws):
                panel = np.concatenate([rng.choice(strata[d],size=n,replace=False) for d,n in counts.items()])
                assert np.array_equal(np.sort(degree[panel]),np.sort(target))
                null.append(coverage(H,panel))
            null=np.asarray(null); observed=coverage(H,selected)
            rows.append({"repeat_id":fold["repeat_id"],"fold_id":fold["fold_id"],
                         "observed_c1_c2_c3":observed.tolist(),"null_mean":null.mean(axis=0).tolist(),
                         "null_sd":null.std(axis=0,ddof=1).tolist(),
                         "upper_tail_p":((1+(null>=observed-1e-12).sum(axis=0))/(draws+1)).tolist(),
                         "mean_degree":float(target.mean())})
        output["methods"][method]=rows
    root.mkdir(parents=True,exist_ok=True)
    (root/(name+"_degree.json")).write_text(json.dumps(output,indent=2)+"\n")


def topology(name,X,y,ids,samples,H,root,seeds,smoke):
    outer,repeats,inner=(2,1,2) if smoke else (5,3,3)
    splits=list(RepeatedStratifiedKFold(n_splits=outer,n_repeats=repeats,random_state=42).split(X,y))
    root.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        path=root/(name+f"_rewire_{seed}"+("_smoke" if smoke else "")+".json")
        if path.exists() and len(json.loads(path.read_text())["methods"])==2:
            continue
        W,audit=rewire(H,seed,1 if smoke else 10)
        report={"dataset":name,"smoke":smoke,"rewiring":audit,"methods":{},
                "protocol":{"k":50,"lambda":0.5,"outer_folds":outer,"repeats":repeats,
                            "inner_folds":inner,"seed":42,"classifier_C_grid":[0.1,1,10]}}
        if path.exists():
            old=json.loads(path.read_text())
            if old["rewiring"] != audit:
                raise ValueError("Rewiring snapshot mismatch")
            report=old
        for variant in ("m6b","m6c"):
            if variant in report["methods"]: continue
            print(name,seed,variant,flush=True)
            factory=lambda variant=variant:DiminishingCoverageSelector(H=W,top_k=50,lambda_c=0.5,
                variant=variant,weighting="sqrt",coverage_normalization="max_initial")
            result=run_repeated_nested_cv(X,y,selector_factory=lambda: CachedSupportSelector(factory()),
                param_grid={"classifier__C":[0.1,1,10]},n_splits=outer,n_repeats=repeats,
                inner_splits=inner,random_state=42,cv_splits=splits,H=H,n_jobs=1,
                use_pipeline_cache=False,show_progress=False,feature_ids=ids,sample_ids=samples,
                experiment_metadata={"dataset_id":name,"method":variant+"_rewired"})
            report["methods"][variant]=compact(result)
            path.write_text(json.dumps(report,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=["Golub","GSE2034","GSE2603","GSE37250","GSE42568"])
    p.add_argument("--mode",choices=["degree","topology"],required=True)
    p.add_argument("--draws",type=int,default=200)
    p.add_argument("--seeds",type=int,nargs="+",default=[101,102,103])
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--output",type=Path,default=Path("data/results/research_controls"))
    a=p.parse_args()
    X,y,ids,samples,H,_=load_cohort(a.dataset)
    if a.mode=="degree":
        degree_controls(a.dataset,H,ids,a.output,a.draws)
    else:
        topology(a.dataset,X,y,ids,samples,H,a.output,a.seeds,a.smoke)


if __name__=="__main__":
    main()
