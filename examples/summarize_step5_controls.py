"""Summarize Step 5 controls, paired comparisons, and external transfer."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

ROOT=Path("data/results")
OUT=ROOT/"step5_summary"
DATASETS=["Golub","GSE2034","GSE2603","GSE42568","GSE37250"]


def write_csv(name,rows):
    if not rows: return
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    degree=[]; topology=[]; paired=[]; transfer=[]
    for name in DATASETS:
        real_path=ROOT/"coverage_designs"/(name+".json")
        if not real_path.exists(): continue
        real=json.loads(real_path.read_text())["methods"]
        path=ROOT/"research_controls"/(name+"_degree.json")
        if path.exists():
            d=json.loads(path.read_text())
            for method,folds in d["methods"].items():
                obs=np.mean([f["observed_c1_c2_c3"] for f in folds],axis=0)
                null=np.mean([f["null_mean"] for f in folds],axis=0)
                ps=np.mean([f["upper_tail_p"] for f in folds],axis=0)
                degree.append({"dataset":name,"method":method,"folds":len(folds),"draws_per_fold":d["draws_per_fold"],
                    **{f"observed_c{i+1}":obs[i] for i in range(3)},
                    **{f"null_mean_c{i+1}":null[i] for i in range(3)},
                    **{f"mean_fold_tail_p_c{i+1}":ps[i] for i in range(3)},
                    "mean_annotation_degree":float(np.mean([f["mean_degree"] for f in folds]))})
        for path in sorted((ROOT/"research_controls").glob(name+"_rewire_*.json")):
            if "smoke" in path.name: continue
            r=json.loads(path.read_text())
            for method,res in r["methods"].items():
                if method not in real: continue
                a=real[method]["folds"]; b=res["folds"]
                assert [(x["outer_train_indices"],x["outer_test_indices"]) for x in a]==[(x["outer_train_indices"],x["outer_test_indices"]) for x in b]
                topology.append({"dataset":name,"method":method,"seed":r["rewiring"]["seed"],
                    "retained_edge_fraction":r["rewiring"]["retained_edge_fraction"],
                    "real_balanced_accuracy":real[method]["mean_balanced_accuracy"],
                    "rewired_balanced_accuracy":res["mean_balanced_accuracy"],
                    "real_c3":float(np.mean([x["c3"] for x in a])),
                    "rewired_panel_original_c3":float(np.mean([x["c3"] for x in b]))})
        base_path=ROOT/"research_baselines"/(name+".json")
        methods=dict(real)
        if base_path.exists(): methods.update(json.loads(base_path.read_text())["methods"])
        for method,result in methods.items():
            if method=="f_score" or "f_score" not in methods: continue
            a=result["folds"]; b=methods["f_score"]["folds"]
            assert [(x["outer_train_indices"],x["outer_test_indices"]) for x in a]==[(x["outer_train_indices"],x["outer_test_indices"]) for x in b]
            diff=np.array([x["outer_balanced_accuracy"]-y["outer_balanced_accuracy"] for x,y in zip(a,b)])
            n=len(diff); ratio=np.mean([len(x["outer_test_indices"])/len(x["outer_train_indices"]) for x in a])
            se=np.sqrt((1/n+ratio)*np.var(diff,ddof=1))
            p=float(2*student_t.sf(abs(diff.mean()/se),df=n-1)) if se>0 else (1. if np.allclose(diff,0) else 0.)
            half=float(student_t.ppf(.975,n-1)*se)
            paired.append({"dataset":name,"method":method,"reference":"f_score","folds":n,
                "mean_difference":float(diff.mean()),"corrected_ci_low":float(diff.mean()-half),
                "corrected_ci_high":float(diff.mean()+half),"corrected_p_unadjusted":p})
    # Holm adjustment within each dataset's comparisons against F-score.
    for name in DATASETS:
        subset=sorted([r for r in paired if r["dataset"]==name],key=lambda r:r["corrected_p_unadjusted"])
        previous=0.0
        for rank,row in enumerate(subset):
            previous=max(previous,min(1.0,(len(subset)-rank)*row["corrected_p_unadjusted"]))
            row["holm_p_within_dataset"]=previous
    for path in sorted((ROOT/"step5_transfer").glob("*.json")):
        r=json.loads(path.read_text())
        for method,v in r["selectors"].items():
            transfer.append({"train":r["train_dataset"],"test":r["test_dataset"],"method":method,
                "accuracy":v["accuracy"],"balanced_accuracy":v["balanced_accuracy"],"macro_f1":v["macro_f1"],
                "training_inner_cv_balanced_accuracy":v["training_inner_cv_balanced_accuracy"],
                "selected_features":v["selected_feature_count"]})
    write_csv("degree_controls.csv",degree); write_csv("topology_controls.csv",topology)
    write_csv("paired_corrected.csv",paired); write_csv("external_transfer.csv",transfer)
    print("Rows",len(degree),len(topology),len(paired),len(transfer))


if __name__=="__main__": main()
