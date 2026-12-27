"""Compare fixed-size baseline selectors using the coverage study's exact splits."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import RepeatedStratifiedKFold
from agentfs.baseline_selectors import MRMRSelector, LassoSelector
from agentfs.hypergraph_centrality import HypergraphCentralitySelector
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.research_cache import CachedSupportSelector
from agentfs.kegg import build_kegg_incidence
from agentfs.configured_dataset import load_configured_dataset


def load_cohort(name):
    if name == "Golub":
        frame = pd.read_csv("data/reference/golub_hu6800.csv.gz")
        y = (frame.pop("target").astype(str) == "AML").astype(int).to_numpy()
        H, hashes = build_kegg_incidence(frame.columns.tolist())
        return frame.to_numpy(dtype=float), y, frame.columns.tolist(), None, H, hashes
    data = load_configured_dataset(Path("data/processed") / name / "dataset.json")
    return (data.expression.to_numpy(dtype=float), data.labels.to_numpy(),
            data.expression.columns.tolist(), data.expression.index.tolist(),
            data.incidence, data.pathway_hashes)


def compact(result):
    records = result.pop("fold_records")
    for key in ("fold_metrics", "selector_history", "selected_indices", "accuracy_bootstrap_ci"):
        result.pop(key, None)
    result["folds"] = [{key: row[key] for key in (
        "repeat_id", "fold_id", "outer_train_indices", "outer_test_indices",
        "outer_balanced_accuracy", "outer_macro_f1", "selected_probe_ids",
        "mean_absolute_correlation", "c1", "c2", "c3")} for row in records]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["Golub","GSE2034","GSE2603","GSE37250","GSE42568"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, default=Path("data/results/research_baselines"))
    a = p.parse_args()
    X,y,ids,samples,H,hashes = load_cohort(a.dataset)
    outer,repeats,inner = (2,1,2) if a.smoke else (5,3,3)
    splits = list(RepeatedStratifiedKFold(n_splits=outer,n_repeats=repeats,random_state=42).split(X,y))
    factories = {"f_score": lambda: SelectKBest(f_classif,k=50),
                 "mrmr": lambda: MRMRSelector(top_k=50,candidate_pool=100),
                 "lasso": lambda: LassoSelector(top_k=50,C=1.0),
                 "hypergraph_centrality": lambda: HypergraphCentralitySelector(H=H,top_k=50)}
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / (a.dataset + ("_smoke" if a.smoke else "") + ".json")
    report = json.loads(path.read_text()) if path.exists() else {
        "dataset":a.dataset, "shape":list(X.shape), "smoke":a.smoke,
        "protocol":{"k":50,"outer_folds":outer,"repeats":repeats,"inner_folds":inner,
                    "seed":42,"classifier_C_grid":[0.1,1,10],"mrmr_candidate_pool":100,
                    "lasso_C":1.0}, "pathway_hashes":hashes, "methods":{}}
    for name,factory in factories.items():
        if name in report["methods"]:
            continue
        print(a.dataset,name,flush=True)
        result = run_repeated_nested_cv(X,y,selector_factory=lambda: CachedSupportSelector(factory()),
            param_grid={"classifier__C":[0.1,1.0,10.0]}, n_splits=outer,n_repeats=repeats,
            inner_splits=inner,random_state=42,cv_splits=splits,H=H,n_jobs=1,
            use_pipeline_cache=False,show_progress=False,feature_ids=ids,sample_ids=samples,
            experiment_metadata={"dataset_id":a.dataset,"method":name})
        report["methods"][name] = compact(result)
        path.write_text(json.dumps(report,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+"\n")
    print("Saved",path,flush=True)


if __name__ == "__main__":
    main()
