import json

import numpy as np
import pytest
from scipy import sparse

from agentfs import configured_dataset as module
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.platform_annotations import PlatformAnnotation, summarize_annotation_coverage


def test_coverage_preserves_unmapped_and_ambiguous_ids():
    coverage = summarize_annotation_coverage(["p1", "p2", "p3"], {"p1": ["A"], "p2": ["B", "C"]})
    assert coverage["unmapped_feature_ids"] == ["p3"]
    assert coverage["ambiguous_feature_ids"] == ["p2"]


def test_configured_loader_aligns_labels_and_platform(tmp_path, monkeypatch):
    (tmp_path / "x.csv").write_text("sample_id,p1,p2,p3\ns1,1,2,3\ns2,2,3,4\ns3,3,4,5\ns4,4,5,6\ns5,5,6,7\ns6,6,7,8\ns7,7,8,9\ns8,8,9,10\n")
    (tmp_path / "y.csv").write_text("sample_id,label\ns8,B\ns7,A\ns6,B\ns5,A\ns4,B\ns3,A\ns2,B\ns1,A\n")
    config = tmp_path / "dataset.json"
    config.write_text(json.dumps({
        "dataset_id": "test", "platform_id": "GPLTEST", "organism": "Homo sapiens",
        "expression_file": "x.csv", "labels_file": "y.csv",
    }))
    spec = PlatformAnnotation("GPLTEST", "test", "Homo sapiens", "test", "v1", "", tmp_path / "a", "ID", "Gene")
    monkeypatch.setattr(module, "load_registered_annotation", lambda platform: (
        {"p1": ["A"], "p2": ["B", "C"]}, spec, "hash"
    ))
    monkeypatch.setattr(module, "build_kegg_incidence", lambda ids, **kwargs: (
        sparse.csr_matrix([[1, 0], [0, 1], [0, 0]]), {"snapshot": "hash"}
    ))
    dataset = module.load_configured_dataset(config, outer_splits=2, inner_splits=2)
    assert dataset.labels.tolist() == ["A", "B", "A", "B", "A", "B", "A", "B"]
    assert dataset.expression.columns.tolist() == ["p1", "p2", "p3"]
    assert dataset.coverage["pathway_mapped_features"] == 2
    assert dataset.coverage["ambiguous_feature_ids"] == ["p2"]
    spec_wrong = PlatformAnnotation("GPLTEST", "test", "Mus musculus", "test", "v1", "", tmp_path / "a", "ID", "Gene")
    monkeypatch.setattr(module, "load_registered_annotation", lambda platform: ({}, spec_wrong, "hash"))
    with pytest.raises(ValueError, match="organism"):
        module.load_configured_dataset(config, outer_splits=2, inner_splits=2)


@pytest.mark.parametrize("variant", ["m6b", "m6c"])
def test_m6_nested_cv_with_explicit_shared_splits(variant):
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(4)
    X = rng.normal(size=(24, 8))
    y = np.array([0, 1] * 12)
    X[:, 0] += y
    H = sparse.csr_matrix(np.eye(8, 4))
    splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y))
    result = run_repeated_nested_cv(
        X, y, selector_factory=lambda: DiminishingCoverageSelector(
            H=H, top_k=3, variant=variant, coverage_normalization="max_initial"
        ),
        param_grid={"selector__lambda_c": [0.0, 0.5], "classifier__C": [1.0]},
        n_splits=3, n_repeats=1, inner_splits=2, cv_splits=splits, H=H,
        n_jobs=1, show_progress=False,
    )
    assert len(result["selected_indices"]) == 3
    assert all(len(indices) == 3 for indices in result["selected_indices"])
