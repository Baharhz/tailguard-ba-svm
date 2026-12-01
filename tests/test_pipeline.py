import json
from pathlib import Path
import pandas as pd
import numpy as np
from tailguard.data import load_wdbc
from tailguard.evaluation import profile_config, run_experiment, corrected_paired_tests, feature_stability


def test_dataset_semantics():
    X, y, names, digest = load_wdbc()
    assert X.shape == (569, 30)
    assert (y == 1).sum() == 212
    assert names[0] == "mean radius"
    assert len(digest) == 64


def test_smoke_end_to_end(tmp_path: Path):
    config = profile_config("smoke", bats=2, iterations=1, max_outer_evals=1)
    run_experiment(tmp_path, config,
                   methods=["TailGuard-BA-SVM", "All-feature SVM"])
    folds = pd.read_csv(tmp_path / "fold_metrics.csv")
    preds = pd.read_csv(tmp_path / "outer_predictions.csv")
    assert len(folds) == 2
    assert len(preds) == 2 * folds.test_size.iloc[0]
    assert set(preds.y_true) == {0, 1}
    assert preds.p_malignant.between(0, 1).all()
    assert (folds.selected_features >= 1).all()
    assert (tmp_path / "tables" / "table_1_predictive_performance.csv").exists()
    assert (tmp_path / "figures" / "figure_4_pooled_roc.png").exists()
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["is_partial"]
    assert manifest["config"]["risk_estimator"] == "exact"


def test_paired_tests_finite():
    frame = pd.DataFrame({
        "fold_id": [1, 2, 3, 1, 2, 3],
        "method": ["TailGuard-BA-SVM"] * 3 + ["All-feature SVM"] * 3,
        "balanced_accuracy": [.8, .9, .88, .75, .92, .79],
    })
    tests = corrected_paired_tests(frame, outer_folds=3)
    assert len(tests) == 1
    assert np.isfinite(tests.corrected_t.iloc[0])
    assert 0 <= tests.holm_p.iloc[0] <= 1


def test_jaccard_stability():
    masks = pd.DataFrame([
        {"fold_id": fold, "method": "TailGuard-BA-SVM", "feature_index": i, "selected": value}
        for fold, values in [(1, [1, 1, 0]), (2, [0, 1, 1])]
        for i, value in enumerate(values)
    ])
    r = feature_stability(masks)
    assert r.mean_pairwise_jaccard.iloc[0] == 1 / 3
