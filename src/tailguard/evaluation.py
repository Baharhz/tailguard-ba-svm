"""Repeated nested stratified evaluation, fold-level artifacts and inference."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import json
import platform
import warnings
import time
from .provenance import source_hashes, ensemble_masks
from .methods import method_seed
from sklearn.model_selection import StratifiedKFold

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import t as student_t
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold

from .data import load_wdbc
from .methods import ALL_METHODS, BAT_METHODS, calibrated_fit, select_method
from .objectives import diagnostic_loss, expected_calibration_error


@dataclass(frozen=True)
class ExperimentConfig:
    profile: str = "paper"
    seed: int = 20260812
    outer_folds: int = 5
    outer_repeats: int = 3
    inner_folds: int = 3
    inner_repeats: int = 2
    calibration_folds: int = 3
    bats: int = 12
    iterations: int = 16
    risk_estimator: str = "exact"
    max_outer_evals: int | None = None


def profile_config(profile: str = "paper", **overrides) -> ExperimentConfig:
    presets = {
        "smoke": dict(outer_folds=2, outer_repeats=1, inner_folds=2,
                      inner_repeats=1, calibration_folds=2, bats=3, iterations=2),
        "pilot": dict(outer_folds=3, outer_repeats=1, inner_folds=3,
                      inner_repeats=1, calibration_folds=3, bats=6, iterations=5),
        "paper": dict(outer_folds=5, outer_repeats=3, inner_folds=3,
                      inner_repeats=2, calibration_folds=3, bats=12, iterations=16),
    }
    if profile not in presets:
        raise ValueError(f"Unknown profile: {profile}")
    params = {"profile": profile, **presets[profile]}
    params.update({key: value for key, value in overrides.items() if value is not None})
    return ExperimentConfig(**params)


def metrics(y_true: np.ndarray, predicted: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "mcc": float(matthews_corrcoef(y_true, predicted)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "brier": float(brier_score_loss(y_true, proba)),
        "ece": float(expected_calibration_error(y_true, proba, bins=10)),
        "diagnostic_loss": float(diagnostic_loss(y_true, predicted)),
    }


def feature_stability(mask_frame: pd.DataFrame) -> pd.DataFrame:
    """Mean pairwise Jaccard of feature masks across outer folds by method."""
    records = []
    for method, frame in mask_frame.groupby("method", sort=False):
        vectors = [group.sort_values("feature_index").selected.to_numpy(dtype=bool)
                   for _, group in frame.groupby("fold_id", sort=True)]
        similarities = []
        for a, b in combinations(vectors, 2):
            union = np.logical_or(a, b).sum()
            intersection = np.logical_and(a, b).sum()
            similarities.append(float(intersection / union) if union else 1.)
        records.append({"method": method, "n_outer_masks": len(vectors),
                        "mean_pairwise_jaccard": float(np.mean(similarities))
                        if similarities else float("nan")})
    return pd.DataFrame(records)


def _standard_summary(folds: pd.DataFrame) -> pd.DataFrame:
    columns = ("balanced_accuracy", "sensitivity", "specificity", "mcc", "roc_auc",
               "accuracy", "precision", "f1", "brier", "ece", "diagnostic_loss",
               "selected_features")
    rows = []
    for name, group in folds.groupby("method", sort=False):
        record: dict = {"method": name, "n_outer_folds": int(len(group))}
        for col in columns:
            record[f"{col}_mean"] = group[col].mean()
            record[f"{col}_sd"] = group[col].std(ddof=1)
        rows.append(record)
    return pd.DataFrame(rows)


def corrected_paired_tests(folds: pd.DataFrame, reference: str = "TailGuard-BA-SVM",
                           outer_folds: int = 5) -> pd.DataFrame:
    """Nadeau-Bengio-style corrected t, with Holm correction per metric.

    Approximate because repeated CV folds are dependent and there is one dataset.
    """
    if reference not in set(folds["method"]):
        return pd.DataFrame(columns=["comparator", "mean_delta", "corrected_t", "raw_p", "n", "holm_p"])
    ref = folds.loc[folds.method == reference].set_index("fold_id")
    records = []
    for name in folds.method.unique():
        if name == reference:
            continue
        other = folds.loc[folds.method == name].set_index("fold_id")
        matched = ref[["balanced_accuracy"]].join(other[["balanced_accuracy"]],
                                                    how="inner", lsuffix="_ref", rsuffix="_comp")
        delta = (matched["balanced_accuracy_ref"] - matched["balanced_accuracy_comp"]).to_numpy()
        n = len(delta)
        if n < 2:
            continue
        variance = float(np.var(delta, ddof=1))
        correction = 1. / n + 1. / (outer_folds - 1)
        se = float(np.sqrt(correction * variance))
        if se == 0:
            tvalue = 0. if np.isclose(np.mean(delta), 0) else float(np.copysign(np.inf, np.mean(delta)))
        else:
            tvalue = float(np.mean(delta) / se)
        pvalue = (float(2 * student_t.sf(abs(tvalue), n - 1))
                  if np.isfinite(tvalue) else 0.)
        records.append({"comparator": name, "mean_delta": float(delta.mean()),
                        "corrected_t": tvalue, "raw_p": pvalue, "n": n})
    frame = pd.DataFrame(records, columns=["comparator", "mean_delta", "corrected_t", "raw_p", "n", "holm_p"])
    if frame.empty:
        return frame
    m = len(frame)
    order = np.argsort(frame.raw_p.to_numpy())
    adjusted = np.zeros(m)
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, min(1., float(frame.raw_p.iloc[index]) * (m - rank)))
        adjusted[index] = running
    frame["holm_p"] = adjusted
    return frame


def run_experiment(outdir: str | Path, config: ExperimentConfig,
                   methods: list[str] | tuple[str, ...] = ALL_METHODS,
                   make_reports: bool = True, fold_ids: list[int] | None = None) -> Path:
    """Run methods on the SAME outer folds. Writes raw independent artifacts.

    Note: a complete paper-profile experiment is compute intensive (CPU hours).
    The function does not substitute old manuscript results for measured results.
    """
    methods = list(dict.fromkeys(methods))
    if not methods or any(m not in ALL_METHODS for m in methods):
        raise ValueError(f"methods must be from: {ALL_METHODS}")
    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "run_manifest.json").exists():
        raise FileExistsError("Choose a new output directory; completed runs are immutable.")
    X, y, features, fingerprint = load_wdbc()
    outer = RepeatedStratifiedKFold(n_splits=config.outer_folds,
                                     n_repeats=config.outer_repeats,
                                     random_state=config.seed)
    fold_rows: list[dict] = []
    preds: list[dict] = []
    masks: list[dict] = []
    archives: list[dict] = []
    convergence: list[dict] = []
    member_rows, union_rows, metadata, splits, warning_rows = [], [], [], [], []
    total = config.outer_folds * config.outer_repeats
    if fold_ids is not None and (not fold_ids or any(i < 1 or i > total for i in fold_ids)):
        raise ValueError("fold_ids must contain valid 1-based outer fold IDs")

    for fold_id, (itrain, itest) in enumerate(outer.split(X, y), start=1):
        if config.max_outer_evals is not None and fold_id > config.max_outer_evals:
            break
        if fold_ids is not None and fold_id not in fold_ids:
            continue
        print(f"Outer fold {fold_id}/{total} | train={len(itrain)} test={len(itest)}", flush=True)
        Xtrain, ytrain = X[itrain], y[itrain]
        inner = RepeatedStratifiedKFold(n_splits=config.inner_folds,
                                         n_repeats=config.inner_repeats,
                                         random_state=config.seed + fold_id)
        inner_splits = list(inner.split(Xtrain, ytrain))
        splits.append({"fold_id": fold_id, "outer_train": itrain.tolist(), "outer_test": itest.tolist(),
                       "inner": [{"train": itrain[a].tolist(), "validation": itrain[b].tolist()} for a,b in inner_splits]})
        for method in methods:
            print(f"  {method}", flush=True)
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                selected = select_method(method, Xtrain, ytrain, inner_splits,
                                         config.seed, fold_id, config.profile,
                                         config.bats, config.iterations, config.risk_estimator)
                classifier, prediction_mask = calibrated_fit(
                    selected, method, Xtrain, ytrain, config.seed, fold_id,
                    config.calibration_folds)
            elapsed = time.perf_counter() - started
            for warning in caught:
                warning_rows.append({"method": method, "fold_id": fold_id,
                    "category": warning.category.__name__, "message": str(warning.message),
                    "source": warning.filename, "line": warning.lineno})
            members = ensemble_masks(classifier, prediction_mask, len(features))
            union = np.logical_or.reduce(members)
            for member_id, member in enumerate(members):
                for index, chosen in enumerate(member):
                    member_rows.append({"method": method, "fold_id": fold_id, "member_id": member_id,
                        "feature_index": index, "feature_name": features[index], "selected": int(chosen)})
            for index, chosen in enumerate(union):
                union_rows.append({"method": method, "fold_id": fold_id, "feature_index": index,
                    "feature_name": features[index], "selected": int(chosen)})
            calibration_seed = method_seed(config.seed, method + ":calibration", fold_id)
            cv = StratifiedKFold(n_splits=config.calibration_folds, shuffle=True, random_state=calibration_seed)
            metadata.append({"method": method, "fold_id": fold_id, "seed": method_seed(config.seed, method, fold_id),
                "calibration_seed": calibration_seed, "hyperparameters": selected.hyperparameters,
                "pipeline_parameters": {k: v for k,v in selected.pipeline.get_params().items()
                    if isinstance(v, (str, int, float, bool, type(None)))},
                "elapsed_seconds": elapsed, "ensemble": True, "ensemble_union_features": int(union.sum()),
                "calibration_splits": [{"train": itrain[a].tolist(), "validation": itrain[b].tolist()} for a,b in cv.split(Xtrain,ytrain)]})
            probability = classifier.predict_proba(X[itest][:, prediction_mask])[:, 1]
            prediction = classifier.predict(X[itest][:, prediction_mask])
            result = metrics(y[itest], prediction, probability)
            fold_rows.append({"fold_id": fold_id, "repetition": (fold_id - 1) // config.outer_folds + 1,
                              "fold_in_repetition": (fold_id - 1) % config.outer_folds + 1,
                              "method": method, "train_size": len(itrain), "test_size": len(itest),
                              "selected_features": int(selected.selected_mask.sum()),
                              "ensemble_union_features": int(union.sum()), "elapsed_seconds": elapsed,
                              **result})
            for row_index, truth, estimate, pred in zip(itest, y[itest], probability, prediction):
                preds.append({"fold_id": fold_id, "repetition": (fold_id - 1) // config.outer_folds + 1,
                              "method": method, "sample_id": int(row_index),
                              "y_true": int(truth), "y_pred": int(pred),
                              "p_malignant": float(estimate)})
            for index, (feature, chosen) in enumerate(zip(features, selected.selected_mask)):
                masks.append({"fold_id": fold_id, "method": method, "feature_index": index,
                              "feature_name": feature, "selected": int(chosen)})
            for archive_point in selected.pareto:
                archives.append({"fold_id": fold_id, "method": method, **archive_point})
            for trace_row in selected.trace:
                convergence.append({"fold_id": fold_id, "method": method, **trace_row})
            # Flush per-fold progress: long runs can be inspected before completion.
            pd.DataFrame(fold_rows).to_csv(root / "fold_metrics.csv", index=False)
            pd.DataFrame(preds).to_csv(root / "outer_predictions.csv", index=False)
            pd.DataFrame(masks).to_csv(root / "feature_masks.csv", index=False)
            if archives:
                pd.DataFrame(archives).to_csv(root / "pareto_points.csv", index=False)
            if convergence:
                pd.DataFrame(convergence).to_csv(root / "convergence.csv", index=False)

    pd.DataFrame(member_rows).to_csv(root / "ensemble_member_masks.csv", index=False)
    pd.DataFrame(union_rows).to_csv(root / "ensemble_union_masks.csv", index=False)
    (root / "selection_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (root / "split_indices.json").write_text(json.dumps(splits), encoding="utf-8")
    (root / "warnings.json").write_text(json.dumps(warning_rows, indent=2), encoding="utf-8")
    folds = pd.DataFrame(fold_rows)
    if folds.empty:
        raise RuntimeError("No folds were processed")
    pd.DataFrame(features, columns=["feature_name"]).to_csv(root / "feature_names.csv", index=False)
    _standard_summary(folds).to_csv(root / "metrics_summary.csv", index=False)
    feature_stability(pd.DataFrame(masks)).to_csv(root / "feature_stability.csv", index=False)
    corrected_paired_tests(folds, outer_folds=config.outer_folds).to_csv(root / "corrected_comparisons.csv", index=False)
    manifest = {
        "source_sha256": source_hashes(),
        "reconstruction_version": "0.3.0", "calibration_ensemble": True,
        "feature_count_definition": "search-stage count; ensemble union separately exported",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config), "methods": methods,
        "outer_folds_completed": int(folds.fold_id.nunique()),
        "outer_folds_planned": total,
        "is_partial": int(folds.fold_id.nunique()) < total,
        "data": "scikit-learn load_breast_cancer; malignant=1; FNA features, NOT mammograms",
        "data_sha256": fingerprint, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "warning": "Code is independently reconstructed from manuscript; exact baseline grids, candidate acceptance and initialization are not fully specified in PDF. Reported paper scores are not guaranteed.",
    }
    (root / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if make_reports:
        from .reporting import generate_reports
        generate_reports(root)
    return root
