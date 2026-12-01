"""The seven paper methods, tuned strictly within outer-training data."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import hashlib
import warnings

import sklearn
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import make_scorer

from .bat import BatConfig, BinaryBatOptimizer
from .objectives import diagnostic_loss


class LoggedLogisticRegression(LogisticRegression):
    """Retain solver warning context without changing optimization or predictions."""
    def fit(self, X, y, sample_weight=None):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = super().fit(X, y, sample_weight=sample_weight)
        for warning in caught:
            warnings.warn(f'C={self.C}, max_iter={self.max_iter}, tol={self.tol}: {warning.message}',
                          warning.category, stacklevel=2)
        return result


ALL_METHODS = (
    "TailGuard-BA-SVM", "MeanRisk-BA-SVM", "TailGuard+Restart",
    "All-feature SVM", "MI-SVM", "L1 logistic", "Random forest",
)
BAT_METHODS = set(ALL_METHODS[:3])


def method_seed(master: int, method: str, fold: int) -> int:
    digest = hashlib.sha256(f"{master}:{method}:{fold}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def c_gamma(theta: np.ndarray) -> tuple[float, float]:
    return float(2.0 ** (-5 + 13 * theta[0])), float(2.0 ** (-12 + 15 * theta[1]))


def preprocessor() -> list[tuple]:
    return [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]


def svm_pipeline(mask: np.ndarray, C: float, gamma: float) -> Pipeline:
    """Feature slicing occurs outside; imputation and scaling occur inside fit."""
    if not np.any(mask):
        raise ValueError("Empty feature subset")
    return Pipeline(preprocessor() + [
        ("clf", SVC(kernel="rbf", C=C, gamma=gamma, class_weight={0: 1., 1: 1.5})),
    ])


def make_inner_evaluator(X: np.ndarray, y: np.ndarray,
                         splits: list[tuple[np.ndarray, np.ndarray]]):
    """Inner-validation candidates; never receives outer-test rows."""
    def evaluate(mask: np.ndarray, theta: np.ndarray) -> list[float]:
        C, gamma = c_gamma(theta)
        scores = []
        for train, val in splits:
            model = svm_pipeline(mask, C, gamma)
            model.fit(X[train][:, mask], y[train])
            prediction = model.predict(X[val][:, mask])
            scores.append(diagnostic_loss(y[val], prediction))
        return scores
    return evaluate


@dataclass
class Selection:
    pipeline: Pipeline
    selected_mask: np.ndarray
    hyperparameters: dict
    pareto: list[dict]
    trace: list[dict]


def _search(model: Pipeline, param_grid: dict, X: np.ndarray, y: np.ndarray,
            cv: list[tuple[np.ndarray, np.ndarray]]) -> GridSearchCV:
    # Every candidate assessed on identical inner partitions; no outer test leakage.
    def neg_cost(y_true, y_pred):
        return -diagnostic_loss(y_true, y_pred)
    search = GridSearchCV(
        model, param_grid, scoring=make_scorer(neg_cost), cv=cv,
        n_jobs=1, error_score="raise", refit=True,
    )
    search.fit(X, y)
    return search


def _svm_base():
    return Pipeline(preprocessor() + [
        ("clf", SVC(kernel="rbf", class_weight={0: 1., 1: 1.5})),
    ])


def _grid(profile: str) -> tuple[list[float], list[float]]:
    if profile == "smoke":
        return [0.5, 16.], [2 ** -9, 2 ** -3]
    if profile == "pilot":
        return [2 ** -3, 2, 2 ** 7], [2 ** -11, 2 ** -5, 2]
    # Methodological choice: the PDF does not provide exact baseline grid points.
    return [2 ** p for p in (-5, -1, 3, 6, 8)], [2 ** p for p in (-12, -8, -4, 0, 3)]


def select_method(method: str, X: np.ndarray, y: np.ndarray,
                  inner_splits: list[tuple[np.ndarray, np.ndarray]], seed: int,
                  fold: int, profile: str, bats: int, iterations: int,
                  risk_estimator: str) -> Selection:
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method: {method}")
    d = X.shape[1]
    mseed = method_seed(seed, method, fold)
    if method in BAT_METHODS:
        config = BatConfig(population=bats, iterations=iterations,
                           objective="mean" if method == "MeanRisk-BA-SVM" else "tail",
                           restart=method == "TailGuard+Restart",
                           risk_estimator=risk_estimator)
        optimizer = BinaryBatOptimizer(
            d, make_inner_evaluator(X, y, inner_splits), mseed, config)
        chosen = optimizer.fit()
        C, gamma = c_gamma(chosen.theta)
        pareto = [{"risk": p.risk, "feature_ratio": p.sparsity,
                   "selected_features": int(p.mask.sum()), "theta_C": float(p.theta[0]),
                   "theta_gamma": float(p.theta[1])} for p in optimizer.archive.points]
        return Selection(
            svm_pipeline(chosen.mask, C, gamma), chosen.mask,
            {"C": C, "gamma": gamma, "risk": chosen.risk,
             "evaluations": len(optimizer.cache)}, pareto, optimizer.trace,
        )

    gridC, gridGamma = _grid(profile)
    if method == "All-feature SVM":
        search = _search(_svm_base(), {"clf__C": gridC, "clf__gamma": gridGamma},
                         X, y, inner_splits)
        return Selection(clone(search.best_estimator_), np.ones(d, dtype=bool),
                         search.best_params_, [], [])

    if method == "MI-SVM":
        mi = partial(mutual_info_classif, random_state=mseed)
        pipeline = Pipeline(preprocessor() + [
            ("select", SelectKBest(score_func=mi)),
            ("clf", SVC(kernel="rbf", class_weight={0: 1., 1: 1.5})),
        ])
        k_values = ([5, 15, 30] if profile == "smoke"
                    else [5, 10, 20, 30] if profile == "pilot"
                    else [5, 10, 15, 20, 25, 30])
        search = _search(pipeline, {"select__k": [k for k in k_values if k <= d],
                                    "clf__C": gridC, "clf__gamma": gridGamma},
                         X, y, inner_splits)
        mask = search.best_estimator_.named_steps["select"].get_support().copy()
        # Selector is inside the calibration pipeline and re-learned per calibration split.
        return Selection(clone(search.best_estimator_), mask, search.best_params_, [], [])

    if method == "L1 logistic":
        # scikit-learn 1.8 deprecated `penalty=`; older versions need it.
        version = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
        sparsity_option = {"l1_ratio": 1.0} if version >= (1, 8) else {"penalty": "l1"}
        pipeline = Pipeline(preprocessor() + [
            ("clf", LoggedLogisticRegression(solver="saga", **sparsity_option,
                                        max_iter=50000, tol=1e-4, fit_intercept=True, class_weight={0: 1., 1: 1.5},
                                        random_state=mseed)),
        ])
        C_values = ([.05, 1., 20.] if profile == "smoke"
                    else [.01, .1, 1., 10., 100.])
        search = _search(pipeline, {"clf__C": C_values}, X, y, inner_splits)
        mask = np.abs(search.best_estimator_.named_steps["clf"].coef_[0]) > 1e-8
        return Selection(clone(search.best_estimator_), mask,
                         search.best_params_, [], [])

    forest = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(random_state=mseed, n_jobs=1)),
    ])
    params = ({"clf__n_estimators": [50], "clf__max_depth": [3, None],
               "clf__min_samples_leaf": [1]} if profile == "smoke" else
              {"clf__n_estimators": [100, 300], "clf__max_depth": [3, None],
               "clf__min_samples_leaf": [1, 3]})
    search = _search(forest, params, X, y, inner_splits)
    return Selection(clone(search.best_estimator_), np.ones(d, dtype=bool),
                     search.best_params_, [], [])


def calibrated_fit(selection: Selection, method: str, X: np.ndarray,
                   y: np.ndarray, seed: int, fold: int, calibration_folds: int = 3):
    """Fit calibration on outer-training data only, including all preprocessing."""
    mask = selection.selected_mask if method in BAT_METHODS else np.ones(X.shape[1], dtype=bool)
    calibration_cv = StratifiedKFold(
        n_splits=calibration_folds, shuffle=True,
        random_state=method_seed(seed, method + ":calibration", fold),
    )
    classifier = CalibratedClassifierCV(
        estimator=clone(selection.pipeline), method="sigmoid", cv=calibration_cv, ensemble=True,
    )
    classifier.fit(X[:, mask], y)
    return classifier, mask
