"""Tables and figures are regenerated exclusively from CSV experiment outputs."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


def generate_reports(outdir: str | Path) -> None:
    root = Path(outdir)
    folders = {key: root / key for key in ("figures", "tables")}
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(root / "fold_metrics.csv")
    predictions = pd.read_csv(root / "outer_predictions.csv")
    masks = pd.read_csv(root / "feature_masks.csv")
    summary = pd.read_csv(root / "metrics_summary.csv")
    stability_path = root / "feature_stability.csv"
    if stability_path.exists():
        pd.read_csv(stability_path).to_csv(folders["tables"] / "feature_stability.csv", index=False)

    def _fmt(group, metric, percentage=False, digits=2):
        avg = group[f"{metric}_mean"] * (100 if percentage else 1)
        sd = group[f"{metric}_sd"] * (100 if percentage else 1)
        return f"{avg:.{digits}f} ± {sd:.{digits}f}" if not pd.isna(sd) else f"{avg:.{digits}f}"

    table1 = []
    table3 = []
    for _, r in summary.iterrows():
        table1.append({"Method": r.method, "Bal. Acc. (%)": _fmt(r, "balanced_accuracy", True),
                       "Sens. (%)": _fmt(r, "sensitivity", True),
                       "Spec. (%)": _fmt(r, "specificity", True),
                       "MCC": _fmt(r, "mcc", digits=3),
                       "AUC (%)": _fmt(r, "roc_auc", True),
                       "|S|": _fmt(r, "selected_features", digits=1)})
        table3.append({"Method": r.method, "Brier score": _fmt(r, "brier", digits=3),
                       "ECE": _fmt(r, "ece", digits=3)})
    pd.DataFrame(table1).to_csv(folders["tables"] / "table_1_predictive_performance.csv", index=False)
    pd.DataFrame(table3).to_csv(folders["tables"] / "table_3_calibration.csv", index=False)

    if (root / "corrected_comparisons.csv").stat().st_size > 1:
        tests = pd.read_csv(root / "corrected_comparisons.csv")
        if not tests.empty and "comparator" in tests:
            tests.to_csv(folders["tables"] / "table_4_corrected_pairwise.csv", index=False)

    ref = masks[masks.method == "TailGuard-BA-SVM"]
    if not ref.empty:
        freq = (ref.groupby(["feature_index", "feature_name"], as_index=False)["selected"].mean()
                  .rename(columns={"selected": "selection_frequency"})
                  .sort_values(["selection_frequency", "feature_name"], ascending=[False, True]))
        freq.to_csv(folders["tables"] / "feature_selection_frequencies.csv", index=False)
        freq.head(12).to_csv(folders["tables"] / "table_2_top_features.csv", index=False)

        fig, ax = plt.subplots(figsize=(8, 9))
        sorted_freq = freq.sort_values("selection_frequency")
        ax.barh(sorted_freq.feature_name, sorted_freq.selection_frequency)
        ax.set(xlabel="Selection frequency across outer folds", xlim=(0, 1),
               title="Figure 7 — TailGuard feature-selection frequency")
        ax.grid(axis="x", alpha=.2)
        fig.tight_layout()
        fig.savefig(folders["figures"] / "figure_7_feature_frequencies.png", dpi=180)
        plt.close(fig)

    # Figure 3 — fold-wise balanced accuracy, not the single best split.
    names = list(folds.method.unique())
    values = [folds.loc[folds.method == m, "balanced_accuracy"].values for m in names]
    fig, ax = plt.subplots(figsize=(9, max(4, .55 * len(names) + 1.5)))
    version = tuple(int(v) for v in matplotlib.__version__.split(".")[:2])
    axis_option = {"orientation": "horizontal"} if version >= (3, 10) else {"vert": False}
    ax.boxplot(values, patch_artist=True, showmeans=True, **axis_option)
    ax.set_yticks(np.arange(1, len(names) + 1), labels=names)
    ax.set(xlabel="Outer-fold balanced accuracy", title="Figure 3 — Nested validation performance")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(folders["figures"] / "figure_3_balanced_accuracy_boxplot.png", dpi=180)
    plt.close(fig)

    # Figure 4 — pooled repeated-out-of-fold predictions; descriptive only.
    fig, ax = plt.subplots(figsize=(7, 6))
    for method in names:
        p = predictions[predictions.method == method]
        if p.y_true.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(p.y_true, p.p_malignant)
        auc = roc_auc_score(p.y_true, p.p_malignant)
        ax.plot(fpr, tpr, label=f"{method} ({auc:.3f})", linewidth=1.5)
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate",
           title="Figure 4 — Pooled out-of-fold ROC", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folders["figures"] / "figure_4_pooled_roc.png", dpi=180)
    plt.close(fig)

    convergence_path = root / "convergence.csv"
    if convergence_path.exists():
        trace = pd.read_csv(convergence_path)
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in trace.method.unique():
            grouped = trace[trace.method == method].groupby("iteration").selected_risk
            x = np.array(list(grouped.groups))
            avg = grouped.mean().to_numpy()
            std = grouped.std(ddof=1).fillna(0).to_numpy()
            ax.plot(x, avg, label=method)
            ax.fill_between(x, avg - std, avg + std, alpha=.14)
        ax.set(xlabel="Iteration", ylabel="Selected inner diagnostic risk",
               title="Figure 5 — Search convergence (mean ± SD)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folders["figures"] / "figure_5_convergence.png", dpi=180)
        plt.close(fig)

    pareto_path = root / "pareto_points.csv"
    if pareto_path.exists():
        pareto = pd.read_csv(pareto_path)
        pareto = pareto[pareto.method == "TailGuard-BA-SVM"]
        if not pareto.empty:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(pareto.selected_features, pareto.risk, s=19, alpha=.42)
            ax.set(xlabel="Selected features", ylabel="Upper-tail diagnostic loss",
                   title="Figure 6 — TailGuard nondominated archives")
            ax.grid(alpha=.2)
            fig.tight_layout()
            fig.savefig(folders["figures"] / "figure_6_pareto.png", dpi=180)
            plt.close(fig)
