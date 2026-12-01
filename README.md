# TailGuard verified study — version 0.3.0

Research software accompanying **“Tail-risk objectives for sparse breast cytology classification: a reproducible nested-validation study.”** The implementation is a documented reconstruction and revision, **not** recovered source code from the earlier TailGuard manuscript.

**Repository:** https://github.com/Baharhz/tailguard-ba-svm  
**Published code baseline:** commit `0fa39fd` (1 December 2026), prior to the documentation correction in this README.

## What this GitHub repository includes

- `src/tailguard/`: implementation of exact empirical CVaR, top-two sensitivity, binary bat feature search, baseline methods, and nested evaluation.
- `scripts/`: experiment runner, verification utilities, and manuscript/report generation scripts.
- `tests/`: automated tests (17 passed in the documented local verification).
- `requirements-lock.txt`, `pyproject.toml`: dependency specifications and package metadata.
- `METHOD_DECISIONS.txt`: documented methodological decisions.

**Important:** This GitHub repository is a **source-code release**, not the complete numerical research archive. It does **not** presently contain the saved `results/` (excluded by `.gitignore`), `archived_results/`, `manuscript/`, `reference/`, or the local audit files. Consequently, some verification and manuscript-generation commands **cannot run immediately after a fresh clone**. Archived raw outputs and manuscript-generation inputs need to be provided in a separate research archive, or experiments must first be rerun. Do not interpret a missing-file error as a failed scientific test.

## Scientific protocol

The experiments use the Wisconsin Diagnostic Breast Cancer (WDBC) dataset bundled with scikit-learn (569 cases, 30 descriptors; malignancy is positive). Stratified outer five-fold cross-validation is repeated three times (15 outer evaluations per method); inner three-fold cross-validation is repeated twice. Sigmoid probability calibration is confined to outer-training data. Seven primary methods are evaluated, and a separate two-method sensitivity analysis compares exact CVaR with the top-two statistic.

The asymmetric inner diagnostic loss is `0.70 × FNR + 0.30 × FPR`. With six inner losses and `alpha = 0.75`, **exact empirical CVaR** is `(largest_loss + 0.5 × second_largest_loss) / 1.5`. The **top-two** alternative is `(largest_loss + second_largest_loss) / 2`; it is *not* the primary objective. The manuscript makes no clinical validation or universal-superiority claim.

In the archived run reported in the revised manuscript, TailGuard achieved mean balanced accuracy **95.84%**, sensitivity **94.02%**, specificity **97.66%**, mean fold ROC AUC **0.991**, average **11.4** selected features, and mean pairwise Jaccard **0.266**. These are **reported archived-run results**, not results independently reproduced by every new GitHub clone. The corrected pairwise comparisons did not establish superiority over the simpler baselines.

## Install and run tests (Windows PowerShell)

From the root of a fresh clone, use Python 3.12 (the archived environment used Python 3.12.14):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q
```

Installing dependencies requires an internet connection. WDBC is included with scikit-learn. The archived local code verification passed 17 tests; test success by itself does not establish matching paper scores.

## Regenerate experiment outputs from source

The following commands launch substantial computations and create **new** directories under `results/` (which Git ignores). The runner refuses to overwrite an existing output directory; choose a different directory name or first back up existing outputs. Runtime and some stochastic trajectories can depend on hardware, Python/package versions, and execution conditions.

```powershell
.\.venv\Scripts\python.exe scripts/run_parallel.py --outdir results/exact --profile paper --workers 4
.\.venv\Scripts\python.exe scripts/run_parallel.py --outdir results/topk_sensitivity --profile paper --risk-estimator topk --methods TailGuard-BA-SVM TailGuard+Restart --workers 4
.\.venv\Scripts\python.exe scripts/verify_sensitivity.py
```

The main run has seven methods × 15 outer folds (105 evaluations); the top-two sensitivity run has two methods × 15 folds (30 evaluations). Use fewer workers if needed.

### Additional verification files required

- `scripts/verify_results.py --outdir results/exact/combined` **also requires** `reference/paper_targets.json` from the separate complete research package. It compares with historical manuscript targets, for which differences are expected; this comparison is distinct from internal consistency checks.
- `scripts/build_manuscript.py` and `scripts/verify_manuscript.py` require the separately maintained `manuscript/` input files and generated results, as well as successful primary and sensitivity verification artifacts.
- To verify the exact numerical tables in the revised manuscript without rerunning experiments, the saved experiment outputs and associated files must be obtained from the complete research archive (not yet deposited here).

Never edit experimental CSVs merely to match earlier paper targets. Record genuine output differences and their causes. The data and code availability statement of the manuscript should distinguish the public source repository from the complete results archive.

## Citation and scope

See [`CITATION.cff`](CITATION.cff) for software citation information. The WDBC dataset is distributed by the UCI Machine Learning Repository (DOI: [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B)); preserve dataset attribution and the repository's license. This is exploratory, retrospective research software; it has not been externally or clinically validated. A fixed version tag and permanent research-archive identifier should be assigned before manuscript submission.
