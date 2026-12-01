# TailGuard verified study — version 0.3.0

Complete code, archived results and a separate revised manuscript are included. The original paper and earlier packages are unchanged. This is a documented reconstruction and revision, not the recovered source of the earlier paper.

## Start here

Read `manuscript/main.pdf`, open `REVIEW_NOTES.html`, and read `AUTHOR_CHECKLIST.txt` before submission. Upload the separate Overleaf ZIP as a new project with `main.tex` as the main document and pdfLaTeX as compiler. Generated tables and vector figures are included; no Python execution is needed in Overleaf.

The primary run contains seven methods times 15 folds; sensitivity contains two methods times 15 folds. All 135 evaluations completed without recorded fit warnings. Checks passed for 199 table numbers and 13 result macros. Seventeen tests passed in two invocations (16 existing tests and one added solver regression test); see TEST_RESULTS.txt.

TailGuard's mean balanced accuracy is 95.84%, with 11.4 selected features on average. Corrected comparisons do not establish superiority. This is an exploratory, single-dataset study without external clinical validation.

## Install and verify saved results (Windows PowerShell)

Extract the ZIP and open PowerShell in this folder. Use Python 3.12; the recorded environment is 3.12.14. Installing dependencies requires internet access. WDBC is included with scikit-learn.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/verify_results.py --outdir results/exact/combined
.\.venv\Scripts\python.exe scripts/verify_sensitivity.py
.\.venv\Scripts\python.exe scripts/verify_manuscript.py
```

The primary verifier ALSO compares the run with the OLD paper's targets. Historical differences are expected. `verify_manuscript.py` checks agreement with the NEW manuscript.

## Regenerate manuscript content from archived results

```powershell
.\.venv\Scripts\python.exe scripts/build_manuscript.py
.\.venv\Scripts\python.exe scripts/verify_manuscript.py
.\.venv\Scripts\python.exe scripts/build_results_report.py
```

Compile `manuscript/main.tex` twice with LaTeX or upload the manuscript folder to Overleaf. The shipped PDF was compiled using Tectonic and visually inspected. Numerical prose uses generated macros; qualitative interpretation requires human review after new experiments.

## Re-run all experiments

The runner refuses to overwrite output directories. Preserve the delivered results first. Execute the rename once, only when `archived_results` does not already exist:

```powershell
Rename-Item -LiteralPath results -NewName archived_results
.\.venv\Scripts\python.exe scripts/run_parallel.py --outdir results/exact --profile paper --workers 4
.\.venv\Scripts\python.exe scripts/verify_results.py --outdir results/exact/combined
.\.venv\Scripts\python.exe scripts/run_parallel.py --outdir results/topk_sensitivity --profile paper --risk-estimator topk --methods "TailGuard-BA-SVM" "TailGuard+Restart" --workers 4
.\.venv\Scripts\python.exe scripts/verify_sensitivity.py
.\.venv\Scripts\python.exe scripts/build_manuscript.py
.\.venv\Scripts\python.exe scripts/verify_manuscript.py
```

Use fewer workers if memory is limited. Allow all tasks to finish; smoke/pilot runs are not paper results. Runtime and timestamps vary by computer, and floating-point or dependency differences can affect stochastic search trajectories. Investigate failed checks before changing claims. Regeneration replaces generated manuscript content but preserves the archived run after the rename above.

## Files and provenance

- `src/tailguard`: scientific source; hashes match the archived run.
- `results/*/combined`: raw predictions, metrics, masks, splits, parameters, warnings and manifests.
- `results/*/tasks`: individual method/fold outputs.
- `manuscript/generated/numeric_ledger.csv`: table-number provenance.
- `manuscript/MANUSCRIPT_VALIDATION.json`: numerical verification.
- `reference`: historical comparison targets and seed report, never used to tune models.
- `METHOD_DECISIONS.txt`: decisions frozen before the reported full run.
- `CHECKSUMS.json`: release fingerprints, excluding itself.

Exact empirical CVaR is the primary objective; top-two is a separate sensitivity analysis. SAGA L1 regression uses an unpenalized intercept and is explicitly distinguished from the earlier LIBLINEAR baseline. No seed search was used to match paper scores.

Starting public code: https://github.com/Baharhz/tailguard-ba-svm at commit ea2f62003a883a7296c6c262606a6ef8e37656f1. This release has not been pushed to GitHub. Preserve the LICENSE and dataset attribution in the manuscript when redistributing.
