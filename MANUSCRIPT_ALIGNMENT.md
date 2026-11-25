# Scientific alignment and validation checklist

Source manuscript: **TailGuard–BA–SVM: Tail-Risk-Aware Sparse Feature Selection for Robust Breast Cancer Diagnosis from Cytological Features** (7-page PDF provided by the author).

## Faithfully specified design choices

- WDBC from scikit-learn: 569 subjects, 30 continuous FNA cytology features, with 212 malignant (label 1) and 357 benign (label 0).
- The SVM uses a Gaussian/RBF kernel with class weight `{0:1, 1:1.5}`.
- Decision: 30 feature mask bits and two normalized continuous parameters. Search bounds `C ∈ [2^-5, 2^8]`, `gamma ∈ [2^-12, 2^3]`, logarithmically mapped.
- Weighted diagnostic loss: `0.7 * false-negative rate + 0.3 * false-positive rate`; per-class denominators.
- Pareto objectives: tail risk and fraction of features retained. Pareto-point utility: min-max normalized 80:20 risk/sparsity.
- V-shaped bit flip probability, frequency in `[0, 2]`, inertia annealing 0.9 to 0.4, pulse rate 0.1 to 0.9, local bit-flip probability 0.14 to 0.02.
- Core TailGuard = no forced restart; sensitivity variant restarts weakest quarter after four stagnant iterations.
- Population 12, iterations 16, seed 20260812.
- Repeated outer stratified 5-fold × 3; repeated inner stratified 3-fold × 2; three-fold sigmoid calibration on outer-training observations only.
- All seven paper comparators and ablations, 15 test folds, ROC AUC, sensitivity, specificity, balanced accuracy, MCC, Brier, ECE, feature stability, corrected t tests and Holm correction.

## Items requiring author confirmation for *exact* reproduction

1. **Equation (5) versus implementation description:** With alpha=0.75 and R=6, exact empirical CVaR weights 1.5 worst losses. The text says average two worst. Both are available; the paper-text top-2 convention is the default.
2. **Baseline tuning grids**: the PDF names grid searches but does not list exact values for each baseline. This release uses documented choices in `methods.py`; choose the original grids if retained in earlier code/notes.
3. **Bat initialization**: the PDF does not fully define distributions for initial masks, theta or velocities. This implementation uses Bernoulli(.5), Uniform(0,1) theta, and zero velocities.
4. **Candidate acceptance/tie handling**: the PDF specifies dominance or smaller normalized archive utility, but not all tie-break or local-trial update choices. This release fixes deterministic choices in `bat.py`.
5. **Local theta perturbation**: the PDF says shrinking Gaussian perturbation, but not its initial/final SD. This release uses 0.20 → 0.02.
6. **Calibrated decision threshold**: the paper does not explicitly say whether labels are generated from calibrated posterior probabilities or uncalibrated SVM scores. This code predicts with sigmoid-calibrated probabilities and the standard 0.5 class decision.
7. **MeanRisk and selection scoring for all baselines**: where necessary, this implementation uses the same class-weighted diagnostic loss across nested-validation searches; confirm original baseline tuning losses.
8. **Optimization randomness**: a master seed is not sufficient to exactly reconstruct separate RNG streams, mutation order, fold seeds, or software-version effects.

## Paper results to verify after running the full protocol

These are **targets quoted from the supplied manuscript**, **not generated or verified results from this repository**:

| Method | Paper balanced accuracy (%) | Paper mean feature count |
|---|---:|---:|
| All-feature SVM | 97.25 | 30.0 |
| L1 logistic | 96.61 | 10.5 |
| TailGuard–BA–SVM | 96.60 | 10.5 |
| MI–SVM | 96.48 | 20.0 |
| TailGuard+Restart | 96.09 | 8.9 |
| Random forest | 95.79 | 30.0 |
| MeanRisk–BA–SVM | 95.64 | 9.7 |

Additional targets: TailGuard sensitivity **95.44%**, specificity **97.75%**, MCC **0.934**, AUC **0.992**, mean Jaccard **0.230**, Brier **0.027**, ECE **0.052**. See manuscript Tables I–IV and Figures 3–7.

## Recommended before publication

- Run `tailguard run --profile paper --outdir results/paper` without partial-fold restrictions.
- Examine `run_manifest.json` to ensure **15 completed outer folds**, **all seven methods**, and **partial=false**.
- Compare our output Tables I–IV and Figures 3–7 against the manuscript; retain any differences and their cause in a reproducibility log rather than editing the CSVs manually.
- Reconcile the CVaR definition and actual implemented estimator; if necessary, update Eq. (5) or implementation prose/results rather than obscuring the discrepancy.
- If original source code or exact parameter grids are available, replace reconstructed components, rerun and document version changes.
- Update the manuscript's Data and Code Availability statement with the **real** GitHub repository URL after publication; do not claim exact paper result reproduction before verification.

**Research-only:** One retrospective cytology benchmark cannot establish clinical safety, and cross-validation p-values from repeated, dependent folds are not proof of broad superiority.
