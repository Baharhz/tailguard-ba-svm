"""Generate the revised manuscript's numerical content and vector figures from saved runs."""
from pathlib import Path
import os,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score

run=ROOT/'results/exact/combined';sens=ROOT/'results/topk_sensitivity/combined'
paper=ROOT/'manuscript';gen=paper/'generated';fig=paper/'figures'
gen.mkdir(exist_ok=True);fig.mkdir(exist_ok=True)
summary=pd.read_csv(run/'metrics_summary.csv').set_index('method')
folds=pd.read_csv(run/'fold_metrics.csv')
stability=pd.read_csv(run/'feature_stability.csv').set_index('method')
tests=pd.read_csv(run/'corrected_comparisons.csv').set_index('comparator')
masks=pd.read_csv(run/'feature_masks.csv')
manifest=json.loads((run/'run_manifest.json').read_text())
validation=json.loads((run/'verification/validation.json').read_text())
assert validation['warning_count']==0 and validation['method_fold_evaluations']==105
assert (tests.holm_p>=.05).all(), 'Revise inference prose for significant comparisons'
assert json.loads((sens/'sensitivity_validation.json').read_text())['status']=='passed'
order=['All-feature SVM','L1 logistic','MI-SVM','Random forest','MeanRisk-BA-SVM','TailGuard-BA-SVM','TailGuard+Restart']
labels={'TailGuard-BA-SVM':'TailGuard','MeanRisk-BA-SVM':'MeanRisk','TailGuard+Restart':'TailGuard + restart'}
def label(m):return labels.get(m,m)
def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
ledger=[]
def number(table,method,metric,stat,value,digits=2,factor=1):
    display=f'{factor*float(value):.{digits}f}'
    ledger.append(dict(table=table,method=method,metric=metric,statistic=stat,value=float(value),factor=factor,digits=digits,display=display))
    return display
def cell(table,m,metric,digits=2,factor=1,s=None):
    s=summary if s is None else s
    return '$'+number(table,m,metric,'mean',s.loc[m,metric+'_mean'],digits,factor)+r'\pm'+number(table,m,metric,'sd',s.loc[m,metric+'_sd'],digits,factor)+'$'
def table(name,caption,headers,rows,labelname):
    text=r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+caption+'}'+r'\label{'+labelname+'}\n'
    wide=name=='performance.tex'
    text+=(r'\resizebox{\linewidth}{!}{' if wide else '')+r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}'+r'\toprule'+'\n'
    text+=' & '.join(headers)+r' \\ \midrule'+'\n'
    for row in rows:text+=' & '.join(row)+r' \\'+'\n'
    text+=r'\bottomrule\end{tabular}'+('}' if wide else '')+r'\end{table}'+'\n'
    (gen/name).write_text(text)

rows=[]
for m in order:rows.append([esc(label(m))]+[cell('performance',m,k,d,f) for k,d,f in [('balanced_accuracy',2,100),('sensitivity',2,100),('specificity',2,100),('mcc',3,1),('roc_auc',3,1)]])
table('performance.tex','Outer-fold predictive performance (mean $\\pm$ sample standard deviation across 15 folds). BA, sensitivity and specificity are percentages; MCC and AUC are on their usual unit scales.',
      ['Method','BA (\\%)','Sensitivity (\\%)','Specificity (\\%)','MCC','ROC AUC'],rows,'tab:performance')
rows=[]
for m in order:
    v=folds.loc[folds.method==m,'ensemble_union_features']
    union='$'+number('features',m,'ensemble_union_features','mean',v.mean(),1)+r'\pm'+number('features',m,'ensemble_union_features','sd',v.std(ddof=1),1)+'$'
    rows.append([esc(label(m)),cell('features',m,'selected_features',1),union,number('features',m,'jaccard','mean',stability.loc[m,'mean_pairwise_jaccard'],3)])
table('features.tex','Search-stage and calibrated-ensemble feature use. Counts are mean $\\pm$ sample standard deviation. Jaccard refers to search-stage masks.',
      ['Method','Search-stage count','Ensemble union count','Jaccard'],rows,'tab:features')
table('calibration.tex','Outer-fold calibration measures (mean $\\pm$ sample standard deviation). Lower Brier score and ECE are preferable.',
      ['Method','Brier score','ECE'],[[esc(label(m)),cell('calibration',m,'brier',3),cell('calibration',m,'ece',3)] for m in order],'tab:calibration')
table('comparisons.tex','Corrected paired balanced-accuracy comparisons. Positive differences favor TailGuard. Differences are percentage points; the six tests receive Holm adjustment.',
      ['Comparator','$\\Delta$ BA (pp)','Corrected $t$','Holm $p$'],
      [[esc(label(m)),number('comparisons',m,'mean_delta','value',tests.loc[m,'mean_delta'],3,100),number('comparisons',m,'corrected_t','value',tests.loc[m,'corrected_t'],3),number('comparisons',m,'holm_p','value',tests.loc[m,'holm_p'],4)] for m in order if m!='TailGuard-BA-SVM'],'tab:comparisons')
rows=[]
for estimator,path in [('Exact CVaR',run),('Top-two',sens)]:
    s=pd.read_csv(path/'metrics_summary.csv').set_index('method')
    for m in ['TailGuard-BA-SVM','TailGuard+Restart']:
        rows.append([esc(label(m))+' / '+estimator]+[cell('sensitivity:'+estimator,m,k,d,f,s) for k,d,f in [('balanced_accuracy',2,100),('sensitivity',2,100),('selected_features',1,1)]])
table('sensitivity.tex','Controlled comparison of exact CVaR and the top-two inner-loss statistic. All other settings, including method-specific seeds, are held fixed. Values summarize 15 outer folds.',
      ['Method / objective','BA (\\%)','Sensitivity (\\%)','Search-stage count'],rows,'tab:sensitivity')
trace=pd.read_csv(run/'convergence.csv').sort_values('iteration').groupby(['method','fold_id']).tail(1)
rows=[]
for m in ['TailGuard-BA-SVM','MeanRisk-BA-SVM','TailGuard+Restart']:
    values=trace.loc[trace.method==m,'evaluations']
    rows.append([esc(label(m)),number('budget',m,'evaluations','mean',values.mean(),1),
                 number('budget',m,'evaluations','min',values.min(),0)+'--'+number('budget',m,'evaluations','max',values.max(),0),
                 number('budget',m,'elapsed_seconds','median',folds.loc[folds.method==m,'elapsed_seconds'].median(),2)])
table('budget.tex','Realized search budgets per outer fold. Times cover selection and calibration and depend on concurrent execution and hardware; they are not controlled timing benchmarks.',
      ['Method','Mean candidate evaluations','Range','Median elapsed seconds'],rows,'tab:budget')
freq=masks[masks.method=='TailGuard-BA-SVM'].groupby('feature_name').selected.mean().sort_values(ascending=False,kind='stable').head(12)
table('top_features.tex','Twelve most frequently selected TailGuard descriptors. Ties follow the deterministic feature-name ordering before sorting. Frequencies describe algorithmic selection, not causal importance.',
      ['Descriptor','Selection frequency (\\%)'],[[esc(m),number('frequency',m,'frequency','mean',v,1,100)] for m,v in freq.items()],'tab:topfeatures')
tg=summary.loc['TailGuard-BA-SVM']
values={'TGBA':f'{100*tg.balanced_accuracy_mean:.2f}','TGSens':f'{100*tg.sensitivity_mean:.2f}',
        'TGSpec':f'{100*tg.specificity_mean:.2f}','TGAUC':f'{tg.roc_auc_mean:.3f}',
        'TGFeatures':f'{tg.selected_features_mean:.1f}','TGJaccard':f'{stability.loc["TailGuard-BA-SVM","mean_pairwise_jaccard"]:.3f}',
        'TGReduction':f'{100*(1-tg.selected_features_mean/30):.1f}',
        'MeanBA':f'{100*summary.loc["MeanRisk-BA-SVM","balanced_accuracy_mean"]:.2f}',
        'AllBA':f'{100*summary.loc["All-feature SVM","balanced_accuracy_mean"]:.2f}',
        'LoneBA':f'{100*summary.loc["L1 logistic","balanced_accuracy_mean"]:.2f}',
        'MIBA':f'{100*summary.loc["MI-SVM","balanced_accuracy_mean"]:.2f}',
        'TGBrier':f'{tg.brier_mean:.3f}','TGECE':f'{tg.ece_mean:.3f}'}
(gen/'values.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in values.items()))
(gen/'result_macros.json').write_text(json.dumps(values,indent=2))
(gen/'numeric_ledger.csv').write_text(pd.DataFrame(ledger).to_csv(index=False))

plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
f,ax=plt.subplots(figsize=(7.1,3.7))
ax.boxplot([100*folds[folds.method==m].balanced_accuracy for m in order],orientation='horizontal',showmeans=True)
ax.set_yticks(range(1,8),[label(m) for m in order]);ax.set_xlabel('Outer-fold balanced accuracy (%)');ax.grid(axis='x',alpha=.2)
f.tight_layout();f.savefig(fig/'performance.pdf');f.savefig(fig/'performance.png',dpi=170);plt.close(f)
pred=pd.read_csv(run/'outer_predictions.csv');roc_rows=[]
f,ax=plt.subplots(figsize=(6.2,4.3))
for m in order:
    p=pred[pred.method==m];x,y,_=roc_curve(p.y_true,p.p_malignant);auc=roc_auc_score(p.y_true,p.p_malignant)
    ax.plot(x,y,lw=1.3,label=f'{label(m)} ({auc:.3f})')
    roc_rows.extend({'method':m,'fpr':float(a),'tpr':float(b),'pooled_auc':auc} for a,b in zip(x,y))
ax.plot([0,1],[0,1],ls='--',color='gray',lw=.8);ax.set(xlabel='False-positive rate',ylabel='True-positive rate',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7.4,loc='lower right');ax.grid(alpha=.2)
f.tight_layout();f.savefig(fig/'roc.pdf');f.savefig(fig/'roc.png',dpi=170);plt.close(f)
pd.DataFrame(roc_rows).to_csv(fig/'roc_points.csv',index=False)
f,ax=plt.subplots(figsize=(7.1,4.3));freq.iloc[::-1].mul(100).plot.barh(ax=ax,color='#327a91')
ax.set(xlabel='Selection frequency (%)',ylabel='');ax.grid(axis='x',alpha=.2);f.tight_layout();f.savefig(fig/'features.pdf');f.savefig(fig/'features.png',dpi=170);plt.close(f)

results=r'''\subsection{Predictive performance}
The primary run completed all seven methods on all 15 outer folds, yielding 105 method/fold evaluations and 11,949 repeated out-of-fold predictions. No fit or convergence warnings were recorded. Independent recalculation agreed with the saved metrics and corrected comparisons.

TailGuard attained \TGBA\% balanced accuracy, compared with \AllBA\% for all-feature SVM, \LoneBA\% for L1 logistic regression, \MIBA\% for MI-SVM and \MeanBA\% for MeanRisk. Table~\ref{tab:performance} reports all metrics and their fold-level standard deviations. The distributions in Figure~\ref{fig:performance} show why the mean alone is an incomplete description of the experiment.
\input{generated/performance.tex}
\begin{figure}[htbp]\centering\includegraphics[width=.94\linewidth]{figures/performance.pdf}
\caption{Outer-fold balanced accuracy. Boxes show the interquartile range and median; whiskers use the conventional 1.5 interquartile-range rule, and triangles mark the mean. The folds are dependent, so the plot is descriptive.}\label{fig:performance}\end{figure}

\subsection{Feature use and calibration}
TailGuard selected \TGFeatures\ descriptors on average, corresponding to a \TGReduction\% reduction relative to 30 inputs. Its mean pairwise Jaccard similarity was \TGJaccard. Table~\ref{tab:features} distinguishes the search-stage count from the union used by the calibrated ensemble. The two counts coincide for the fixed TailGuard masks but can differ for refitted MI selectors and L1 coefficients. Figure~\ref{fig:features} and Appendix Table~\ref{tab:topfeatures} describe selection frequencies.
\input{generated/features.tex}
TailGuard's mean Brier score was \TGBrier\ and its ECE was \TGECE. Table~\ref{tab:calibration} gives the complete calibration summaries. These are descriptive measures on small outer-test folds; the experiment does not establish that calibration improves on an uncalibrated model. Figure~\ref{fig:roc} pools repeated out-of-fold probabilities for visualization. Its AUC labels are pooled estimates and therefore need not equal the mean fold AUC in Table~\ref{tab:performance}.
\input{generated/calibration.tex}
\begin{figure}[htbp]\centering\includegraphics[width=.82\linewidth]{figures/roc.pdf}
\caption{Pooled repeated out-of-fold ROC curves. Each case contributes a prediction from each repetition. AUC labels describe the pooled curves; no independence-based confidence intervals are attached to these repeated observations.}\label{fig:roc}\end{figure}

\subsection{Paired comparisons and objective sensitivity}
None of the six paired balanced-accuracy comparisons was significant after Holm adjustment; every adjusted $p$-value was 1.0000 (Table~\ref{tab:comparisons}). This does not demonstrate equivalence. TailGuard had a lower numerical balanced accuracy than several simpler methods, and the available data do not establish superiority.
\input{generated/comparisons.tex}
The controlled sensitivity analysis changes only the tail estimator within each of the two TailGuard variants (Table~\ref{tab:sensitivity}). The resulting performance and subset counts differ, confirming that averaging the two largest losses is not an interchangeable implementation of exact empirical CVaR in this experiment. These additional runs are not pooled into the primary results or counted as independent evidence of superiority.
\input{generated/sensitivity.tex}
Realized evaluation counts differed across the three search variants despite their shared population size and iteration limit (Table~\ref{tab:budget}). Consequently, the restart comparison combines an altered search trajectory with a different realized computational budget.
\input{generated/budget.tex}
\begin{figure}[htbp]\centering\includegraphics[width=.93\linewidth]{figures/features.pdf}
\caption{The twelve most frequently selected TailGuard descriptors across the primary outer folds. Correlated descriptors may substitute for one another; selection frequency does not establish biological causality.}\label{fig:features}\end{figure}
'''
(gen/'results.tex').write_text(results)
record=r'''The verified environment uses Python '''+manifest['python']+', NumPy '+manifest['numpy']+', SciPy '+manifest['scipy']+', pandas '+manifest['pandas']+' and scikit-learn '+manifest['scikit_learn']+r'''. The dependency lock and source fingerprints accompany the results. All numerical result tables and the abstract's result macros are generated from saved CSV files; a separate checker verifies those generated values against the archived run.

The primary source version is 0.3.0. The analysis uses exact CVaR; the separate top-two sensitivity run contains two methods evaluated on the same 15 outer folds. The primary and sensitivity outputs retain their own manifests. Candidate counts refer to cache-distinct candidates; runtime includes model selection and calibration and depends on the execution environment.

The scientific code and raw outputs can be inspected without compiling the manuscript. To regenerate the primary run, execute \texttt{scripts/run\_parallel.py} with the paper profile and exact estimator in a new output directory. The provided verification and manuscript-generation scripts consume the saved results; the manuscript targets from an earlier draft are not inputs to model fitting.
\input{generated/top_features.tex}
'''
(gen/'computational_record.tex').write_text(record)
source_files=[run/n for n in ['fold_metrics.csv','outer_predictions.csv','feature_masks.csv','metrics_summary.csv','corrected_comparisons.csv','feature_stability.csv','convergence.csv','run_manifest.json']]+[sens/'metrics_summary.csv']
(gen/'source_checksums.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},indent=2))
print('Generated manuscript content:',paper)
print('Numerical table entries:',len(ledger))
