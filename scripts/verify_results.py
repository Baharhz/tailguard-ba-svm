"""Compare every displayed table number with newly measured repository outputs."""
from pathlib import Path
import json, hashlib, csv
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, matthews_corrcoef, brier_score_loss
from scipy.stats import t as student_t

import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--outdir',required=True,help='Combined experiment directory')
args=parser.parse_args()
run=Path(args.outdir).resolve()
OUT=run/'verification';OUT.mkdir(exist_ok=True)
target=json.loads((ROOT/'reference/paper_targets.json').read_text())
summary=pd.read_csv(run/'metrics_summary.csv').set_index('method')
masks=pd.read_csv(run/'feature_masks.csv')
freq=masks[masks.method=='TailGuard-BA-SVM'].groupby('feature_name').selected.mean()
tests=pd.read_csv(run/'corrected_comparisons.csv').set_index('comparator')
comparisons=[]

def compare(table,method,metric,stat,paper,measured,digits):
    comparisons.append(dict(table=table,method_or_feature=method,metric=metric,statistic=stat,
        paper=f'{paper:.{digits}f}',rerun=f'{measured:.{digits}f}',raw_rerun=float(measured),
        status='MATCH' if f'{paper:.{digits}f}'==f'{measured:.{digits}f}' else 'DIFFERENT'))

for method,values in target['table_I'].items():
    for metric,vals in zip(target['table_I_columns'],values):
        factor=100 if metric in ['balanced_accuracy','sensitivity','specificity','roc_auc'] else 1
        digits=1 if metric=='selected_features' else 3 if metric=='mcc' else 2
        for stat,value in zip(['mean','sd'],vals):
            compare('I',method,metric,stat,value,summary.loc[method,f'{metric}_{stat}']*factor,digits)
for feature,value in target['table_II'].items():
    compare('II',feature,'selection_frequency_percent','mean',value,freq[feature]*100,1)
for method,values in target['table_III'].items():
    for metric,vals in zip(['brier','ece'],values):
        for stat,value in zip(['mean','sd'],vals):
            compare('III',method,metric,stat,value,summary.loc[method,f'{metric}_{stat}'],3)
for method,values in target['table_IV'].items():
    for metric,value,digits in zip(['mean_delta','corrected_t','holm_p'],values,[4,3,4]):
        compare('IV',method,metric,'value',value,tests.loc[method,metric],digits)
assert len(comparisons)==142
stability=pd.read_csv(run/'feature_stability.csv').set_index('method')
t=summary.loc['TailGuard-BA-SVM'];other=target['other_results']
extras=[('TailGuard_Jaccard',stability.loc['TailGuard-BA-SVM','mean_pairwise_jaccard'],3),
    ('TailGuard_reduction_percent',100*(1-t.selected_features_mean/30),1),
    ('TailGuard_AUC_abstract',t.roc_auc_mean,3),
    ('BA_gain_vs_MeanRisk_percentage_points',100*(t.balanced_accuracy_mean-summary.loc['MeanRisk-BA-SVM','balanced_accuracy_mean']),2),
    ('sensitivity_gain_vs_MeanRisk_percentage_points',100*(t.sensitivity_mean-summary.loc['MeanRisk-BA-SVM','sensitivity_mean']),2),
    ('BA_loss_vs_All_feature_percentage_points',100*(summary.loc['All-feature SVM','balanced_accuracy_mean']-t.balanced_accuracy_mean),2),
    ('BA_loss_from_restart_percentage_points',100*(t.balanced_accuracy_mean-summary.loc['TailGuard+Restart','balanced_accuracy_mean']),2)]
for metric,value,digits in extras:compare('Text','TailGuard-BA-SVM',metric,'value',other[metric],value,digits)
predictions=pd.read_csv(run/'outer_predictions.csv')
for method,value in {'All-feature SVM':.994,'L1 logistic':.991,'MI-SVM':.995,
    'MeanRisk-BA-SVM':.991,'Random forest':.991,'TailGuard+Restart':.992,'TailGuard-BA-SVM':.991}.items():
    frame=predictions[predictions.method==method]
    compare('Figure 4',method,'pooled_repeated_OOF_AUC','value',value,roc_auc_score(frame.y_true,frame.p_malignant),3)
pd.DataFrame(comparisons).to_csv(OUT/'Every_Number_Comparison.csv',index=False)
figure7=[]
for name,estimated_count in target['figure_7_visually_inferred_counts'].items():
    figure7.append(dict(feature=name,paper_count_inferred_from_plot=estimated_count,
        rerun_count=int(round(freq[name]*15)),paper_frequency_estimate=estimated_count/15,
        rerun_frequency=float(freq[name]),note='Approximate visual reading of manuscript bar, not an original data value'))
pd.DataFrame(figure7).to_csv(OUT/'Figure_7_Visual_Comparison.csv',index=False)

# Independent calculation from predictions, without calling repository metric functions.
folds=pd.read_csv(run/'fold_metrics.csv')
independent=[]
for (method,fold),p in predictions.groupby(['method','fold_id']):
    row=folds[(folds.method==method)&(folds.fold_id==fold)].iloc[0]
    tn,fp,fn,tp=confusion_matrix(p.y_true,p.y_pred,labels=[0,1]).ravel()
    sensitivity=tp/(tp+fn);specificity=tn/(tn+fp)
    ece=0
    for b in range(10):
        keep=(p.p_malignant>=b/10)&((p.p_malignant<(b+1)/10) if b<9 else (p.p_malignant<=1))
        if keep.any():ece+=keep.mean()*abs(p.loc[keep,'y_true'].mean()-p.loc[keep,'p_malignant'].mean())
    computed=dict(balanced_accuracy=(sensitivity+specificity)/2,sensitivity=sensitivity,specificity=specificity,
        mcc=matthews_corrcoef(p.y_true,p.y_pred),roc_auc=roc_auc_score(p.y_true,p.p_malignant),
        brier=brier_score_loss(p.y_true,p.p_malignant),ece=ece,diagnostic_loss=.7*(1-sensitivity)+.3*(1-specificity))
    for key,value in computed.items():assert np.isclose(value,row[key],rtol=0,atol=1e-12),(method,fold,key)
    independent.append(dict(method=method,fold_id=int(fold),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
assert len(folds)==105 and len(predictions)==569*3*7
assert predictions.groupby(['method','repetition','sample_id']).size().eq(1).all()
for fold,frame in predictions.groupby('fold_id'):
    partitions=[tuple(zip(g.sort_values('sample_id').sample_id,g.sort_values('sample_id').y_true))
                for _,g in frame.groupby('method')]
    assert all(p==partitions[0] for p in partitions),fold
for (method,fold),frame in masks.groupby(['method','fold_id']):
    row=folds[(folds.method==method)&(folds.fold_id==fold)].iloc[0]
    assert len(frame)==30 and frame.feature_index.nunique()==30
    assert int(frame.selected.sum())==int(row.selected_features)
for method,frame in masks.groupby('method'):
    selections=[set(g.loc[g.selected==1,'feature_index']) for _,g in frame.groupby('fold_id')]
    jaccard=[len(a&b)/len(a|b) for i,a in enumerate(selections) for b in selections[i+1:]]
    assert np.isclose(np.mean(jaccard),stability.loc[method,'mean_pairwise_jaccard'],atol=1e-12)
manifest=json.loads((run/'run_manifest.json').read_text())
assert not manifest['is_partial'] and manifest['outer_folds_completed']==15
assert len(manifest['methods'])==7
pd.DataFrame(independent).to_csv(OUT/'Independent_Confusion_Counts.csv',index=False)
for method,s in summary.iterrows():
    group=folds[folds.method==method]
    for metric in ['balanced_accuracy','sensitivity','specificity','mcc','roc_auc','selected_features','brier','ece']:
        assert np.isclose(s[metric+'_mean'],group[metric].mean(),atol=1e-12)
        assert np.isclose(s[metric+'_sd'],group[metric].std(ddof=1),atol=1e-12)

# Verify corrected t and Holm values independently, using aligned method/fold rows.
pivot=folds.pivot(index='fold_id',columns='method',values='balanced_accuracy');raw={}
for method,row in tests.iterrows():
    delta=(pivot['TailGuard-BA-SVM']-pivot[method]).to_numpy()
    statistic=delta.mean()/np.sqrt((1/15+1/4)*delta.var(ddof=1))
    probability=2*student_t.sf(abs(statistic),14)
    assert np.isclose(statistic,row.corrected_t,atol=1e-12)
    assert np.isclose(probability,row.raw_p,atol=1e-12)
    raw[method]=probability
running=0
for rank,(method,p) in enumerate(sorted(raw.items(),key=lambda item:item[1])):
    running=max(running,min(1,p*(len(raw)-rank)))
    assert np.isclose(running,tests.loc[method,'holm_p'],atol=1e-12)

overview=pd.DataFrame(comparisons).groupby(['table','status']).size().unstack(fill_value=0)
overview.to_csv(OUT/'Match_Counts.csv')
print(overview)
print(summary[['balanced_accuracy_mean','sensitivity_mean','specificity_mean','selected_features_mean']].to_string())
print(stability.to_string())
print('Independent verification passed for all 105 method/fold evaluations and six paired tests.')

# Validate richer reconstruction artifacts, including original-coordinate feature masks.
union=pd.read_csv(run/'ensemble_union_masks.csv')
members=pd.read_csv(run/'ensemble_member_masks.csv')
assert len(members)==105*3*30 and len(union)==105*30
for (method,fold),group in members.groupby(['method','fold_id']):
    actual=group.groupby('feature_index').selected.max().sort_index().to_numpy()
    recorded=union[(union.method==method)&(union.fold_id==fold)].sort_values('feature_index').selected.to_numpy()
    assert np.array_equal(actual,recorded)
    saved=folds[(folds.method==method)&(folds.fold_id==fold)].ensemble_union_features.iloc[0]
    assert actual.sum()==saved
splits=json.loads((run/'split_indices.json').read_text())
outer={}
for split in splits:
    fold=split['fold_id'];train=set(split['outer_train']);test=set(split['outer_test'])
    assert not train&test and train|test==set(range(569))
    assert set(predictions[predictions.fold_id==fold].sample_id)==test
    if fold in outer:assert outer[fold]==train
    outer[fold]=train
    for inner in split['inner']:
        a,b=set(inner['train']),set(inner['validation'])
        assert not a&b and a|b==train
metadata=json.loads((run/'selection_metadata.json').read_text())
assert len(metadata)==105
for item in metadata:
    assert item['ensemble'] and len(item['calibration_splits'])==3
    for inner in item['calibration_splits']:
        a,b=set(inner['train']),set(inner['validation'])
        assert not a&b and a|b==outer[item['fold_id']]
warnings=json.loads((run/'warnings.json').read_text())
convergence=[w for w in warnings if w['category']=='ConvergenceWarning']
validation={'status':'passed','method_fold_evaluations':105,'prediction_rows':len(predictions),
    'paired_tests':6,'split_and_mask_checks':'passed','warning_count':len(warnings),
    'unresolved_convergence_warnings':len(convergence)}
(OUT/'validation.json').write_text(json.dumps(validation,indent=2))
print(validation)
