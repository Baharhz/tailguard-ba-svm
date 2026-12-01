"""Independently check generated manuscript tables/macros against raw fold outputs."""
from pathlib import Path
import json,re,hashlib,itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,roc_auc_score
ROOT=Path(__file__).resolve().parents[1];gen=ROOT/'manuscript/generated'
run=ROOT/'results/exact/combined';sens=ROOT/'results/topk_sensitivity/combined'
folds=pd.read_csv(run/'fold_metrics.csv');top=pd.read_csv(sens/'fold_metrics.csv')
masks=pd.read_csv(run/'feature_masks.csv');pred=pd.read_csv(run/'outer_predictions.csv')
tests=pd.read_csv(run/'corrected_comparisons.csv').set_index('comparator')
order=['All-feature SVM','L1 logistic','MI-SVM','Random forest','MeanRisk-BA-SVM','TailGuard-BA-SVM','TailGuard+Restart']
labels={'TailGuard-BA-SVM':'TailGuard','MeanRisk-BA-SVM':'MeanRisk','TailGuard+Restart':'TailGuard + restart'}
def label(m):return labels.get(m,m)
def actual_row(name,key):
    lines=(gen/name).read_text().splitlines()
    row=[l for l in lines if l.startswith(key+' & ')]
    assert len(row)==1,(name,key)
    return [s.strip() for s in row[0].removesuffix(r' \\').split('&')][1:]
def stats(frame,m,key,digits=2,factor=1):
    values=frame.loc[frame.method==m,key]
    return f'${factor*values.mean():.{digits}f}'+r'\pm'+f'{factor*values.std(ddof=1):.{digits}f}$'
count=0
for m in order:
    expected=[stats(folds,m,k,d,f) for k,d,f in [('balanced_accuracy',2,100),('sensitivity',2,100),('specificity',2,100),('mcc',3,1),('roc_auc',3,1)]]
    assert actual_row('performance.tex',label(m))==expected,m
    count+=10
    sets=[set(g.loc[g.selected==1,'feature_index']) for _,g in masks[masks.method==m].groupby('fold_id')]
    jac=np.mean([len(a&b)/len(a|b) if a|b else 1 for a,b in itertools.combinations(sets,2)])
    expected=[stats(folds,m,'selected_features',1),stats(folds,m,'ensemble_union_features',1),f'{jac:.3f}']
    assert actual_row('features.tex',label(m))==expected,m
    count+=5
    assert actual_row('calibration.tex',label(m))==[stats(folds,m,'brier',3),stats(folds,m,'ece',3)]
    count+=4
for m,row in tests.iterrows():
    expected=[f'{100*row.mean_delta:.3f}',f'{row.corrected_t:.3f}',f'{row.holm_p:.4f}']
    assert actual_row('comparisons.tex',label(m))==expected,m
    count+=3
for name,frame in [('Exact CVaR',folds),('Top-two',top)]:
    for m in ['TailGuard-BA-SVM','TailGuard+Restart']:
        expected=[stats(frame,m,k,d,f) for k,d,f in [('balanced_accuracy',2,100),('sensitivity',2,100),('selected_features',1,1)]]
        assert actual_row('sensitivity.tex',label(m)+' / '+name)==expected
        count+=6
trace=pd.read_csv(run/'convergence.csv')
for m in ['TailGuard-BA-SVM','MeanRisk-BA-SVM','TailGuard+Restart']:
    final=trace[(trace.method==m)&(trace.iteration==16)].evaluations
    expected=[f'{final.mean():.1f}',f'{final.min():.0f}--{final.max():.0f}',f'{folds[folds.method==m].elapsed_seconds.median():.2f}']
    assert actual_row('budget.tex',label(m))==expected
    count+=4
freq=masks[masks.method=='TailGuard-BA-SVM'].groupby('feature_name').selected.mean().sort_values(ascending=False,kind='stable').head(12)
for name,value in freq.items():
    assert actual_row('top_features.tex',name)==[f'{100*value:.1f}']
    count+=1
tg=folds[folds.method=='TailGuard-BA-SVM'];features=tg.selected_features.mean()
sets=[set(g.loc[g.selected==1,'feature_index']) for _,g in masks[masks.method=='TailGuard-BA-SVM'].groupby('fold_id')]
jac=np.mean([len(a&b)/len(a|b) for a,b in itertools.combinations(sets,2)])
expected={'TGBA':f'{100*tg.balanced_accuracy.mean():.2f}','TGSens':f'{100*tg.sensitivity.mean():.2f}',
    'TGSpec':f'{100*tg.specificity.mean():.2f}','TGAUC':f'{tg.roc_auc.mean():.3f}',
    'TGFeatures':f'{features:.1f}','TGJaccard':f'{jac:.3f}','TGReduction':f'{100*(1-features/30):.1f}',
    'TGBrier':f'{tg.brier.mean():.3f}','TGECE':f'{tg.ece.mean():.3f}'}
for macro,method in [('MeanBA','MeanRisk-BA-SVM'),('AllBA','All-feature SVM'),('LoneBA','L1 logistic'),('MIBA','MI-SVM')]:
    expected[macro]=f'{100*folds[folds.method==method].balanced_accuracy.mean():.2f}'
macros=dict(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}\{([^}]+)\}',(gen/'values.tex').read_text()))
assert macros==expected,(macros,expected)
assert (tests.holm_p==1).all(), 'Manuscript inference sentence needs revision'
assert len(folds)==105 and len(pred)==11949
assert not json.loads((run/'warnings.json').read_text())
assert not json.loads((sens/'warnings.json').read_text())
manifest=json.loads((run/'run_manifest.json').read_text())
for name,digest in manifest['source_sha256'].items():
    assert hashlib.sha256((ROOT/'src/tailguard'/name).read_bytes()).hexdigest()==digest,name
for path,digest in json.loads((gen/'source_checksums.json').read_text()).items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
roc=pd.read_csv(ROOT/'manuscript/figures/roc_points.csv')
for m in order:
    p=pred[pred.method==m];x,y,_=roc_curve(p.y_true,p.p_malignant);a=roc[roc.method==m]
    assert np.allclose(a.fpr,x) and np.allclose(a.tpr,y)
    assert np.allclose(a.pooled_auc,roc_auc_score(p.y_true,p.p_malignant))
result={'status':'passed','verified_table_numbers':count,'verified_result_macros':len(expected),
    'table_files':7,'primary_method_fold_evaluations':105,'sensitivity_method_fold_evaluations':30,
    'fit_warnings':0,'source_hashes_match_run':True,'roc_points_verified':True,
    'scope':'Generated numerical result tables and macros; scientific validity and journal acceptance are separate questions.'}
(ROOT/'manuscript/MANUSCRIPT_VALIDATION.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
