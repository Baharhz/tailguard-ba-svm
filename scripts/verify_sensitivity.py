"""Check the controlled top-two sensitivity run against the exact-CVaR run."""
from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,matthews_corrcoef,brier_score_loss,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--exact',default=str(ROOT/'results/exact/combined'))
parser.add_argument('--topk',default=str(ROOT/'results/topk_sensitivity/combined'))
args=parser.parse_args();exact,topk=Path(args.exact),Path(args.topk)
a=json.loads((exact/'run_manifest.json').read_text());b=json.loads((topk/'run_manifest.json').read_text())
assert a['config']['risk_estimator']=='exact' and b['config']['risk_estimator']=='topk'
assert {k:v for k,v in a['config'].items() if k!='risk_estimator'}=={k:v for k,v in b['config'].items() if k!='risk_estimator'}
assert a['source_sha256']==b['source_sha256'] and a['data_sha256']==b['data_sha256']
assert not a['is_partial'] and not b['is_partial']
folds=pd.read_csv(topk/'fold_metrics.csv');pred=pd.read_csv(topk/'outer_predictions.csv')
ref=pd.read_csv(exact/'outer_predictions.csv')
assert len(folds)==30 and len(pred)==569*3*2
assert set(folds.method)=={'TailGuard-BA-SVM','TailGuard+Restart'}
for (method,fold),p in pred.groupby(['method','fold_id']):
    row=folds[(folds.method==method)&(folds.fold_id==fold)].iloc[0]
    q=ref[(ref.method==method)&(ref.fold_id==fold)]
    assert set(p.sample_id)==set(q.sample_id)
    assert np.array_equal(p.sort_values('sample_id').y_true,q.sort_values('sample_id').y_true)
    tn,fp,fn,tp=confusion_matrix(p.y_true,p.y_pred,labels=[0,1]).ravel()
    sensitivity=tp/(tp+fn);specificity=tn/(tn+fp)
    ece=0
    for index in range(10):
        keep=(p.p_malignant>=index/10)&((p.p_malignant<(index+1)/10) if index<9 else (p.p_malignant<=1))
        if keep.any():ece+=keep.mean()*abs(p.loc[keep,'y_true'].mean()-p.loc[keep,'p_malignant'].mean())
    values={'balanced_accuracy':(sensitivity+specificity)/2,'sensitivity':sensitivity,'specificity':specificity,
        'mcc':matthews_corrcoef(p.y_true,p.y_pred),'roc_auc':roc_auc_score(p.y_true,p.p_malignant),
        'brier':brier_score_loss(p.y_true,p.p_malignant),'ece':ece,
        'diagnostic_loss':.7*(1-sensitivity)+.3*(1-specificity)}
    for key,value in values.items():assert np.isclose(value,row[key],rtol=0,atol=1e-12)
records=[]
for name,path in [('exact',exact),('topk',topk)]:
    table=pd.read_csv(path/'metrics_summary.csv')
    for _,row in table[table.method.isin(folds.method.unique())].iterrows():
        records.append({'method':row.method,'estimator':name,'balanced_accuracy_percent':100*row.balanced_accuracy_mean,
                        'selected_features_mean':row.selected_features_mean})
pd.DataFrame(records).to_csv(ROOT/'CVaR_Sensitivity_Comparison.csv',index=False)
(topk/'sensitivity_validation.json').write_text(json.dumps({'status':'passed','evaluations':30,
    'predictions':len(pred),'same_source_and_other_settings':True},indent=2))
print(pd.DataFrame(records).to_string(index=False))
print('Sensitivity verification passed.')
