from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import pytest
import warnings
from tailguard.provenance import ensemble_masks
from tailguard.evaluation import run_experiment,profile_config,corrected_paired_tests
from tailguard.objectives import upper_tail_risk

def test_saga_l1_search_converges_on_previous_problem_fold():
    from sklearn.model_selection import RepeatedStratifiedKFold
    from tailguard.data import load_wdbc
    from tailguard.methods import select_method
    X,y,_,_=load_wdbc()
    train,_=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=20260812).split(X,y))[11]
    inner=list(RepeatedStratifiedKFold(n_splits=3,n_repeats=2,random_state=20260824).split(X[train],y[train]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        selection=select_method('L1 logistic',X[train],y[train],inner,20260812,12,'paper',12,16,'exact')
    assert not caught, [str(w.message) for w in caught]
    model=selection.pipeline.named_steps['clf']
    assert model.solver=='saga' and model.fit_intercept and model.max_iter==50000
    assert selection.selected_mask.shape==(30,)

def test_fractional_cvar_matches_variational_definition():
    losses=np.array([.01,.02,.03,.04,.1,.3])
    direct=min(t+np.maximum(losses-t,0).sum()/1.5 for t in losses)
    assert upper_tail_risk(losses)==pytest.approx(direct)
    assert direct==pytest.approx(7/30)
    assert upper_tail_risk(losses,estimator='topk')==pytest.approx(.2)

def test_ensemble_union_in_original_coordinate_space():
    def member(coefficients):
        return SimpleNamespace(estimator=SimpleNamespace(named_steps={'clf':SimpleNamespace(coef_=np.array([coefficients]))}))
    model=SimpleNamespace(calibrated_classifiers_=[member([1,0]),member([0,1])])
    masks=ensemble_masks(model,np.array([True,False,True]),3)
    assert np.array_equal(np.logical_or.reduce(masks),[True,False,True])
    assert [int(m.sum()) for m in masks]==[1,1]

def test_empty_comparisons_round_trip(tmp_path):
    frame=corrected_paired_tests(pd.DataFrame({'method':['All-feature SVM']}))
    path=tmp_path/'empty.csv';frame.to_csv(path,index=False)
    assert pd.read_csv(path).empty
    assert 'holm_p' in pd.read_csv(path).columns

def test_fold_sharding_and_split_isolation(tmp_path):
    config=profile_config('smoke')
    run_experiment(tmp_path/'full',config,['All-feature SVM'],False)
    run_experiment(tmp_path/'shard',config,['All-feature SVM'],False,[2])
    full=pd.read_csv(tmp_path/'full/outer_predictions.csv')
    shard=pd.read_csv(tmp_path/'shard/outer_predictions.csv')
    pd.testing.assert_frame_equal(full[full.fold_id==2].reset_index(drop=True),shard)
    manifest=json.loads((tmp_path/'shard/run_manifest.json').read_text())
    assert manifest['is_partial'] and manifest['outer_folds_completed']==1
    split=json.loads((tmp_path/'shard/split_indices.json').read_text())[0]
    train,test=set(split['outer_train']),set(split['outer_test'])
    assert not train&test and len(train|test)==569
    for item in split['inner']:
        a,b=set(item['train']),set(item['validation'])
        assert not a&b and a|b==train and not (a|b)&test
    meta=json.loads((tmp_path/'shard/selection_metadata.json').read_text())[0]
    for item in meta['calibration_splits']:
        a,b=set(item['train']),set(item['validation'])
        assert not a&b and a|b==train
    assert meta['ensemble'] and meta['ensemble_union_features']==30
