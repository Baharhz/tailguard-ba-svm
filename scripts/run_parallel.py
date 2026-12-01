"""Execute identical outer-fold tasks in separate processes; merge without averaging twice."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import sys,json,contextlib,argparse,time
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))

def task(folder,profile,method,fold,estimator):
    from tailguard.evaluation import run_experiment,profile_config
    path=Path(folder)/'tasks'/f'{method.replace(" ","_")}_{fold:02}'
    path.mkdir(parents=True,exist_ok=False)
    with (path/'progress.log').open('w') as log,contextlib.redirect_stdout(log):
        run_experiment(path,profile_config(profile,risk_estimator=estimator),[method],False,[fold])
    return str(path)

def merge(root,paths,config,methods):
    import pandas as pd
    from tailguard.evaluation import _standard_summary,corrected_paired_tests,feature_stability
    from tailguard.reporting import generate_reports
    result=root/'combined';result.mkdir()
    for name in ['fold_metrics','outer_predictions','feature_masks','ensemble_member_masks',
                 'ensemble_union_masks','pareto_points','convergence']:
        files=[p/f'{name}.csv' for p in paths if (p/f'{name}.csv').exists()]
        if files:pd.concat([pd.read_csv(p) for p in files],ignore_index=True).to_csv(result/f'{name}.csv',index=False)
    folds=pd.read_csv(result/'fold_metrics.csv').sort_values(['method','fold_id'])
    total=config.outer_folds*config.outer_repeats
    assert len(folds)==len(methods)*total and folds.groupby('method').fold_id.nunique().eq(total).all()
    folds.to_csv(result/'fold_metrics.csv',index=False)
    _standard_summary(folds).to_csv(result/'metrics_summary.csv',index=False)
    corrected_paired_tests(folds,outer_folds=config.outer_folds).to_csv(result/'corrected_comparisons.csv',index=False)
    feature_stability(pd.read_csv(result/'feature_masks.csv')).to_csv(result/'feature_stability.csv',index=False)
    union=folds.groupby('method').ensemble_union_features.agg(['mean','std'])
    union.to_csv(result/'ensemble_union_summary.csv')
    for name in ['selection_metadata','split_indices','warnings']:
        records=[record for p in paths for record in json.loads((p/f'{name}.json').read_text())]
        (result/f'{name}.json').write_text(json.dumps(records,indent=2))
    manifests=[json.loads((p/'run_manifest.json').read_text()) for p in paths]
    reference=manifests[0]
    for m in manifests:
        assert all(m[k]==reference[k] for k in ['config','source_sha256','data_sha256','python','numpy','scipy','pandas','scikit_learn'])
    from datetime import datetime,timezone
    reference.update(methods=list(methods),outer_folds_completed=total,is_partial=False,
                     finished_utc=datetime.now(timezone.utc).isoformat(),execution='independent method/fold processes')
    (result/'run_manifest.json').write_text(json.dumps(reference,indent=2))
    generate_reports(result)
    return result

if __name__=='__main__':
    from tailguard.methods import ALL_METHODS
    from tailguard.evaluation import profile_config
    from tailguard.provenance import source_hashes
    parser=argparse.ArgumentParser()
    parser.add_argument('--outdir',required=True)
    parser.add_argument('--profile',choices=['smoke','pilot','paper'],default='paper')
    parser.add_argument('--risk-estimator',choices=['exact','topk'],default='exact')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--methods',nargs='+',choices=ALL_METHODS,default=list(ALL_METHODS))
    args=parser.parse_args()
    root=Path(args.outdir).resolve();root.mkdir(parents=True,exist_ok=False)
    config=profile_config(args.profile,risk_estimator=args.risk_estimator)
    from dataclasses import asdict
    (root/'frozen_configuration.json').write_text(json.dumps({'config':asdict(config),'methods':args.methods,'source_sha256':source_hashes()},indent=2))
    total=config.outer_folds*config.outer_repeats
    start=time.perf_counter();paths=[]
    # Mix methods within each fold so no long sequential MI queue remains.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(task,str(root),args.profile,m,f,args.risk_estimator)
                 for f in range(1,total+1) for m in args.methods]
        for future in as_completed(futures):
            paths.append(Path(future.result()))
            print(f'Completed {len(paths)}/{len(futures)}: {paths[-1].name}',flush=True)
    result=merge(root,sorted(paths),config,args.methods)
    (root/'wall_time_seconds.txt').write_text(str(time.perf_counter()-start))
    print(f'Complete: {result}',flush=True)
