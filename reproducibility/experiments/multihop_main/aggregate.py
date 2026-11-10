"""Verify the seven fits, then score the five folds and the RC18/RC20 transfer exactly as in the earlier runs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from common import save,sha,verify
from protocol import REFERENCE_SHA256,MULTIHOP_SHA256,make_tasks
from score import external_metrics,external_summary,per_metabolite,pathway_summary,rho


def read(path):return json.loads(Path(path).read_text())


def cross_validation(root,completed,out):
    assessment=dict(np.load(root/'inputs/assessment.npz',allow_pickle=False))
    columns=np.flatnonzero(assessment['nodes']>=0);n=len(assessment['sample_ids'])
    prediction=np.full((n,len(columns)),np.nan);seen=np.zeros(n,dtype=int);fold=np.full(n,-1);metrics=[]
    for task,data in completed:
        idx=data['indices'];assert np.array_equal(data['columns'],columns)
        prediction[idx]=data['predictions'];seen[idx]+=1;fold[idx]=task['fold']
        valid=np.isfinite(data['targets']);y=data['targets'][valid];v=data['predictions'][valid]
        metrics.append(dict(fold=task['fold'],samples=len(idx),observations=len(y),
            pooled_r2=float(1-((y-v)**2).sum()/((y-y.mean())**2).sum()),rmse=float(np.sqrt(((y-v)**2).mean()))))
    assert (seen==1).all() and np.isfinite(prediction).all()
    truth=assessment['targets'][:,columns];features=assessment['features'][columns];nodes=assessment['nodes'][columns]
    np.savez_compressed(out/'out_of_fold_predictions.npz',predictions=prediction,targets=truth,features=features,nodes=nodes,
        sample_ids=assessment['sample_ids'],fold=fold,groups=assessment['groups'])
    folds=pd.DataFrame(metrics).sort_values('fold');folds.to_csv(out/'fold_metrics.csv',index=False)
    scores=per_metabolite(truth,prediction,features,nodes);scores.to_csv(out/'biology_per_metabolite.csv',index=False)
    membership=pd.read_csv(root/'inputs/pathway_memberships.csv').merge(scores,on=['feature','node'],how='left',validate='many_to_one')
    membership.to_csv(out/'biology_graph_memberships.csv',index=False)
    pathway_summary(membership).to_csv(out/'biology_pathway_summary.csv',index=False)
    with np.load(root/'inputs/rna.npz') as z:
        assert np.array_equal(z['sample_ids'],assessment['sample_ids']);genes=z['genes'];rna=z['rna']
    examples=[]
    for item in read(root/'protocol.json')['examples']:
        gene,feature=item.split('|');js=np.flatnonzero(features==feature);gs=np.flatnonzero(genes==gene)
        row=dict(gene=gene,feature=feature,state='unavailable')
        if len(js)==len(gs)==1:
            j=int(js[0]);x=rna[:,int(gs[0])];ok=np.isfinite(truth[:,j])&np.isfinite(x)
            if ok.sum()>=10 and np.ptp(x[ok])>0 and np.ptp(truth[ok,j])>0:
                row.update(state='scorable',n=int(ok.sum()),expression_measured_rho=rho(x[ok],truth[ok,j]),
                           expression_predicted_rho=rho(x[ok],prediction[ok,j]),prediction_measured_rho=rho(truth[ok,j],prediction[ok,j]))
        examples.append(row)
    pd.DataFrame(examples).to_csv(out/'biology_gene_examples.csv',index=False)
    return dict(mean_pooled_r2=float(folds.pooled_r2.mean()),sd_pooled_r2=float(folds.pooled_r2.std()),
                mean_rmse=float(folds.rmse.mean()),sd_rmse=float(folds.rmse.std()))


def transfer(root,completed,out):
    meta=pd.read_csv(root/'inputs/external_holdout.csv',dtype=str,keep_default_na=False)
    frames=[]
    for task,data in completed:
        assert np.array_equal(data['indices'],meta.row_index.astype(int).to_numpy())
        keep=task['excluded_target_nodes'] or None
        frames.append(external_metrics(task['mode'],data['targets'],data['predictions'],data['nodes'],data['features'],
                                       meta.cohort.to_numpy(),meta.tissue.to_numpy(),keep=keep))
    metrics=pd.concat(frames,ignore_index=True);summary=external_summary(metrics)
    metrics.to_csv(out/'recomputed_per_target_metrics.csv',index=False);summary.to_csv(out/'verified_summary.csv',index=False)
    main=summary.loc[summary.group.isin(['RC18','RC20'])]
    return main[['mode','group','targets_scored','median_spearman','median_r2']].to_dict('records')


def aggregate(root):
    root=Path(root).resolve();verify(root);sys.path.insert(0,str(root/'code'))
    from task_verifier import verify_task
    tasks=read(root/'tasks.json')
    if tasks!=make_tasks(read(root/'inputs/external_withheld_nodes.json')):raise ValueError('Task declarations changed.')
    out=root/'summary';out.mkdir(exist_ok=True);inventory=[];completed=[]
    for task in tasks:
        row=dict(task=task['id'],kind=task['kind'],state='missing')
        if (root/'results'/task['id']/'status.json').exists():
            try:
                data,proof=verify_task(root,task);init=proof['initialization']
                if (init['full_reference_parameter_sha256'],init['model_parameter_sha256'])!=(REFERENCE_SHA256,MULTIHOP_SHA256):
                    raise ValueError('Initial weights differ from the multi-hop LOMO fits.')
                row.update(state='verified',selected_epoch=proof['selected_epoch'],hours=proof['elapsed_seconds']/3600)
                completed.append((task,data))
            except (OSError,KeyError,ValueError,TypeError,AssertionError) as exc:row.update(state='unverified',reason=str(exc))
        inventory.append(row)
    pd.DataFrame(inventory).to_csv(out/'inventory.csv',index=False)
    folds=[c for c in completed if c[0]['kind']=='cv'];external=[c for c in completed if c[0]['kind']=='external']
    state=dict(state='complete' if len(completed)==len(tasks) else 'incomplete',verified=len(completed),required=len(tasks),
               cross_validation=cross_validation(root,folds,out) if len(folds)==5 else None,
               transfer=transfer(root,external,out) if len(external)==2 else None,manifest_sha256=sha(root/'manifest.json'))
    save(out/'summary.json',state)
    print(f"Verified {state['verified']}/{state['required']} fits. State: {state['state']}.")
    for key in ['cross_validation','transfer']:
        if state[key]:print(key,json.dumps(state[key],indent=2))
    return 0 if state['state']=='complete' else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();raise SystemExit(aggregate(a.root))
