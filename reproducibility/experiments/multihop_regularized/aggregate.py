"""Verify all 49 new fits, then compare them with the reference and multi-hop results on identical targets."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from common import save,sha,verify
from protocol import VARIANT,LABELS,make_tasks

COMPARED=('relational_full','relational_mcr_multihop',VARIANT)


def read(path):return json.loads(Path(path).read_text())


def csv_write(path,rows):
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)


def reused_results(root):
    from worker import configuration,prediction_layout
    records=read(root/'reused/verification.json')
    if records['state']!='verified' or records['count']!=49:raise ValueError('Incomplete reusable control inventory.')
    results={};fingerprints=set()
    for record in records['records']:
        task=dict(record['task'],variant='relational_full');node=task['node'];output=root/'reused'/str(node)
        for name,expected in record['files'].items():
            if sha(output/name)!=expected:raise ValueError('Reused artifact differs: '+str(output/name))
        status=read(output/'status.json');detail=record['verified_detail']
        if status['state']!='complete' or status['smoke']:raise ValueError('Reused result is not a completed fit.')
        if sha(output/'status.json')!=record['status_sha256']:raise ValueError('Reused status differs.')
        for phase in [1,2]:
            saved=read(output/f'phase{phase}/experiment_config.json')
            expected=configuration(root,task,phase,output/f'phase{phase}',epochs=300 if phase==1 else detail['selected_epoch']).to_dict()
            saved['training']['save_dir']=expected['training']['save_dir']
            for key in ['mudata_path','graph_path','gene_mapping_path','split_manifest_path']:saved['data'][key]=expected['data'][key]
            if saved!=expected:raise ValueError('Reusable model differs from the replacement protocol.')
            if read(output/f'phase{phase}/sample_indices.json')!=read(root/'inputs/splits.json')['lomo'][str(phase)]:
                raise ValueError('Reused fitting samples differ.')
        data=dict(np.load(output/'predictions.npz',allow_pickle=False))
        for key,value in prediction_layout(root,task).items():np.testing.assert_array_equal(data[key],value)
        if str(data['checkpoint_sha256'])!=status['artifacts']['phase2/best_model.pt']:raise ValueError('Reused prediction/checkpoint mismatch.')
        fingerprints.add(detail['initialization']['full_reference_parameter_sha256'])
        results[node]=(data,detail)
    if len(results)!=49 or len(fingerprints)!=1:raise ValueError('Unmatched reusable full-model results.')
    return results,next(iter(fingerprints))


def metrics(data):
    from scipy.stats import spearmanr
    observed=np.isfinite(data['targets'][:,0]);y=data['targets'][observed,0];p=data['predictions'][observed,0]
    if len(y)<10 or not np.isfinite(p).all() or np.ptp(y)==0:raise ValueError('Target is not scorable on the fixed panel.')
    mse=float(np.mean((y-p)**2));denom=float(np.sum((y-y.mean())**2))
    return dict(n=len(y),spearman=float(spearmanr(y,p).statistic) if np.ptp(p)>0 else 0.,
                r2=float(1-np.sum((y-p)**2)/denom),mse=mse,rmse=float(np.sqrt(mse)))


def summarize(rows):
    result=[]
    for variant in COMPARED:
        selected=[r for r in rows if r['variant']==variant]
        if len(selected)!=49:raise ValueError('All 49 targets are required for every summary.')
        r2=np.asarray([r['r2'] for r in selected])
        result.append(dict(variant=variant,label=LABELS[variant],targets=49,median_r2=float(np.median(r2)),
            percent_positive_r2=float(100*np.mean(r2>0)),r2_above_half=int(np.sum(r2>.5)),max_r2=float(np.max(r2)),
            median_spearman=float(np.median([r['spearman'] for r in selected]))))
    return result


def paired(rows):
    by={(r['variant'],r['node']):r for r in rows};nodes=sorted({r['node'] for r in rows})
    out=[]
    for other in ('relational_full','relational_mcr_multihop'):
        dr=np.array([by[VARIANT,n]['r2']-by[other,n]['r2'] for n in nodes])
        ds=np.array([by[VARIANT,n]['spearman']-by[other,n]['spearman'] for n in nodes])
        new_half=np.array([by[VARIANT,n]['r2']>.5 for n in nodes]);old_half=np.array([by[other,n]['r2']>.5 for n in nodes])
        out.append(dict(compared_with=other,higher_r2=int((dr>0).sum()),median_r2_difference=float(np.median(dr)),
            higher_spearman=int((ds>0).sum()),median_spearman_difference=float(np.median(ds)),
            above_half_only_new=int((new_half&~old_half).sum()),above_half_only_other=int((old_half&~new_half).sum())))
    return out


def aggregate(root):
    root=Path(root).resolve();verify(root);sys.path.insert(0,str(root/'code'))
    from task_verifier import verify_task
    tasks=read(root/'tasks.json');panel=read(root/'inputs/panel.json')
    if tasks!=make_tasks(panel):raise ValueError('Task declarations changed.')
    output=root/'summary';output.mkdir(exist_ok=True)
    reused,fingerprint=reused_results(root);rows=[];inventory=[]
    for target in panel:
        data,detail=reused[target['node']]
        rows.append(dict(variant='relational_full',**target,source='reused',**metrics(data)))
    # Multi-hop scores come from the frozen architecture run, on the identical targets and outcomes.
    for r in csv.DictReader((root/'inputs/architecture49_per_target.csv').open()):
        if r['variant']=='relational_mcr_multihop':
            rows.append(dict(variant=r['variant'],node=int(r['node']),feature=r['feature'],historical_fold=int(r['historical_fold']),
                source='architecture49',n=int(r['n']),spearman=float(r['spearman']),r2=float(r['r2']),mse=float(r['mse']),rmse=float(r['rmse'])))
    for task in tasks:
        row=dict(task_id=task['id'],variant=task['variant'],node=task['node'],state='missing')
        if (root/'results'/task['id']/'status.json').exists():
            try:
                data,detail=verify_task(root,task)
                if detail['initialization']['full_reference_parameter_sha256']!=fingerprint:raise ValueError('Shared initialization differs.')
                control=reused[task['node']][0]
                for key in ['sample_ids','features','nodes','targets']:np.testing.assert_array_equal(data[key],control[key])
                values=metrics(data);row.update(state='verified',**values)
                rows.append(dict(variant=task['variant'],node=task['node'],feature=task['feature'],historical_fold=task['historical_fold'],source='new',**values))
            except (OSError,ValueError,KeyError,TypeError,AssertionError) as exc:row.update(state='unverified',reason=str(exc))
        inventory.append(row)
    complete=all(r['state']=='verified' for r in inventory)
    state=dict(state='complete' if complete else 'incomplete',reused=49,verified_new=sum(r['state']=='verified' for r in inventory),
        required_new=49,summaries=summarize(rows) if complete else [],paired=paired(rows) if complete else [],
        manifest_sha256=sha(root/'manifest.json'))
    save(output/'summary.json',state);csv_write(output/'inventory.csv',inventory);csv_write(output/'verified_per_target.csv',rows)
    print(f"Verified {state['verified_new']}/49 new fits and 49/49 reused reference fits. State: {state['state']}.")
    if complete:print(json.dumps(dict(summaries=state['summaries'],paired=state['paired']),indent=2))
    return 0 if complete else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();raise SystemExit(aggregate(a.root))
