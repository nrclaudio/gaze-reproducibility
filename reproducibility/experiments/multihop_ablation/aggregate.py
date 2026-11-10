"""Verify the 44 new and 10 reused fits, then summarize each ablation as in the earlier reviewer ablation tables."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from common import save,sha,verify
from protocol import ROLES,SEEDS,REFERENCE_SHA256,MULTIHOP_SHA256,all_tasks,make_tasks
from reporting_stats import metrics_rows


def read(path):return json.loads(Path(path).read_text())


def csv_write(path,rows):
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)


def reused_results(root):
    """Seed-42 architecture-run fits: recorded files, configuration under this protocol, splits and predictions."""
    from worker import configuration,prediction_layout
    records=read(root/'reused/verification.json');panel=read(root/'inputs/panel.json')
    expected={t['id']:t for t in all_tasks(panel) if t['reused']}
    if records['state']!='verified' or records['count']!=10 or len(expected)!=10:raise ValueError('Incomplete reused fits.')
    results={}
    for record in records['records']:
        task=expected[record['task']['id']];output=root/'reused'/task['id']
        if {k:record['task'][k] for k in ['kind','variant','seed','node','feature']}!={k:task[k] for k in ['kind','variant','seed','node','feature']}:
            raise ValueError('Reused task differs: '+task['id'])
        for name,digest in record['files'].items():
            if sha(output/name)!=digest:raise ValueError('Reused artifact differs: '+str(output/name))
        status=read(output/'status.json');detail=record['verified_detail']
        if status['state']!='complete' or status['smoke'] or sha(output/'status.json')!=record['status_sha256']:raise ValueError('Reused status differs.')
        for phase in [1,2]:
            saved=read(output/f'phase{phase}/experiment_config.json')
            wanted=configuration(root,task,phase,output/f'phase{phase}',epochs=300 if phase==1 else detail['selected_epoch']).to_dict()
            saved['training']['save_dir']=wanted['training']['save_dir']
            for key in ['mudata_path','graph_path','gene_mapping_path','split_manifest_path']:saved['data'][key]=wanted['data'][key]
            if saved!=wanted:raise ValueError('Reused fit differs from this protocol: '+task['id'])
            if read(output/f'phase{phase}/sample_indices.json')!=read(root/'inputs/splits.json')['lomo'][str(phase)]:
                raise ValueError('Reused fitting samples differ.')
        data=dict(np.load(output/'predictions.npz',allow_pickle=False))
        for key,value in prediction_layout(root,task).items():np.testing.assert_array_equal(data[key],value)
        if str(data['checkpoint_sha256'])!=status['artifacts']['phase2/best_model.pt']:raise ValueError('Reused prediction/checkpoint mismatch.')
        results[task['id']]=(data,detail)
    return results


def summarize(per_target,parameters):
    """Median pooled Spearman per role and seed on a common panel; ablation minus main model per seed."""
    seeds=[];ablations=[]
    for kind in ['lomo','sample']:
        values={}
        panel=None
        for role in ROLES:
            for seed in SEEDS:
                rows=[r for r in per_target if r['kind']==kind and r['role']==role and r['seed']==seed and r['group']=='__pooled_secondary__' and r['scorable']]
                nodes=sorted(r['node'] for r in rows)
                if panel is None:panel=nodes
                if nodes!=panel or len(set(nodes))!=len(nodes):raise ValueError('Unpaired target panel: '+kind)
                values[role,seed]=float(np.median([r['spearman'] for r in rows]))
                seeds.append(dict(kind=kind,role=role,seed=seed,targets=len(nodes),median_pooled_spearman=values[role,seed]))
        for role in ROLES:
            effects=[values[role,s]-values['main',s] for s in SEEDS]
            ablations.append(dict(kind=kind,role=role,variant=ROLES[role],scorable_targets=len(panel),
                median_pooled_spearman_by_seed=[values[role,s] for s in SEEDS],mean_pooled_spearman=float(np.mean([values[role,s] for s in SEEDS])),
                seed_effects=None if role=='main' else effects,mean_effect=None if role=='main' else float(np.mean(effects)),
                parameters=parameters[kind,role]))
    return seeds,ablations


def aggregate(root):
    root=Path(root).resolve();verify(root);sys.path.insert(0,str(root/'code'))
    from task_verifier import verify_task
    panel=read(root/'inputs/panel.json');tasks=read(root/'tasks.json')
    if tasks!=make_tasks(panel):raise ValueError('Task declarations changed.')
    out=root/'summary';out.mkdir(exist_ok=True)
    results={k:(d,detail,True) for k,(d,detail) in reused_results(root).items()};inventory=[]
    for task in tasks:
        row=dict(task_id=task['id'],kind=task['kind'],role=task['role'],seed=task['seed'],state='missing')
        if (root/'results'/task['id']/'status.json').exists():
            try:
                data,detail=verify_task(root,task);results[task['id']]=(data,detail,False)
                row.update(state='verified',selected_epoch=detail['selected_epoch'],hours=detail['elapsed_seconds']/3600)
            except (OSError,KeyError,ValueError,TypeError,AssertionError) as exc:row.update(state='unverified',reason=str(exc))
        inventory.append(row)
    csv_write(out/'inventory.csv',inventory)
    # Within each seed every fit starts from the same reference parameters; seed 42 matches all earlier runs.
    declared=all_tasks(panel);fingerprints={}
    for task in declared:
        if task['id'] in results:
            init=results[task['id']][1]['initialization'];fingerprints.setdefault(task['seed'],set()).add(init['full_reference_parameter_sha256'])
            if task['role']=='main' and task['seed']==42 and init['model_parameter_sha256']!=MULTIHOP_SHA256:raise ValueError('Main-model initialization differs.')
    if any(len(v)!=1 for v in fingerprints.values()) or fingerprints.get(42,{REFERENCE_SHA256})!={REFERENCE_SHA256}:
        raise ValueError('Reference initialization differs across matched fits.')
    complete=all(t['id'] in results for t in declared)
    state=dict(state='complete' if complete else 'incomplete',verified_new=sum(r['state']=='verified' for r in inventory),required_new=len(tasks),
               reused=10,manifest_sha256=sha(root/'manifest.json'))
    if complete:
        per_target=[];parameters={}
        for task in declared:
            data,detail,reused=results[task['id']]
            parameters[task['kind'],task['role']]=detail['parameters']
            for metric in metrics_rows(data,data['predictions']):
                per_target.append(dict(task_id=task['id'],kind=task['kind'],role=task['role'],variant=task['variant'],seed=task['seed'],
                                       source='reused' if reused else 'new',**metric))
        csv_write(out/'per_target_metrics.csv',per_target)
        seeds,ablations=summarize(per_target,parameters)
        csv_write(out/'seed_summary.csv',seeds);save(out/'ablations.json',ablations)
        state['ablations']=[{k:a[k] for k in ['kind','role','median_pooled_spearman_by_seed','mean_effect','parameters']} for a in ablations]
    save(out/'summary.json',state)
    print(f"Verified {state['verified_new']}/{len(tasks)} new fits and 10 reused fits. State: {state['state']}.")
    for row in state.get('ablations',[]):print(json.dumps(row))
    return 0 if complete else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args()
    raise SystemExit(aggregate(a.root))
