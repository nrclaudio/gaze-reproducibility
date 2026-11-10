"""Verify every architecture/target cell before generating replacement artwork."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from common import save,sha,verify
from protocol import ORDER,FIGURE,LABELS,make_tasks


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
    for variant in ORDER:
        selected=[r for r in rows if r['variant']==variant]
        if len(selected)!=49:raise ValueError('All 49 targets are required for every summary.')
        r2=np.asarray([r['r2'] for r in selected])
        result.append(dict(variant=variant,label=LABELS[variant],targets=49,median_r2=float(np.median(r2)),
            percent_positive_r2=float(100*np.mean(r2>0)),r2_above_half=int(np.sum(r2>.5)),max_r2=float(np.max(r2)),
            median_spearman=float(np.median([r['spearman'] for r in selected]))))
    return result


def render(rows,summary,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(exist_ok=True)
    by={(r['variant'],r['node']):r for r in rows}
    baseline=[r for r in rows if r['variant']=='baseline_legacy']
    nodes=[r['node'] for r in sorted(baseline,key=lambda r:(-r['r2'],r['historical_fold']))]
    styles=[('#999999','--',1.8),('#7fb3d8','-',1.5),('#2171b5','-',2.2),('#08306b','-',2.2)]
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(49)
    for variant,(color,style,width) in zip(FIGURE,styles):
        values=np.clip([by[variant,n]['r2'] for n in nodes],-1.5,None)
        if variant=='baseline_legacy':ax.fill_between(x,values,color=color,alpha=.10)
        ax.plot(x,values,label=LABELS[variant],color=color,linestyle=style,linewidth=width,alpha=.85)
    ax.axhline(0,color='black',linewidth=.8);ax.set_ylabel('R² (clipped at −1.5)',fontsize=11)
    ax.set_xlabel('Metabolites (sorted by baseline difficulty)',fontsize=11);ax.set_title('LOMO Performance Cascade',fontsize=13,fontweight='bold')
    ax.set_ylim(-1.6,1.05);ax.legend(loc='lower left',fontsize=10,framealpha=.9);ax.grid(True,alpha=.2)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);fig.tight_layout()
    for suffix in ['pdf','png']:fig.savefig(output/('lomo_cascade_clean.'+suffix),dpi=300,bbox_inches='tight')
    plt.close(fig)
    ordered=sorted(summary,key=lambda r:r['median_r2'],reverse=True)
    fig,ax=plt.subplots(figsize=(8,5.5));y=np.arange(len(ordered))[::-1]
    medians=[r['median_r2'] for r in ordered]
    ax.barh(y,medians,color='#7fb3d8',edgecolor='black',linewidth=.5,height=.7)
    left=min(-.95,min(medians)-.12);right=max(.12,max(medians)+.22)
    for position,row in zip(y,ordered):
        value=row['median_r2']
        ax.annotate(f"{value:.2f}",(value,position),xytext=(-4 if value<0 else 4,0),
                    textcoords='offset points',va='center',ha='right' if value<0 else 'left',fontsize=8,fontweight='bold')
        ax.text(right-.01*(right-left),position,f"{row['percent_positive_r2']:.1f}% pos.",
                va='center',ha='right',fontsize=7.5,color='#333333')
    ax.set_yticks(y);ax.set_yticklabels([r['label'] for r in ordered],fontsize=9)
    ax.axvline(0,color='black',linewidth=.8);ax.set_xlabel('LOMO Median R²',fontsize=11)
    ax.set_title('Zero-Shot Performance: Architectural Waterfall',fontsize=12,fontweight='bold')
    ax.set_xlim(left,right);ax.grid(axis='x',alpha=.25)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);fig.tight_layout()
    for suffix in ['pdf','png']:fig.savefig(output/('lomo_waterfall.'+suffix),dpi=300,bbox_inches='tight')
    plt.close(fig)
    caption=('LOMO architecture comparison across ten configurations and 49 metabolites. All configurations use the same observed CAMP outcomes, graph, sample splits and seed 42. '
        'Validation MSE on other metabolites selects training duration; a fresh model is then fitted on all 867 samples with the target labels still excluded. '
        'R² and Spearman correlation are calculated per target using its observed measurements. The bipartite core has MCR disabled. '
        'Architecture recipes retain their declared structural losses and SMILES-mask probabilities; separate component ablations isolate individual removals.')
    lines=[r'\begin{table}[!htbp]',r'\centering',r'\caption{'+caption.replace('R²',r'R$^2$')+r'}',
        r'\label{tab:lomo}',r'\small',r'\begin{tabular}{@{}lcccc@{}}',r'\toprule',
        r'Configuration & Median R$^2$ & \% R$^2 > 0$ & \# R$^2 > 0.5$ & Max R$^2$ \\',r'\midrule']
    groups={0:'Cumulative build-up',4:'Component configurations',6:'GAZE variants',8:'Biochemical regularization'}
    columns=['median_r2','percent_positive_r2','r2_above_half','max_r2']
    best={key:max(r[key] for r in summary) for key in columns}
    for index,row in enumerate(summary):
        if index in groups:
            if index:lines.append(r'\midrule')
            lines.append(r'\multicolumn{5}{l}{\textit{'+groups[index]+r'}} \\')
        values=[f"{row['median_r2']:.2f}",f"{row['percent_positive_r2']:.1f}",str(row['r2_above_half']),f"{row['max_r2']:.2f}"]
        values=[r'\textbf{'+value+'}' if row[key]==best[key] else value for key,value in zip(columns,values)]
        lines.append(row['label']+' & '+' & '.join(values)+' '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (output/'table_lomo.tex').write_text('\n'.join(lines)+'\n')
    (output/'captions.txt').write_text('Figure 2. '+caption+' Four curves retain the original colors and linear y-axis; values below -1.5 are clipped for display only. Targets are ordered by baseline R².\n\nSupplementary architecture waterfall. Median R² across the same 49 targets for all ten configurations; labels give the percentage with positive R².\n')
    csv_write(output/'table2.csv',summary);csv_write(output/'architecture49_per_target.csv',rows)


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
    summaries=summarize(rows) if complete else []
    state=dict(state='complete' if complete else 'incomplete',reused=49,verified_new=sum(r['state']=='verified' for r in inventory),
        required_new=441,required_total=490,summaries=summaries,manifest_sha256=sha(root/'manifest.json'))
    save(output/'summary.json',state);csv_write(output/'inventory.csv',inventory);csv_write(output/'verified_per_target.csv',rows)
    if complete:render(rows,summaries,root/'manuscript_update')
    print(f"Verified {state['verified_new']}/441 new fits and 49/49 reused fits. State: {state['state']}.")
    if complete:print('Replacement Figure 2, Table 2 and supplementary architecture plot are in manuscript_update/. Manuscript integration follows review of these verified outputs.')
    else:print('No replacement figures or table generated; incomplete configurations are not compared on reduced target panels.')
    return 0 if complete else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();raise SystemExit(aggregate(a.root))
