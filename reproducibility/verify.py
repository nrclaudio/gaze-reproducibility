"""Verify released files and recompute manuscript results; optional CPU checkpoint replay."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
ROOT=Path(__file__).resolve().parent
EXP=ROOT/'experiments';DATA=ROOT/'manuscript_data'

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def correlation(y,p,minimum=3):
 keep=np.isfinite(y);y=y[keep];p=p[keep]
 assert np.isfinite(p).all()
 if len(y)<minimum or np.ptp(y)==0:return float('nan')
 return 0.0 if np.ptp(p)==0 else float(spearmanr(y,p).statistic)

def pooled(z):
 """Spearman correlation and R2 of one held-out metabolite over all samples with a measurement."""
 y=z['targets'][:,0];p=z['predictions'][:,0];keep=np.isfinite(y)
 return correlation(y,p),float(r2_score(y[keep],p[keep]))

def verify_files():
 manifest=json.loads((ROOT/'release_manifest.json').read_text())
 for name,expected in manifest['files'].items():
  p=ROOT/name
  if not p.is_file() or sha(p)!=expected:raise ValueError('Release file differs: '+name)
 for folder in EXP.iterdir():
  for name,expected in json.loads((folder/'manifest.json').read_text())['files'].items():
   assert sha(folder/name)==expected,(folder,name)
 return len(manifest['files'])

def load(out):
 """Predictions of one completed fit, checked against its status record (weights are not released)."""
 status=json.loads((out/'status.json').read_text());assert status['state']=='complete' and not status.get('smoke'),out
 for name,expected in status['artifacts'].items():
  if name.endswith('.pt') and not (out/name).exists():continue
  assert sha(out/name)==expected,(out,name)
 z=dict(np.load(out/'predictions.npz'))
 assert str(z['checkpoint_sha256'])==status['artifacts']['phase2/best_model.pt']
 return z

def regularized():
 """GAZE with biochemical regularization: LOMO, penalty ablations, UnitedMet pairing and RC18/RC20 transfer."""
 table=pd.read_csv(DATA/'lomo49_regularized.csv');rows=[];fits=0;ablation=[];datasets={}
 for folder in ['lomo36','lomo10','lomo3']:
  root=EXP/folder
  for task in json.loads((root/'tasks.json').read_text()):
   z=load(root/'results'/task['id']);fits+=1
   if task['kind']=='lomo' and task['variant']=='full' and task['seed']==42:datasets[task['id']]=z
   if folder=='lomo36':ablation.append(dict(**task,correlations=[correlation(z['targets'][:,j],z['predictions'][:,j],minimum=10) for j in range(z['targets'].shape[1])]))
 for row in table.itertuples():
  rho,r2=pooled(datasets[row.task_id]);assert np.isclose(rho,row.pooled_spearman,atol=1e-10) and np.isclose(r2,row.pooled_r2,atol=1e-5)
  rows.append((rho,r2))
 assert fits==170 and len(rows)==49
 source=pd.read_csv(DATA/'ablation_seed_metrics.csv').query("reference=='GAZE with biochemical regularization'")
 panel=set(t['node'] for t in json.loads((EXP/'lomo36/research_protocol.json').read_text())['lomo_ablation_targets'][:5])
 for row in source.itertuples():
  values=[v for t in ablation if t['kind']==row.kind and t['variant']==row.variant and t['seed']==row.seed and (row.kind=='sample' or t['node'] in panel) for v in t['correlations'] if np.isfinite(v)]
  assert len(values)==row.targets and np.isclose(np.median(values),row.median_pooled_spearman,atol=1e-10),row
 um=unitedmet({row.node:datasets[row.task_id] for row in table.itertuples()},table)
 return dict(verified_gaze_fits=fits,lomo_targets=len(rows),lomo_median_spearman=float(np.median(np.array(rows)[:,0])),
             lomo_median_r2=float(np.median(np.array(rows)[:,1])),lomo_positive_r2=int((np.array(rows)[:,1]>0).sum()),
             penalty_ablation_seed_summaries=len(source),**um,external_median_spearman=external(ROOT/'external/regularized/runs'))

def unitedmet(datasets,table):
 um=np.load(EXP/'unitedmet49/review/predictions.npz');values=[];higher=0
 for row in table.itertuples():
  z=datasets[row.node];j=np.flatnonzero(um['nodes']==row.node).item()
  assert np.array_equal(um['sample_ids'],z['sample_ids'])
  rho=correlation(z['targets'][:,0],um['predictions'][:,j]);values.append(rho);higher+=row.pooled_spearman>rho
 return dict(unitedmet_median_spearman=float(np.median(values)),gaze_higher_than_unitedmet=int(higher))

def external(runs):
 result={}
 for mode in ['cohort','cohort_plus_targets']:
  run=runs/mode;z=np.load(run/'evaluation_primary/predictions.npz');meta=pd.read_csv(run/'evaluation_primary/samples.csv')
  nodes=json.loads((ROOT/'external/artifacts/heldout_target_nodes.json').read_text()) if mode=='cohort_plus_targets' else z['node_indices']
  cols=np.flatnonzero(np.isin(z['node_indices'],nodes))
  for cohort in ['RC18','RC20']:
   ix=np.flatnonzero(meta.holdout_cohort.eq(cohort));v=[correlation(z['targets'][ix,j],z['predictions'][ix,j]) for j in cols]
   result[mode+'/'+cohort]=float(np.nanmedian(v))
 return result

def architecture():
 """Table 2: ten configurations of the architecture comparison plus regularization with the multi-hop readout."""
 summary=pd.read_csv(DATA/'architecture49_summary.csv');scores={};fits=0;datasets={}
 for name in ['architecture49','multihop_regularized']:
  root=EXP/name
  for task in json.loads((root/'tasks.json').read_text()):
   z=load(root/'results'/task['id']);fits+=1;scores.setdefault(task['variant'],{})[task['node']]=pooled(z)
   if task['variant']=='relational_mcr_multihop':datasets[task['node']]=z
  for out in sorted((root/'reused').iterdir()):
   if out.is_dir():
    z=load(out);node=int(z['nodes'][0]);variant='relational_full' if name=='architecture49' else None
    if variant:scores.setdefault(variant,{})[node]=pooled(z)
 assert fits==490
 def stats(variant):
  v=np.array(list(scores[variant].values()));assert len(v)==49
  return dict(median_r2=float(np.median(v[:,1])),percent_positive_r2=100*float((v[:,1]>0).mean()),r2_above_half=int((v[:,1]>.5).sum()),
              max_r2=float(v[:,1].max()),median_spearman=float(np.median(v[:,0])))
 for row in summary.itertuples():
  for key,value in stats(row.variant).items():assert np.isclose(value,getattr(row,key),atol=1e-6),(row.variant,key)
 gate=pd.read_csv(DATA/'multihop_regularized49_per_target.csv')
 for row in gate.itertuples():assert np.isclose(scores['relational_full_multihop'][row.node][1],row.r2,atol=1e-5)
 # The main model: GAZE with the multi-hop readout.
 table=pd.read_csv(DATA/'lomo49.csv');rows=[]
 for row in table.itertuples():
  rho,r2=scores['relational_mcr_multihop'][row.node];assert np.isclose(rho,row.pooled_spearman,atol=1e-10) and np.isclose(r2,row.pooled_r2,atol=1e-5)
  rows.append((rho,r2))
 rows=np.array(rows)
 return dict(table2_fits=fits,table2_configurations=len(summary)+1,regularization_with_multihop=stats('relational_full_multihop'),
             main_model=dict(lomo_targets=len(rows),lomo_median_spearman=float(np.median(rows[:,0])),lomo_median_r2=float(np.median(rows[:,1])),
                             lomo_positive_r2=int((rows[:,1]>0).sum()),**unitedmet(datasets,table)))

def ablations():
 """MCR and attention removed from the main model: 44 new fits and 10 seed-42 LOMO fits reused from the architecture comparison."""
 root=EXP/'multihop_ablation';tasks=json.loads((root/'tasks.json').read_text());fits=[]
 for task in tasks:fits.append((task,load(root/'results'/task['id'])))
 for out in sorted((root/'reused').iterdir()):
  if out.is_dir():
   z=load(out);status=json.loads((out/'status.json').read_text());fits.append((dict(status['task'],role=dict(relational_mcr_multihop='main',relational_attention='no_mcr')[status['task']['variant']]),z))
 assert len(fits)==54
 source=pd.read_csv(DATA/'ablation_seed_metrics.csv').query("reference=='GAZE with the multi-hop readout'")
 for row in source.itertuples():
  values=[correlation(z['targets'][:,j],z['predictions'][:,j],minimum=10) for t,z in fits if t['kind']==row.kind and t['role']==row.variant and t['seed']==row.seed for j in range(z['targets'].shape[1])]
  values=[v for v in values if np.isfinite(v)]
  assert len(values)==row.targets and np.isclose(np.median(values),row.median_pooled_spearman,atol=1e-10),row
 effects={}
 for (kind,role),group in source.groupby(['kind','variant']):
  if role!='main':
   main=source[(source.kind==kind)&(source.variant=='main')].set_index('seed').median_pooled_spearman
   effects[f'{kind}/{role}']=float((group.set_index('seed').median_pooled_spearman-main).mean())
 return dict(main_model_ablation_fits=len(fits),main_model_ablation_seed_summaries=len(source),mean_ablation_effects=effects)

def pathways():
 """Five-fold cross-validation of the main model: every sample predicted once; per-metabolite and pathway scores."""
 root=EXP/'multihop_main';every=json.loads((root/'tasks.json').read_text());tasks=[t for t in every if t['kind']=='cv']
 for task in every:load(root/'results'/task['id'])  # The two transfer fits are replayed from external/runs.
 oof=np.load(root/'summary/out_of_fold_predictions.npz');prediction=np.full(oof['predictions'].shape,np.nan);seen=np.zeros(len(prediction),int)
 for task in tasks:
  z=load(root/'results'/task['id']);prediction[z['indices']]=z['predictions'];seen[z['indices']]+=1
 assert len(tasks)==5 and (seen==1).all() and np.array_equal(prediction,oof['predictions'])
 scores=pd.read_csv(DATA/'biology_per_metabolite.csv');scored=scores[scores.scorable]
 for row in scored.itertuples():
  j=np.flatnonzero(oof['nodes']==row.node).item();assert np.isclose(correlation(oof['targets'][:,j],prediction[:,j],minimum=10),row.spearman,atol=1e-10)
 pathways=pd.read_csv(DATA/'biology_pathway_summary.csv').query('eligible')
 return dict(cross_validation_samples=int(seen.sum()),scored_metabolites=len(scored),eligible_pathways=len(pathways),
             pathway_mean_spearman_range=[float(pathways.mean_spearman.min()),float(pathways.mean_spearman.max())])

def same(frame,saved,name):
 """A recomputed table equals the released one: same rows and columns, numbers to 1e-12."""
 assert list(frame.columns)==list(saved.columns) and len(frame)==len(saved),name
 for c in frame.columns:
  if pd.api.types.is_numeric_dtype(saved[c]) and not pd.api.types.is_bool_dtype(saved[c]):
   assert np.allclose(frame[c].to_numpy(float),saved[c].to_numpy(float),atol=1e-12,equal_nan=True),(name,c)
  else:assert (frame[c].astype(str).to_numpy()==saved[c].astype(str).to_numpy()).all(),(name,c)

def enzyme_pairs():
 """Direct enzyme-metabolite pairs from the main model's five-fold predictions (Section 3.2, Figure 2B-D)."""
 sys.path.insert(0,str(ROOT))
 try:
  import enzyme_pairs as E
  tables=E.compute()
 finally:sys.path.remove(str(ROOT))
 for name,frame in tables.items():same(frame,pd.read_csv(DATA/name),name)
 pairs=tables['biology_enzyme_metabolite_pairs.csv'];m=tables['biology_metabolite_gene_links.csv'].set_index('feature')
 m['accuracy']=pd.read_csv(DATA/'biology_per_metabolite.csv').set_index('feature').spearman.reindex(m.index)
 weaker=m.median_predicted_rho.abs()<m.median_measured_rho.abs()
 count=lambda mask:[int(weaker[mask].sum()),int(mask.sum())]
 eligible=pd.read_csv(DATA/'biology_pathway_summary.csv').query('eligible')[['pathway']]
 links=eligible.merge(tables['biology_pathway_gene_links.csv'],on='pathway')
 named=pairs[pairs.named_example].set_index('gene')
 return dict(enzyme_metabolite_pairs=len(pairs),predicted_stronger=int(pairs.predicted_stronger.sum()),
             across_pairs_spearman=float(spearmanr(pairs.expression_measured_rho,pairs.expression_predicted_rho).statistic),
             metabolites_with_pairs=len(m),weaker_in_predictions=int(weaker.sum()),
             weaker_poorly_predicted=count(m.accuracy<=.2),weaker_measured_in_at_most_two_studies=count(m.studies<=2),
             pathways_median_difference_below_0_1=[int((links.median_difference.abs()<.1).sum()),len(links)],
             named_pairs={g:[round(float(r.expression_measured_rho),3),round(float(r.expression_predicted_rho),3)] for g,r in named.iterrows()})

def riptide():
 """RIPTiDe flux activity over the 1,314 matched reactions (Section 3.6), from the released flux profiles."""
 z=np.load(DATA/'riptide_matched_flux.npz');flux=z['flux'].copy();flux[np.abs(flux)<1e-6]=0;active=(flux!=0).sum(1)
 record=dict(samples=len(flux),matched_reactions=flux.shape[1],active_per_sample_median=int(np.median(active)),
             active_per_sample_min=int(active.min()),active_per_sample_max=int(active.max()),
             zero_in_all_samples=int((flux==0).all(0).sum()),
             scored_per_fold=[int(((flux[z['fold']==k]!=0).any(0)).sum()) for k in range(5)],scored_reactions=int((flux!=0).any(0).sum()))
 saved=json.loads((DATA/'riptide_activity.json').read_text())
 assert all(saved[k]==v for k,v in record.items()),record
 return record

def replay(model):
 """Rerun the two external-validation checkpoints of one model on CPU for three samples per cohort."""
 import torch
 code=EXP/'multihop_main/code' if model=='main' else ROOT/'external/regularized/code'
 runs=ROOT/'external/runs' if model=='main' else ROOT/'external/regularized/runs'
 for name in [m for m in sys.modules if m=='src' or m.startswith('src.')]:del sys.modules[name]
 sys.path.insert(0,str(code))
 try:
  from src.config import ExperimentConfig
  from src.data.dataset_smiles import FiLMDatasetWithSMILES
  from src.models.factory import create_model
  torch.set_num_threads(2);art=ROOT/'external/artifacts'
  data=FiLMDatasetWithSMILES(str(art/'camp_reanalysis.h5mu'),str(art/'graph.pt'),str(art/'gene_mapping.json'),device=torch.device('cpu'))
  ids=pd.Index(data.mudata['rna'].obs.original_index.astype(str));checks=[]
  for mode in ['cohort','cohort_plus_targets']:
   run=runs/mode;cfg=ExperimentConfig.from_dict(json.loads((run/'phase2/experiment_config.json').read_text()))
   model_=create_model(cfg.model,embedding_dim=data.embedding_dim,gene_dim=data.gene_dim,smiles_dim=data.smiles_dim)
   model_.load_state_dict(torch.load(run/'phase2/best_model.pt',map_location='cpu',weights_only=True),strict=True);model_.eval()
   saved=np.load(run/'evaluation_primary/predictions.npz');meta=pd.read_csv(run/'evaluation_primary/samples.csv',dtype=str,keep_default_na=False)
   for cohort in ['RC18','RC20']:
    ix=np.flatnonzero(meta.holdout_cohort.eq(cohort))
    for pos in ix[[0,len(ix)//2,-1]]:
     sample=data[ids.get_loc(meta.rna_original_id.iloc[pos])];sample.y[:]=float('nan');sample.mask[:]=False
     with torch.no_grad():actual=model_(sample,compute_physics=False)[0].reshape(-1)[saved['node_indices']].numpy()
     expected=saved['predictions'][pos];assert np.allclose(actual,expected,rtol=1e-4,atol=1e-3),(model,mode,cohort,pos)
     checks.append(float(np.max(np.abs(actual-expected))))
 finally:
  sys.path.remove(str(code))
 return dict(checkpoint_files=2,samples_replayed=len(checks),max_abs_difference=max(checks),rtol=1e-4,atol=1e-3,targets_hidden_during_inference=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--replay',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
 report=dict(files_verified=verify_files(),**architecture(),**ablations(),**pathways(),
             enzyme_pairs=enzyme_pairs(),riptide_activity=riptide(),
             main_model_external_median_spearman=external(ROOT/'external/runs'),regularized_model=regularized())
 if a.replay:report['checkpoint_replay']=dict(main_model=replay('main'),regularized_model=replay('regularized'))
 print(json.dumps(report,indent=2))
 if a.output:a.output.write_text(json.dumps(report,indent=2)+'\n')
