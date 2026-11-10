"""Check splits, target masks, reused fits, matched initialization and the forward path of each role before any fit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from common import save,sha,verify
from protocol import ROLES,REFERENCE_SHA256,MULTIHOP_SHA256,make_tasks,architecture,matched_model,smiles_mask

COUNTS={'lomo':((665,202,0,0),(867,0,0,0)),'sample':((276,202,137,252),(478,0,137,252))}


def preflight(root,gpu=False):
    root=Path(root).resolve();verify(root);sys.path.insert(0,str(root/'code'))
    import torch
    from src.config import ModelConfig
    from src.data.dataset_smiles import FiLMDatasetWithSMILES
    from src.data.sample_splits import manifest_splits
    from aggregate import reused_results
    torch.set_num_threads(4)
    if gpu and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable.')
    device=torch.device('cuda' if gpu else 'cpu')
    panel=json.loads((root/'inputs/panel.json').read_text());tasks=json.loads((root/'tasks.json').read_text())
    if tasks!=make_tasks(panel):raise ValueError('Task inventory mismatch.')
    reused=reused_results(root)
    dataset=FiLMDatasetWithSMILES(str(root/'inputs/camp_reanalysis.h5mu'),str(root/'inputs/graph.pt'),str(root/'inputs/gene_mapping.json'),device=device)
    frozen=json.loads((root/'inputs/splits.json').read_text())
    for kind,expected in COUNTS.items():
        actual={str(p):manifest_splits(root/f'inputs/{kind}_phase{p}.csv',dataset.mudata['rna'].obs,dataset.mudata['metabolomics'].obs) for p in [1,2]}
        if actual!=frozen[kind]:raise ValueError('Sample partitions differ: '+kind)
        for p,counts in zip(['1','2'],expected):
            if tuple(len(actual[p][k]) for k in ['train','val','holdout','excluded'])!=counts:raise ValueError('Unexpected sample counts: '+kind)
            if (set(actual[p]['train'])|set(actual[p]['val']))&set(actual[p]['holdout']):raise ValueError('Held-out samples are used for fitting.')
    a=np.load(root/'inputs/assessment.npz',allow_pickle=False);measured=np.asarray(dataset.metabolomics_dense)
    np.testing.assert_array_equal(a['targets'],measured)
    # Withheld target labels never reach the loss, whatever their values.
    for target in panel:
        column=list(a['features']).index(target['feature']);node=target['node']
        if int(a['nodes'][column])!=node:raise ValueError('Target assessment mapping differs.')
        observed=np.flatnonzero(np.isfinite(a['targets'][:,column]))
        if len(observed)!=target['n_observed']:raise ValueError('Target coverage differs.')
        dataset.excluded_target_nodes={node}
        values=dataset.metabolomics_dense[int(observed[0])].copy();y,mask=dataset._targets_for_values(values)
        values[column]=123456.;y2,mask2=dataset._targets_for_values(values)
        if mask[node] or not torch.isnan(y[node]) or not torch.equal(mask,mask2) or not torch.allclose(y,y2,equal_nan=True):
            raise ValueError('Withheld labels affect training outcomes.')
    dataset.excluded_target_nodes=set()
    dimensions=dict(embedding_dim=dataset.embedding_dim,gene_dim=dataset.gene_dim,smiles_dim=dataset.smiles_dim)
    reused_init={detail['initialization']['model_parameter_sha256'] for k,(d,detail) in reused.items() if '_relational_attention_' in k}
    checked=[]
    for role,variant in ROLES.items():
        arch,physics=architecture(variant)
        if any(physics.values()):raise ValueError('The main-model ablations have no regularization terms.')
        cfg=ModelConfig(variant='enhanced',hidden_dim=128,num_layers=3,dropout=.2,enhanced_config=arch.to_dict())
        torch.manual_seed(42);model,record=matched_model(cfg,42,**dimensions)
        if record['full_reference_parameter_sha256']!=REFERENCE_SHA256:raise ValueError('Reference initialization differs.')
        if role=='main' and record['model_parameter_sha256']!=MULTIHOP_SHA256:raise ValueError('Main-model initialization differs.')
        if role=='no_mcr' and {record['model_parameter_sha256']}!=reused_init:raise ValueError('No-MCR initialization differs from the reused fits.')
        model=model.to(device);model.eval();sample=dataset[0].to(device)
        sample.y=torch.full_like(sample.y,float('nan'));sample.mask=torch.zeros_like(sample.mask)
        with torch.no_grad():
            first=model(sample,compute_physics=False)[0];second=model(sample,compute_physics=False)[0]
            np.testing.assert_allclose(first.cpu(),second.cpu(),rtol=1e-5,atol=1e-5)
        if not torch.isfinite(first).all():raise ValueError('Nonfinite forward pass: '+role)
        settings=arch.to_dict()
        checked.append(dict(role=role,variant=variant,parameters=record['parameters'],mcr=settings['features']['metabolite_conditioned_reader'],
            mcr_hops=settings['mcr']['max_hops'],cross_modal_attention=settings['features']['cross_modal_attention'],smiles_mask=smiles_mask(variant)))
        del model
        if gpu:torch.cuda.empty_cache()
    out=root/'preflight';out.mkdir(exist_ok=True)
    save(out/('gpu.json' if gpu else 'cpu.json'),dict(state='passed',manifest_sha256=sha(root/'manifest.json'),
        torch_version=str(torch.__version__),device=str(device),targets_checked=len(panel),reused_verified=len(reused),roles=checked))
    print('Splits, target masks, reused fits, initial weights and forward paths passed.',flush=True)
    if gpu:
        # Short two-phase paths for a multi-hop LOMO fit without attention and a sample-holdout fit without MCR.
        for task in [next(t for t in tasks if t['kind']=='lomo' and t['role']=='no_attention'),
                     next(t for t in tasks if t['kind']=='sample' and t['role']=='no_mcr')]:
            subprocess.run([sys.executable,str(root/'worker.py'),'--root',str(root),'--task',str(task['index']),'--smoke'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--gpu',action='store_true')
    a=p.parse_args();preflight(a.root,a.gpu)
