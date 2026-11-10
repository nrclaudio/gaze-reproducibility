"""Check masks, shared configuration, reuse and every architecture's forward path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from common import save,sha,verify
from protocol import ORDER,make_tasks,architecture,matched_model,smiles_mask


def preflight(root,gpu=False):
    root=Path(root).resolve();verify(root);sys.path.insert(0,str(root/'code'))
    import torch
    from src.config import ModelConfig
    from src.data.dataset_smiles import FiLMDatasetWithSMILES
    from src.data.sample_splits import manifest_splits
    from worker import configuration
    from aggregate import reused_results
    torch.set_num_threads(4)
    if gpu and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable.')
    device=torch.device('cuda' if gpu else 'cpu')
    panel=json.loads((root/'inputs/panel.json').read_text());tasks=json.loads((root/'tasks.json').read_text())
    if tasks!=make_tasks(panel):raise ValueError('Task inventory mismatch.')
    reused,fingerprint=reused_results(root)
    dataset=FiLMDatasetWithSMILES(str(root/'inputs/camp_reanalysis.h5mu'),str(root/'inputs/graph.pt'),str(root/'inputs/gene_mapping.json'),device=device)
    actual={str(p):manifest_splits(root/f'inputs/lomo_phase{p}.csv',dataset.mudata['rna'].obs,dataset.mudata['metabolomics'].obs) for p in [1,2]}
    if actual!=json.loads((root/'inputs/splits.json').read_text())['lomo']:raise ValueError('Sample partitions differ.')
    if (len(actual['1']['train']),len(actual['1']['val']),len(actual['2']['train']))!=(665,202,867):raise ValueError('Unexpected LOMO sample counts.')
    a=np.load(root/'inputs/assessment.npz',allow_pickle=False)
    measured=np.asarray(dataset.metabolomics_dense)
    for target in panel:
        column=list(a['features']).index(target['feature']);node=target['node']
        if int(a['nodes'][column])!=node:raise ValueError('Target assessment mapping differs.')
        np.testing.assert_array_equal(a['targets'][:,column],measured[:,column])
        observed=np.flatnonzero(np.isfinite(a['targets'][:,column]))
        if len(observed)!=target['n_observed']:raise ValueError('Target coverage differs.')
        dataset.excluded_target_nodes={node}
        values=dataset.metabolomics_dense[int(observed[0])].copy()
        y,mask=dataset._targets_for_values(values)
        values[column]=123456.;y2,mask2=dataset._targets_for_values(values)
        if mask[node] or not torch.isnan(y[node]) or not torch.equal(mask,mask2) or not torch.allclose(y,y2,equal_nan=True):
            raise ValueError('Held labels affect training outcomes.')
    dimensions=dict(embedding_dim=dataset.embedding_dim,gene_dim=dataset.gene_dim,smiles_dim=dataset.smiles_dim)
    checked=[]
    for variant in ORDER:
        arch,_=architecture(variant);cfg=ModelConfig(variant='enhanced',hidden_dim=128,num_layers=3,dropout=.2,enhanced_config=arch.to_dict())
        torch.manual_seed(42);model,record=matched_model(cfg,42,**dimensions)
        if record['full_reference_parameter_sha256']!=fingerprint:raise ValueError('Initialization differs from reused full models.')
        model=model.to(device);model.eval();sample=dataset[0].to(device)
        sample.y=torch.full_like(sample.y,float('nan'));sample.mask=torch.zeros_like(sample.mask)
        with torch.no_grad():
            first=model(sample,compute_physics=False)[0]
            second=model(sample,compute_physics=False)[0]
            np.testing.assert_allclose(first.cpu(),second.cpu(),rtol=1e-5,atol=1e-5)
        if not torch.isfinite(first).all():raise ValueError('Nonfinite forward pass: '+variant)
        checked.append(dict(variant=variant,parameters=record['parameters'],mcr=arch.use_mcr,
            layer_type=arch.layer_type,smiles_mask=smiles_mask(variant)))
        del model
        if gpu:torch.cuda.empty_cache()
    out=root/'preflight';out.mkdir(exist_ok=True)
    save(out/('gpu.json' if gpu else 'cpu.json'),dict(state='passed',manifest_sha256=sha(root/'manifest.json'),
        torch_version=str(torch.__version__),device=str(device),targets_checked=49,architectures=checked))
    print('All 49 target masks, reusable controls, and 10 architecture forward paths passed.',flush=True)
    if gpu:
        # Real two-phase training paths, including the directional baseline and
        # the most complex architecture; these remain separate smoke artifacts.
        for variant in ['baseline_legacy','relational_full_plus']:
            task=next(t for t in tasks if t['variant']==variant)
            subprocess.run([sys.executable,str(root/'worker.py'),'--root',str(root),'--task',str(task['index']),'--smoke'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--gpu',action='store_true')
    a=p.parse_args();preflight(a.root,a.gpu)
