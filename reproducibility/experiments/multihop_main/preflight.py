"""Check splits, withheld-label masks, shared initialization and the forward path before any fit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from common import save,sha,verify
from protocol import VARIANT,REFERENCE_SHA256,MULTIHOP_SHA256,make_tasks,architecture,matched_model,smiles_mask

COUNTS={'external':((413,202,220,32),(615,0,220,32))}


def preflight(root,gpu=False):
    root=Path(root).resolve();verify(root);sys.path.insert(0,str(root/'code'))
    import torch
    from src.config import ModelConfig
    from src.data.dataset_smiles import FiLMDatasetWithSMILES
    from src.data.sample_splits import manifest_splits
    torch.set_num_threads(4)
    if gpu and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable.')
    device=torch.device('cuda' if gpu else 'cpu')
    withheld=json.loads((root/'inputs/external_withheld_nodes.json').read_text());tasks=json.loads((root/'tasks.json').read_text())
    if tasks!=make_tasks(withheld):raise ValueError('Task inventory mismatch.')
    dataset=FiLMDatasetWithSMILES(str(root/'inputs/camp_reanalysis.h5mu'),str(root/'inputs/graph.pt'),str(root/'inputs/gene_mapping.json'),device=device)
    frozen=json.loads((root/'inputs/splits.json').read_text())
    for split in sorted({t['split'] for t in tasks}):
        actual={str(p):manifest_splits(root/f'inputs/{split}_phase{p}.csv',dataset.mudata['rna'].obs,dataset.mudata['metabolomics'].obs) for p in [1,2]}
        if actual!=frozen[split]:raise ValueError('Sample partitions differ: '+split)
        for p in ['1','2']:
            fitted=set(actual[p]['train'])|set(actual[p]['val'])
            if fitted&set(actual[p]['holdout']):raise ValueError('Held-out samples are used for fitting: '+split)
        if actual['1']['holdout']!=actual['2']['holdout']:raise ValueError('Phases hold out different samples: '+split)
        if split in COUNTS:
            for p,expected in zip(['1','2'],COUNTS[split]):
                if tuple(len(actual[p][k]) for k in ['train','val','holdout','excluded'])!=expected:raise ValueError('Unexpected transfer counts.')
    folds=[set(frozen[f'fold{k}']['2']['holdout']) for k in range(5)]
    if sum(map(len,folds))!=len(set().union(*folds)) or len(set().union(*folds))!=len(dataset.mudata['rna'].obs):
        raise ValueError('Cross-validation folds do not partition the samples.')
    a=np.load(root/'inputs/assessment.npz',allow_pickle=False);measured=np.asarray(dataset.metabolomics_dense)
    np.testing.assert_array_equal(a['targets'],measured)
    # Withheld labels never reach the loss, whatever their values.
    for node in withheld:
        column=int(np.flatnonzero(a['nodes']==node).item());observed=np.flatnonzero(np.isfinite(a['targets'][:,column]))
        dataset.excluded_target_nodes=set(withheld)
        values=dataset.metabolomics_dense[int(observed[0])].copy();y,mask=dataset._targets_for_values(values)
        values[column]=123456.;y2,mask2=dataset._targets_for_values(values)
        if mask[node] or not torch.isnan(y[node]) or not torch.equal(mask,mask2) or not torch.allclose(y,y2,equal_nan=True):
            raise ValueError('Withheld labels affect training outcomes.')
    dataset.excluded_target_nodes=set()
    dimensions=dict(embedding_dim=dataset.embedding_dim,gene_dim=dataset.gene_dim,smiles_dim=dataset.smiles_dim)
    arch,physics=architecture(VARIANT)
    if any(physics[k] for k in ['lambda_balance','lambda_correlation','lambda_variance']):raise ValueError('The multi-hop model has no regularization terms.')
    cfg=ModelConfig(variant='enhanced',hidden_dim=128,num_layers=3,dropout=.2,enhanced_config=arch.to_dict())
    torch.manual_seed(42);model,record=matched_model(cfg,42,**dimensions)
    if (record['full_reference_parameter_sha256'],record['model_parameter_sha256'])!=(REFERENCE_SHA256,MULTIHOP_SHA256):
        raise ValueError('Initial weights differ from the multi-hop LOMO fits.')
    model=model.to(device);model.eval();sample=dataset[0].to(device)
    sample.y=torch.full_like(sample.y,float('nan'));sample.mask=torch.zeros_like(sample.mask)
    with torch.no_grad():
        first=model(sample,compute_physics=False)[0];second=model(sample,compute_physics=False)[0]
        np.testing.assert_allclose(first.cpu(),second.cpu(),rtol=1e-5,atol=1e-5)
    if not torch.isfinite(first).all():raise ValueError('Nonfinite forward pass.')
    out=root/'preflight';out.mkdir(exist_ok=True)
    save(out/('gpu.json' if gpu else 'cpu.json'),dict(state='passed',manifest_sha256=sha(root/'manifest.json'),
        torch_version=str(torch.__version__),device=str(device),withheld_checked=len(withheld),parameters=record['parameters'],
        mcr_hops=arch.to_dict()['mcr'].get('max_hops'),smiles_mask=smiles_mask(VARIANT)))
    print('Splits, withheld-label masks, initial weights and the forward path passed.',flush=True)
    if gpu:
        del model;torch.cuda.empty_cache()
        # One short two-phase path for a fold and for the withheld-label transfer fit, kept as smoke artifacts.
        for task in [tasks[0],tasks[-1]]:
            subprocess.run([sys.executable,str(root/'worker.py'),'--root',str(root),'--task',str(task['index']),'--smoke'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--gpu',action='store_true')
    a=p.parse_args();preflight(a.root,a.gpu)
