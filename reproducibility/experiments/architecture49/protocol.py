"""Ten fixed architecture recipes; one common two-phase LOMO procedure."""
import copy
import hashlib
import json
from pathlib import Path

DEFINITIONS = json.loads((Path(__file__).parent/'architecture_definitions.json').read_text())
ORDER = ('baseline_legacy','relational_core','relational_residuals','relational_mcr',
         'relational_attention','relational_core_gpe','relational_mcr_multihop',
         'relational_mcr_multihop_gpe','relational_full','relational_full_plus')
FIGURE = ('baseline_legacy','relational_core','relational_mcr','relational_full')
NEW_ORDER = tuple(v for v in FIGURE if v!='relational_full') + tuple(v for v in ORDER if v not in FIGURE)
LABELS = dict(baseline_legacy='Homogeneous GATv2', relational_core='Bipartite message passing',
    relational_residuals='+ residual connections', relational_mcr='GAZE',
    relational_attention='Cross-modal attention without MCR', relational_core_gpe='Bipartite GNN + GPE (no MCR)',
    relational_mcr_multihop='GAZE + multi-hop readout', relational_mcr_multihop_gpe='GAZE + multi-hop readout + GPE',
    relational_full='GAZE + biochemical regularization', relational_full_plus='GAZE + regularization + multi-hop + GPE')


def architecture(variant):
    from src.models.components import EnhancedModelConfig
    spec=DEFINITIONS[variant]
    arch=EnhancedModelConfig.original_model_config() if spec['config_method']=='original_model_config' else EnhancedModelConfig.with_features(spec['config_arg'])
    for name,value in spec.get('custom_settings',{}).items():
        if not hasattr(arch,name): raise ValueError('Unknown architecture setting: '+name)
        setattr(arch,name,value)
    # The original runner passed use_directional=True. The current factory
    # reads the layer type instead; encode the same baseline convolution here.
    if variant=='baseline_legacy':arch.layer_type='Directional'
    full=variant in ('relational_full','relational_full_plus')
    physics=dict(lambda_balance=.5 if full else 0.,lambda_correlation=.1 if full else 0.,
                 lambda_variance=1. if full else 0.,lambda_kl=0.)
    return arch,physics


def smiles_mask(variant):
    return DEFINITIONS[variant].get('training_settings',{}).get('mask_target_smiles',0.)


def digest_parameters(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def matched_model(config,seed,**dimensions):
    import torch
    from src.models.factory import create_model
    full=copy.deepcopy(config);full.enhanced_config=architecture('relational_full')[0].to_dict()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);reference=create_model(full,**dimensions)
    model=create_model(config,**dimensions)
    reference_state=reference.state_dict();state=model.state_dict()
    matching={k:reference_state[k] for k in state if k in reference_state and state[k].shape==reference_state[k].shape}
    state.update(matching);model.load_state_dict(state,strict=True)
    return model,dict(full_reference_parameter_sha256=digest_parameters(reference),model_parameter_sha256=digest_parameters(model),
        shared_state_entries=len(matching),parameters=sum(p.numel() for p in model.parameters()))


def make_tasks(panel):
    if len(panel)!=49 or len({t['node'] for t in panel})!=49: raise ValueError('Expected 49 unique fixed targets.')
    tasks=[]
    for variant in NEW_ORDER:
        for target in sorted(panel,key=lambda p:p['historical_fold']):
            tasks.append(dict(index=len(tasks),id=f"lomo_n{target['node']}_{variant}_s42",kind='lomo',
                variant=variant,seed=42,stage='figure2' if variant in FIGURE else 'table2',**target))
    assert len(tasks)==441 and len({t['id'] for t in tasks})==441
    return tasks
