"""One added recipe: the reference full model with a multi-hop readout; same two-phase LOMO procedure."""
import copy
import hashlib
import json
from pathlib import Path

DEFINITIONS = json.loads((Path(__file__).parent/'architecture_definitions.json').read_text())
VARIANT = 'relational_full_multihop'
ORDER = (VARIANT,)
FULL = ('relational_full', 'relational_full_plus', VARIANT)
LABELS = dict(relational_full='GAZE + biochemical regularization',
    relational_mcr_multihop='GAZE + multi-hop readout',
    relational_full_multihop='GAZE + biochemical regularization + multi-hop readout')


def architecture(variant):
    from src.models.components import EnhancedModelConfig
    spec=DEFINITIONS[variant]
    arch=EnhancedModelConfig.original_model_config() if spec['config_method']=='original_model_config' else EnhancedModelConfig.with_features(spec['config_arg'])
    for name,value in spec.get('custom_settings',{}).items():
        if not hasattr(arch,name): raise ValueError('Unknown architecture setting: '+name)
        setattr(arch,name,value)
    full=variant in FULL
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
    for target in sorted(panel,key=lambda p:p['historical_fold']):
        tasks.append(dict(index=len(tasks),id=f"lomo_n{target['node']}_{VARIANT}_s42",kind='lomo',
            variant=VARIANT,seed=42,stage='lomo',**target))
    assert len(tasks)==49 and len({t['id'] for t in tasks})==49
    return tasks
