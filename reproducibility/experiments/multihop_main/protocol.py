"""GAZE with the multi-hop readout as the main model: five-fold cross-validation and the RC18/RC20 transfer fits."""
import copy
import hashlib
import json
from pathlib import Path

DEFINITIONS = json.loads((Path(__file__).parent/'architecture_definitions.json').read_text())
VARIANT = 'relational_mcr_multihop'
FULL = ('relational_full', 'relational_full_plus', 'relational_full_multihop')
FOLDS = 5
LABELS = dict(relational_full='GAZE + biochemical regularization', relational_mcr_multihop='GAZE + multi-hop readout')
# Initial weights shared by every architecture-run fit, and the multi-hop model's own initial weights.
REFERENCE_SHA256 = '4df60138175439e371c4d53f669e1d611f201005c5f7caf532f66a4ba831e2e4'
MULTIHOP_SHA256 = 'f97869d3953120619a2eab28701079a4c377e05770b635df8b9373181c3027b8'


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


def make_tasks(withheld):
    """Five cross-validation folds, then the cohort fit and the cohort fit with 20 metabolite labels withheld."""
    withheld=[int(n) for n in withheld]
    if len(withheld)!=20 or len(set(withheld))!=20: raise ValueError('Expected the 20 fixed withheld metabolites.')
    tasks=[dict(index=k,id=f'cv_fold{k}_{VARIANT}_s42',kind='cv',split=f'fold{k}',fold=k,variant=VARIANT,seed=42,
                excluded_target_nodes=[]) for k in range(FOLDS)]
    tasks.append(dict(index=FOLDS,id=f'external_{VARIANT}_s42',kind='external',split='external',mode='cohort',
                      variant=VARIANT,seed=42,excluded_target_nodes=[]))
    tasks.append(dict(index=FOLDS+1,id=f'external_targets_{VARIANT}_s42',kind='external',split='external',
                      mode='cohort_plus_targets',variant=VARIANT,seed=42,excluded_target_nodes=withheld))
    assert len({t['id'] for t in tasks})==len(tasks)==7
    return tasks
