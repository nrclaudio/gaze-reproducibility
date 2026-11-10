"""Ablations of the main model (GAZE with the multi-hop readout): MCR and cross-modal attention, seeds 42-44.

Targets, sample holdout, two-phase training and matched initialization follow the earlier reviewer ablations.
"""
import copy
import hashlib
import json
from pathlib import Path

DEFINITIONS = json.loads((Path(__file__).parent/'architecture_definitions.json').read_text())
# The main-model recipe with cross-modal attention removed; nothing else changes.
DEFINITIONS['relational_mcr_multihop_no_attention'] = dict(
    description='GAZE with the multi-hop readout, without cross-modal attention', config_method='feature_combo',
    config_arg=['residual_connections', 'mcr_multihop'],
    custom_settings=dict(layer_type='Relational', structural_loss_weight=1.0),
    training_settings=dict(mask_target_smiles=0.5))
# Removing the MCR removes the readout and its second hop, leaving the architecture run's
# "cross-modal attention without MCR" recipe, which predicts through the shared output head.
ROLES = dict(main='relational_mcr_multihop', no_mcr='relational_attention', no_attention='relational_mcr_multihop_no_attention')
LABELS = dict(main='GAZE with the multi-hop readout', no_mcr='Without MCR', no_attention='Without cross-modal attention')
SEEDS = (42, 43, 44)
TARGETS = (3613, 814, 3406, 1386, 1221)  # cortisol, 2'-deoxyadenosine, N(1)-acetylspermine, cystine, prostaglandin E2
# Seed-42 LOMO fits of these two recipes on the five targets exist in the architecture run.
REUSED_ROLES = ('main', 'no_mcr')
REFERENCE_SHA256 = '4df60138175439e371c4d53f669e1d611f201005c5f7caf532f66a4ba831e2e4'
MULTIHOP_SHA256 = 'f97869d3953120619a2eab28701079a4c377e05770b635df8b9373181c3027b8'


def architecture(variant):
    from src.models.components import EnhancedModelConfig
    spec = DEFINITIONS[variant]
    arch = EnhancedModelConfig.with_features(spec['config_arg'])
    for name, value in spec.get('custom_settings', {}).items():
        if not hasattr(arch, name): raise ValueError('Unknown architecture setting: ' + name)
        setattr(arch, name, value)
    if variant not in ROLES.values() and variant != 'relational_full': raise ValueError('Not part of this experiment: ' + variant)
    full = variant == 'relational_full'
    physics = dict(lambda_balance=.5 if full else 0., lambda_correlation=.1 if full else 0.,
                   lambda_variance=1. if full else 0., lambda_kl=0.)
    return arch, physics


def smiles_mask(variant):
    return DEFINITIONS[variant].get('training_settings', {}).get('mask_target_smiles', 0.)


def digest_parameters(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def matched_model(config, seed, **dimensions):
    """Parameters shared with the reference recipe start from its seed-specific values, as in every earlier run."""
    import torch
    from src.models.factory import create_model
    full = copy.deepcopy(config); full.enhanced_config = architecture('relational_full')[0].to_dict()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed); reference = create_model(full, **dimensions)
    model = create_model(config, **dimensions)
    reference_state = reference.state_dict(); state = model.state_dict()
    matching = {k: reference_state[k] for k in state if k in reference_state and state[k].shape == reference_state[k].shape}
    state.update(matching); model.load_state_dict(state, strict=True)
    return model, dict(full_reference_parameter_sha256=digest_parameters(reference), model_parameter_sha256=digest_parameters(model),
        shared_state_entries=len(matching), parameters=sum(p.numel() for p in model.parameters()))


def identity(kind, variant, seed, target=None):
    return (f"lomo_n{target['node']}" if kind == 'lomo' else 'sample') + f'_{variant}_s{seed}'


def all_tasks(panel):
    """Every fit in the comparison: LOMO on the five targets and the 137-sample holdout, three roles, three seeds."""
    if [p['node'] for p in panel] != list(TARGETS): raise ValueError('Expected the five predefined ablation targets.')
    tasks = []
    for role, variant in ROLES.items():
        for seed in SEEDS:
            for target in panel:
                tasks.append(dict(id=identity('lomo', variant, seed, target), kind='lomo', variant=variant, role=role, seed=seed,
                                  reused=role in REUSED_ROLES and seed == 42, **target))
            tasks.append(dict(id=identity('sample', variant, seed), kind='sample', variant=variant, role=role, seed=seed, reused=False))
    assert len(tasks) == 54 and len({t['id'] for t in tasks}) == 54
    return tasks


def make_tasks(panel):
    """The 44 new fits; long multi-hop LOMO fits first so that they start early."""
    new = [t for t in all_tasks(panel) if not t['reused']]
    order = lambda t: (t['kind'] != 'lomo', t['role'] == 'no_mcr', t['role'] != 'main', t['seed'])
    tasks = [dict(index=i, stage='ablation', **{k: v for k, v in t.items() if k != 'reused'}) for i, t in enumerate(sorted(new, key=order))]
    assert len(tasks) == 44
    return tasks


def reused_tasks(panel):
    """The seed-42 architecture-run tasks, with that run's task fields."""
    return [dict(id=t['id'], kind='lomo', variant=t['variant'], role=t['role'], seed=42,
                 **{k: t[k] for k in ['feature', 'node', 'historical_fold', 'n_observed']}) for t in all_tasks(panel) if t['reused']]
