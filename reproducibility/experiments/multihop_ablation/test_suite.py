"""Regression checks for the main-model ablations: inventory, recipes, matched initialization, scoring and submission."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from common import save,sha
from protocol import DEFINITIONS,ROLES,TARGETS,all_tasks,make_tasks,reused_tasks,architecture,smiles_mask,matched_model
from submit import CHUNKS,STAGES,NEW_FITS,commands,submit

HERE=Path(__file__).resolve().parent
ARCH=HERE.parent/'architecture_lomo/runs/20261102_architecture49'
ABLATION=HERE.parent/'rebuttal_suite/runs/20261027_rebuttal'
CODE=HERE/'code' if (HERE/'code').exists() else ARCH/'code'
sys.path.insert(0,str(CODE))
PANEL=[dict(feature=f't{n}',node=n,historical_fold=i,n_observed=50) for i,n in enumerate(TARGETS)]


class SuiteTests(unittest.TestCase):
    def test_complete_inventory(self):
        every=all_tasks(PANEL);new=make_tasks(PANEL);reused=reused_tasks(PANEL)
        self.assertEqual((len(every),len(new),len(reused)),(54,44,10));self.assertEqual(len(new),NEW_FITS)
        self.assertEqual({t['id'] for t in new}|{t['id'] for t in reused},{t['id'] for t in every})
        self.assertEqual([t['index'] for t in new],list(range(44)))
        self.assertTrue(all(t['seed']==42 and t['kind']=='lomo' and t['role'] in ('main','no_mcr') for t in reused))
        self.assertEqual(sum(t['kind']=='sample' for t in new),9)
        self.assertEqual([t['role'] for t in new[:10]],['main']*10)
        with self.assertRaises(ValueError):all_tasks(PANEL[::-1])

    def test_recipes_remove_one_component_from_the_main_model(self):
        main=set(DEFINITIONS[ROLES['main']]['config_arg'])
        self.assertEqual(main,{'residual_connections','cross_modal_attention','mcr_multihop'})
        self.assertEqual(main-set(DEFINITIONS[ROLES['no_attention']]['config_arg']),{'cross_modal_attention'})
        self.assertEqual(main-set(DEFINITIONS[ROLES['no_mcr']]['config_arg']),{'mcr_multihop'})
        for role,variant in ROLES.items():
            arch,physics=architecture(variant);settings=arch.to_dict()
            self.assertFalse(any(physics.values()));self.assertEqual(smiles_mask(variant),.5)
            self.assertEqual(settings['architecture']['layer_type'],'Relational');self.assertEqual(settings['regularization']['structural_loss_weight'],1.)
            self.assertEqual(settings['features']['metabolite_conditioned_reader'],role!='no_mcr')
            self.assertEqual(settings['features']['cross_modal_attention'],role!='no_attention')
            self.assertFalse(settings['features']['flux_messages'] or settings['features']['mass_balance_projection'])
            if role!='no_mcr':self.assertEqual(settings['mcr']['max_hops'],2)
        with self.assertRaises(ValueError):architecture('relational_mcr')

    @unittest.skipUnless((ARCH/'architecture_definitions.json').exists(),'Architecture run is only available locally.')
    def test_reused_recipes_match_the_architecture_run(self):
        frozen=json.loads((ARCH/'architecture_definitions.json').read_text())
        for variant in ['relational_mcr_multihop','relational_attention','relational_full']:self.assertEqual(DEFINITIONS[variant],frozen[variant])

    def test_same_reference_initialization(self):
        import torch
        from src.config import ModelConfig
        for seed in [42,43]:
            records=[];reference=None
            for variant in ['relational_full',*ROLES.values()]:
                torch.manual_seed(seed)
                cfg=ModelConfig(variant='enhanced',hidden_dim=128,num_layers=3,dropout=.2,enhanced_config=architecture(variant)[0].to_dict())
                model,record=matched_model(cfg,seed,embedding_dim=16,gene_dim=8,smiles_dim=16);records.append(record)
                if reference is None:reference=model.state_dict()
                for key,value in model.state_dict().items():
                    if key in reference and value.shape==reference[key].shape:self.assertTrue(torch.equal(value,reference[key]),key)
            self.assertEqual(len({r['full_reference_parameter_sha256'] for r in records}),1)

    @unittest.skipUnless((ABLATION/'reporting_stats.py').exists(),'Earlier ablation run is only available locally.')
    def test_scoring_reproduces_the_earlier_ablation_table(self):
        import numpy as np,pandas as pd
        from reporting_stats import metrics_rows
        self.assertEqual(sha(HERE/'reporting_stats.py'),sha(ABLATION/'reporting_stats.py'))
        seeds=pd.read_csv(HERE.parent/'rebuttal_20261101/requested_pooled_ablation_seeds.csv')
        for kind,ids in [('sample',['sample_full_s43']),('lomo',[f'lomo_n{n}_full_s43' for n in TARGETS])]:
            rows=[]
            for identity in ids:
                z=dict(np.load(ABLATION/'results'/identity/'predictions.npz',allow_pickle=False))
                rows+=[r for r in metrics_rows(z,z['predictions']) if r['group']=='__pooled_secondary__' and r['scorable']]
            expected=seeds.query(f"kind=='{kind}' and variant=='full' and seed==43").median_pooled_spearman.item()
            self.assertAlmostEqual(float(np.median([r['spearman'] for r in rows])),expected,places=12)

    def test_chunk_covers_each_task_once_and_enforces_concurrency(self):
        self.assertEqual([i for _,offset,count in CHUNKS for i in range(offset,offset+count)],list(range(NEW_FITS)))
        ids={s:str(100+i) for i,s in enumerate(STAGES)}
        cmds=commands(Path('/bundle'),'gpu-l4-24g','cpu-zen4','env',7,ids)
        self.assertIn('--array=0-43%7',cmds['fit_0']);self.assertIn('--dependency=afterok:'+ids['gpu_preflight'],cmds['fit_0'])
        self.assertIn('--time=24:00:00',cmds['fit_0'])

    def bundle(self,root):
        save(root/'tasks.json',make_tasks(PANEL))
        save(root/'manifest.json',dict(files={'tasks.json':sha(root/'tasks.json')}))

    def test_preview_does_not_submit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.bundle(root)
            with patch('subprocess.run',side_effect=AssertionError('Unexpected remote call')),redirect_stdout(io.StringIO()):
                self.assertEqual(submit(root,dry_run=True)['new_fits'],44)
            self.assertFalse((root/'submission.json').exists())

    def test_resume_reuses_confirmed_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.bundle(root);calls=[]
            def fake(cmd,**kwargs):calls.append(cmd);return subprocess.CompletedProcess(cmd,0,str(100+len(calls))+'\n','')
            with patch('subprocess.check_output',return_value='gpu-l4-24g cpu-zen4 cpu-skylake'),patch('subprocess.run',side_effect=fake),redirect_stdout(io.StringIO()):
                first=submit(root);second=submit(root)
            self.assertEqual(first,second);self.assertEqual(len(calls),len(STAGES))

    def test_uncertain_receipt_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.bundle(root)
            with patch('subprocess.check_output',return_value='gpu-l4-24g cpu-zen4 cpu-skylake'),patch('subprocess.run',side_effect=KeyboardInterrupt) as run,redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):submit(root)
                with self.assertRaisesRegex(RuntimeError,'Uncertain'):submit(root)
            self.assertEqual(run.call_count,1)


if __name__=='__main__':unittest.main()
