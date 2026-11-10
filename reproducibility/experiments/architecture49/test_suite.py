"""Regression checks for common protocol, faithful recipes and safe submission."""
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
from protocol import ORDER,FIGURE,make_tasks,architecture,smiles_mask,matched_model
from submit import CHUNKS,STAGES,commands,submit

HERE=Path(__file__).resolve().parent
CODE=HERE/'code' if (HERE/'code').exists() else HERE.parent/'rebuttal_suite/runs/20261027_rebuttal/code'
sys.path.insert(0,str(CODE))


class SuiteTests(unittest.TestCase):
    def panel(self):return [dict(node=n,feature='m'+str(n),historical_fold=n,n_observed=20) for n in range(49)]

    def test_complete_inventory(self):
        tasks=make_tasks(self.panel())
        self.assertEqual(len(tasks),441);self.assertEqual(len({t['id'] for t in tasks}),441)
        self.assertEqual(sum(t['stage']=='figure2' for t in tasks),147)
        for variant in set(ORDER)-{'relational_full'}:
            self.assertEqual({t['node'] for t in tasks if t['variant']==variant},set(range(49)))
        self.assertEqual({t['seed'] for t in tasks},{42})

    def test_original_feature_definitions(self):
        self.assertFalse(architecture('relational_core')[0].use_mcr)
        self.assertEqual(smiles_mask('baseline_legacy'),0.)
        for v in ['relational_core','relational_core_gpe']:self.assertEqual(smiles_mask(v),1.)
        for v in ['relational_mcr','relational_mcr_multihop','relational_mcr_multihop_gpe','relational_full','relational_full_plus']:
            self.assertTrue(architecture(v)[0].use_mcr)
        for v in ORDER:
            arch,loss=architecture(v)
            self.assertEqual(arch.use_flux_messages,v in ('relational_full','relational_full_plus'))
            self.assertEqual(loss['lambda_balance'],.5 if v in ('relational_full','relational_full_plus') else 0.)

    def test_baseline_matches_original_directional_constructor(self):
        import torch
        from src.models.components import EnhancedModelConfig
        from src.models.enhanced_concat_gnn_smiles import EnhancedConcatGNNWithSMILES
        from src.models.factory import create_model
        from src.config import ModelConfig
        dims=dict(embedding_dim=16,gene_dim=8,smiles_dim=16)
        torch.manual_seed(42)
        old=EnhancedConcatGNNWithSMILES(**dims,hidden_dim=128,num_layers=3,dropout=.2,
            config=EnhancedModelConfig.original_model_config(),use_directional=True)
        torch.manual_seed(42)
        new=create_model(ModelConfig(variant='enhanced',hidden_dim=128,num_layers=3,dropout=.2,
            enhanced_config=architecture('baseline_legacy')[0].to_dict()),**dims)
        self.assertEqual(list(old.state_dict()),list(new.state_dict()))
        for key,value in old.state_dict().items():self.assertTrue(torch.equal(value,new.state_dict()[key]),key)

    def test_all_variants_have_same_reference_initialization(self):
        import torch
        from src.config import ModelConfig
        records=[];reference=None
        for variant in ['relational_full',*ORDER]:
            torch.manual_seed(42)
            cfg=ModelConfig(variant='enhanced',hidden_dim=128,num_layers=3,dropout=.2,enhanced_config=architecture(variant)[0].to_dict())
            model,record=matched_model(cfg,42,embedding_dim=16,gene_dim=8,smiles_dim=16);records.append(record)
            if reference is None:reference=model.state_dict()
            for key,value in model.state_dict().items():
                if key in reference and value.shape==reference[key].shape:self.assertTrue(torch.equal(value,reference[key]),key)
        self.assertEqual(len({r['full_reference_parameter_sha256'] for r in records}),1)

    def test_chunks_cover_each_task_once_and_enforce_concurrency(self):
        self.assertEqual([i for _,offset,count in CHUNKS for i in range(offset,offset+count)],list(range(441)))
        ids={s:str(100+i) for i,s in enumerate(STAGES)}
        cmds=commands(Path('/bundle'),'gpu-l4-24g','cpu-zen4','env',8,ids)
        previous=None
        for name,offset,count in CHUNKS:
            self.assertIn('--array=0-'+str(count-1)+'%8',cmds[name])
            dep='--dependency=afterok:'+ids['gpu_preflight']
            if previous:dep+=',afterany:'+ids[previous]
            self.assertIn(dep,cmds[name]);previous=name

    def bundle(self,root):
        save(root/'tasks.json',make_tasks(self.panel()))
        save(root/'manifest.json',dict(files={'tasks.json':sha(root/'tasks.json')}))

    def test_preview_does_not_submit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.bundle(root)
            with patch('subprocess.run',side_effect=AssertionError('Unexpected remote call')),redirect_stdout(io.StringIO()):
                self.assertEqual(submit(root,dry_run=True)['new_fits'],441)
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

    def test_partial_panels_cannot_generate_final_summaries(self):
        from aggregate import summarize
        with self.assertRaisesRegex(ValueError,'49 targets'):summarize([])


if __name__=='__main__':unittest.main()
