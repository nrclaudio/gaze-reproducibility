"""Regression checks for the added recipe, matched initialization and safe submission."""
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from common import save,sha
from protocol import DEFINITIONS,VARIANT,make_tasks,architecture,smiles_mask,matched_model
from submit import CHUNKS,STAGES,NEW_FITS,commands,submit

HERE=Path(__file__).resolve().parent
CODE=HERE/'code' if (HERE/'code').exists() else HERE.parent/'architecture_lomo/runs/20261102_architecture49/code'
sys.path.insert(0,str(CODE))


class SuiteTests(unittest.TestCase):
    def panel(self):return [dict(node=n,feature='m'+str(n),historical_fold=n,n_observed=20) for n in range(49)]

    def test_complete_inventory(self):
        tasks=make_tasks(self.panel())
        self.assertEqual(len(tasks),49);self.assertEqual({t['variant'] for t in tasks},{VARIANT})
        self.assertEqual({t['node'] for t in tasks},set(range(49)));self.assertEqual({t['seed'] for t in tasks},{42})

    def test_recipe_is_reference_with_multihop_readout(self):
        ref,new=DEFINITIONS['relational_full'],DEFINITIONS[VARIANT]
        self.assertEqual([a for a in ref['config_arg'] if a!='mcr'],[a for a in new['config_arg'] if a!='mcr_multihop'])
        self.assertEqual(smiles_mask(VARIANT),smiles_mask('relational_full'))
        a_ref,loss_ref=architecture('relational_full');a_new,loss_new=architecture(VARIANT)
        self.assertEqual(loss_new,loss_ref);self.assertEqual(loss_new['lambda_balance'],.5)
        self.assertTrue(a_new.use_mcr and a_new.use_flux_messages)
        new,ref=a_new.to_dict(),a_ref.to_dict()
        self.assertEqual({k for k in new if new[k]!=ref.get(k)},{'mcr'})
        self.assertEqual({k:(ref['mcr'][k],v) for k,v in new['mcr'].items() if ref['mcr'].get(k)!=v},{'max_hops':(1,2)})
        # Against the unregularized multi-hop model, only the regularization switches differ.
        hop=architecture('relational_mcr_multihop')[0].to_dict()
        self.assertEqual({k for k in new if new[k]!=hop.get(k)},{'features'})
        self.assertEqual({k for k,v in new['features'].items() if hop['features'][k]!=v},{'flux_messages','mass_balance_projection'})

    def test_same_reference_initialization(self):
        import torch
        from src.config import ModelConfig
        records=[];reference=None
        for variant in ['relational_full',VARIANT]:
            torch.manual_seed(42)
            cfg=ModelConfig(variant='enhanced',hidden_dim=128,num_layers=3,dropout=.2,enhanced_config=architecture(variant)[0].to_dict())
            model,record=matched_model(cfg,42,embedding_dim=16,gene_dim=8,smiles_dim=16);records.append(record)
            if reference is None:reference=model.state_dict()
            for key,value in model.state_dict().items():
                if key in reference and value.shape==reference[key].shape:self.assertTrue(torch.equal(value,reference[key]),key)
        self.assertEqual(len({r['full_reference_parameter_sha256'] for r in records}),1)

    def test_chunk_covers_each_task_once_and_enforces_concurrency(self):
        self.assertEqual([i for _,offset,count in CHUNKS for i in range(offset,offset+count)],list(range(NEW_FITS)))
        ids={s:str(100+i) for i,s in enumerate(STAGES)}
        cmds=commands(Path('/bundle'),'gpu-l4-24g','cpu-zen4','env',8,ids)
        self.assertIn('--array=0-48%8',cmds['lomo_0']);self.assertIn('--dependency=afterok:'+ids['gpu_preflight'],cmds['lomo_0'])

    def bundle(self,root):
        save(root/'tasks.json',make_tasks(self.panel()))
        save(root/'manifest.json',dict(files={'tasks.json':sha(root/'tasks.json')}))

    def test_preview_does_not_submit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.bundle(root)
            with patch('subprocess.run',side_effect=AssertionError('Unexpected remote call')),redirect_stdout(io.StringIO()):
                self.assertEqual(submit(root,dry_run=True)['new_fits'],49)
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

    def test_partial_panels_cannot_generate_summaries(self):
        from aggregate import summarize
        with self.assertRaisesRegex(ValueError,'49 targets'):summarize([])


if __name__=='__main__':unittest.main()
