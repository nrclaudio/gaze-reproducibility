"""Regression checks for the seven fits, matched initialization, scoring and safe submission."""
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
CODE=HERE/'code' if (HERE/'code').exists() else HERE.parent/'pathway_cv/runs/20261102_pathway_cv/code'
EARLIER=HERE.parent/'alice_downloads/5142239/runs'
REVIEW=HERE.parent/'results_review_5142239'
sys.path.insert(0,str(CODE))
WITHHELD=list(range(100,120))


class SuiteTests(unittest.TestCase):
    def test_complete_inventory(self):
        tasks=make_tasks(WITHHELD)
        self.assertEqual(len(tasks),NEW_FITS);self.assertEqual({t['variant'] for t in tasks},{VARIANT})
        self.assertEqual([t['fold'] for t in tasks if t['kind']=='cv'],list(range(5)))
        self.assertEqual([t['mode'] for t in tasks if t['kind']=='external'],['cohort','cohort_plus_targets'])
        self.assertEqual([t['excluded_target_nodes'] for t in tasks],[[]]*6+[WITHHELD])
        with self.assertRaises(ValueError):make_tasks(WITHHELD[:19])

    def test_recipe_is_the_multihop_lomo_model(self):
        arch,physics=architecture(VARIANT)
        self.assertEqual(physics,dict(lambda_balance=0.,lambda_correlation=0.,lambda_variance=0.,lambda_kl=0.))
        self.assertEqual(smiles_mask(VARIANT),.5)
        self.assertEqual(DEFINITIONS[VARIANT]['config_arg'],['residual_connections','cross_modal_attention','mcr_multihop'])
        new,ref=arch.to_dict(),architecture('relational_full')[0].to_dict()
        self.assertEqual({k for k in new if new[k]!=ref.get(k)},{'mcr','features'})
        self.assertEqual({k:(ref['mcr'][k],v) for k,v in new['mcr'].items() if ref['mcr'].get(k)!=v},{'max_hops':(1,2)})
        self.assertEqual({k for k,v in new['features'].items() if ref['features'][k]!=v},{'flux_messages','mass_balance_projection'})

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
        cmds=commands(Path('/bundle'),'gpu-l4-24g','cpu-zen4','env',7,ids)
        self.assertIn('--array=0-6%7',cmds['fit_0']);self.assertIn('--dependency=afterok:'+ids['gpu_preflight'],cmds['fit_0'])
        self.assertIn('--time=24:00:00',cmds['fit_0'])

    @unittest.skipUnless((EARLIER/'cohort_seed42_5142239').exists(),'Earlier transfer fits are only available locally.')
    def test_scoring_reproduces_the_earlier_transfer_review(self):
        import numpy as np,pandas as pd
        from score import external_metrics,external_summary
        old=pd.read_csv(REVIEW/'recomputed_per_target_metrics.csv');summary=pd.read_csv(REVIEW/'verified_summary.csv')
        for mode in ['cohort','cohort_plus_targets']:
            run=EARLIER/f'{mode}_seed42_5142239/evaluation_primary'
            z=np.load(run/'predictions.npz');meta=pd.read_csv(run/'samples.csv',dtype=str,keep_default_na=False)
            ref=old[old['mode'].eq(mode)&old.evaluation.eq('evaluation_primary')]
            names=ref.drop_duplicates('node_idx').set_index('node_idx').feature.loc[z['node_indices']].to_numpy()
            new=external_metrics(mode,z['targets'],z['predictions'],z['node_indices'],names,meta.holdout_cohort.to_numpy(),meta.TN.to_numpy())
            both=new.merge(ref,on=['mode','evaluation','group','node_idx'],suffixes=('','_old'),validate='one_to_one')
            self.assertEqual(len(both),len(ref))
            for key in ['n_samples','n_observed','pearson_r','spearman_r','r2','rmse']:
                np.testing.assert_allclose(both[key],both[key+'_old'],rtol=3e-5,atol=1e-6,equal_nan=True)
            s=external_summary(new).merge(summary[summary['mode'].eq(mode)&summary.evaluation.eq('evaluation_primary')],
                                          on=['mode','evaluation','group'],suffixes=('','_old'))
            for key in ['targets_scored','median_spearman','median_r2']:
                np.testing.assert_allclose(s[key],s[key+'_old'],rtol=3e-5,atol=1e-6)

    def bundle(self,root):
        save(root/'tasks.json',make_tasks(WITHHELD))
        save(root/'manifest.json',dict(files={'tasks.json':sha(root/'tasks.json')}))

    def test_preview_does_not_submit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.bundle(root)
            with patch('subprocess.run',side_effect=AssertionError('Unexpected remote call')),redirect_stdout(io.StringIO()):
                self.assertEqual(submit(root,dry_run=True)['new_fits'],7)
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
