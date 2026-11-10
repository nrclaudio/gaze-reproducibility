"""Result checks retained from the completed, matched reviewer experiments."""
import json
from pathlib import Path
import numpy as np
from common import sha
from worker import configuration,prediction_layout
def read(path): return json.loads(Path(path).read_text())

def verify_task(root,task,require_checkpoints=False):
    output=root/'results'/task['id']; status=read(output/'status.json')
    if status['state']!='complete' or status['smoke'] or status['task']!=task:
        raise ValueError('Not a completed production task.')
    if status['manifest_sha256']!=sha(root/'manifest.json'): raise ValueError('Wrong frozen bundle.')
    artifacts=status['artifacts']; absent=[]
    required=['predictions.npz','selection.json','claim.json']
    for phase in [1,2]:
        required += [f'phase{phase}/'+name for name in ['best_model.pt','experiment_config.json','sample_indices.json',
            'initialization.json','training_history.json','epoch_diagnostics.csv','test_results.json']]
    required+=['phase1/best_validation_model.pt']
    if not set(required).issubset(artifacts): raise ValueError('Missing required recorded artifacts.')
    for name,digest in artifacts.items():
        path=output/name
        if not path.resolve().is_relative_to(output.resolve()): raise ValueError('Unsafe artifact path.')
        if path.suffix=='.pt' and not path.exists() and not require_checkpoints:
            absent.append(name); continue
        if sha(path)!=digest: raise ValueError('Changed or missing result artifact: '+name)
    selection=read(output/'selection.json'); epoch=selection['selected_epoch']
    if not isinstance(epoch,int) or not 1<=epoch<=300: raise ValueError('Invalid selected epoch.')
    histories=[read(output/f'phase{p}/training_history.json') for p in [1,2]]
    mse=np.asarray(histories[0]['val_prediction_mse'])
    if len(mse)>300 or not np.isfinite(mse).all() or int(np.argmin(mse))+1!=epoch:
        raise ValueError('Wrong MSE-selected epoch.')
    if not np.array_equal(mse,np.asarray(histories[0]['val_loss'])) or selection['selection_mse']!=float(mse[epoch-1]):
        raise ValueError('Selection objective/value mismatch.')
    if len(histories[1]['train_loss'])!=epoch: raise ValueError('Refit epoch count mismatch.')
    split_record=read(root/'inputs/splits.json')
    for phase,h in zip([1,2],histories):
        if not np.isfinite(h['train_loss']).all(): raise ValueError('Non-finite training loss.')
        saved=read(output/f'phase{phase}/experiment_config.json')
        expected=configuration(root,task,phase,output/f'phase{phase}',epochs=300 if phase==1 else epoch).to_dict()
        # Local and remote absolute paths differ; their contents are hash-bound.
        saved['training']['save_dir']=expected['training']['save_dir']
        for key in ['mudata_path','graph_path','gene_mapping_path','split_manifest_path']:
            saved['data'][key]=expected['data'][key]
        if saved!=expected: raise ValueError('Training configuration mismatch in phase'+str(phase))
        if read(output/f'phase{phase}/sample_indices.json')!=split_record[task['kind']][str(phase)]:
            raise ValueError('Actual fitted sample split differs from the frozen manifest.')
        if read(output/f'phase{phase}/initialization.json')!=selection['initialization']:
            raise ValueError('Initialization mismatch.')
        if read(output/f'phase{phase}/test_results.json')['total_epochs_run']!=len(h['train_loss']):
            raise ValueError('Incomplete training history.')
    if selection['objective']!='prediction_mse' or selection['target_exclusions']!=([task['node']] if task['kind']=='lomo' else []):
        raise ValueError('Held-out target masking or objective mismatch.')
    layout=prediction_layout(root,task)
    data=dict(np.load(output/'predictions.npz',allow_pickle=False))
    for key,value in layout.items():
        same=np.array_equal(value,data[key],equal_nan=True) if np.issubdtype(value.dtype,np.floating) else np.array_equal(value,data[key])
        if not same: raise ValueError('Assessment identity/truth mismatch: '+key)
    pred=data['predictions']
    if pred.shape!=layout['targets'].shape or not np.isfinite(pred).all(): raise ValueError('Invalid predictions.')
    if str(data['checkpoint_sha256'])!=artifacts['phase2/best_model.pt']: raise ValueError('Predictions/checkpoint identity mismatch.')
    return data,dict(selected_epoch=epoch,elapsed_seconds=status['elapsed_seconds'],
         parameters=selection['initialization']['parameters'],initialization=selection['initialization'],
         checkpoints_not_downloaded=absent)
