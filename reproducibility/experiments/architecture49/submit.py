"""Serial array chunks keep the complete 441-fit suite within eight GPUs."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
from common import save,sha,verify

CHUNKS=[('figure2_0',0,100),('figure2_1',100,47),('table2_0',147,100),('table2_1',247,100),('table2_2',347,94)]
STAGES=['cpu_preflight','gpu_preflight']+[c[0] for c in CHUNKS]+['aggregate']


def commands(root,partition,cpu_partition,environment,max_gpus,jobs):
    result={};previous=None
    for kind in STAGES:
        chunk=next((c for c in CHUNKS if c[0]==kind),None);gpu=kind=='gpu_preflight' or chunk is not None
        cmd=['sbatch','--parsable','--no-requeue','--kill-on-invalid-dep=yes','--job-name=gaze_arch_'+kind,
             '--chdir='+str(root),'--output='+str(root/'logs'/(kind+'_%A_%a.out')),'--error='+str(root/'logs'/(kind+'_%A_%a.err')),
             '--export=ALL,GAZE_CONDA_ENV='+environment,'--partition='+(partition if gpu else cpu_partition),
             '--cpus-per-task=4','--mem=32G','--time='+('12:00:00' if chunk else '01:00:00')]
        if gpu:cmd+=['--gres=gpu:1']
        if kind=='gpu_preflight':cmd+=['--dependency=afterok:'+jobs['cpu_preflight']]
        if chunk:
            dep='afterok:'+jobs['gpu_preflight']
            if previous:dep+=',afterany:'+jobs[previous]
            cmd+=['--array=0-'+str(chunk[2]-1)+'%'+str(max_gpus),'--dependency='+dep]
            previous=kind
        if kind=='aggregate':cmd+=['--dependency=afterany:'+':'.join(jobs[c[0]] for c in CHUNKS)]
        result[kind]=cmd+[str(root/'job.sh'),kind]+([str(chunk[1])] if chunk else [])
    return result


def submit(root,partition='gpu-l4-24g',cpu_partition='cpu-zen4,cpu-skylake',environment='MetaboliteRNA',max_gpus=8,dry_run=False):
    root=Path(root).resolve();verify(root)
    if not 1<=max_gpus<=8:raise ValueError('GPU concurrency must be between 1 and 8.')
    for value in [partition,cpu_partition,environment]:
        if not re.fullmatch(r'[A-Za-z0-9_,.-]+',value):raise ValueError('Invalid partition/environment name.')
    if ',' in partition:raise ValueError('Use one GPU partition for consistent hardware.')
    if len(json.loads((root/'tasks.json').read_text()))!=441:raise ValueError('Expected 441 training tasks.')
    settings=dict(partition=partition,cpu_partition=cpu_partition,environment=environment,max_gpus=max_gpus,manifest_sha256=sha(root/'manifest.json'))
    if dry_run:
        for cmd in commands(root,partition,cpu_partition,environment,max_gpus,{s:'<'+s+'_ID>' for s in STAGES}).values():print(shlex.join(cmd))
        return dict(preview=True,new_fits=441,reused=49,max_gpus=max_gpus,training_gpu_hour_ceiling=5292,total_gpu_hour_ceiling=5293)
    (root/'logs').mkdir(exist_ok=True)
    with (root/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);path=root/'submission.json'
        record=json.loads(path.read_text()) if path.exists() else dict(settings=settings,jobs={})
        if record['settings']!=settings:raise ValueError('Existing submission settings differ.')
        available=set(subprocess.check_output(['sinfo','-h','-o','%P'],text=True).replace('*','').split())
        missing=set(partition.split(','))|set(cpu_partition.split(','));missing-=available
        if missing:raise ValueError('Partitions unavailable: '+str(sorted(missing)))
        for stage in STAGES:
            existing=record['jobs'].get(stage)
            if existing:
                if re.fullmatch(r'\d+',existing.get('job_id','')):print('Reusing '+stage+' '+existing['job_id'],flush=True);continue
                raise RuntimeError('Uncertain submission receipt for '+stage+'; inspect Slurm. No duplicate submitted.')
            ids={s:record['jobs'].get(s,{}).get('job_id','<PENDING>') for s in STAGES}
            cmd=commands(root,partition,cpu_partition,environment,max_gpus,ids)[stage]
            entry=dict(state='attempting',command=cmd);record['jobs'][stage]=entry;save(path,record)
            print(shlex.join(cmd),flush=True);result=subprocess.run(cmd,text=True,capture_output=True)
            job=result.stdout.strip().split(';')[0]
            if result.returncode or not re.fullmatch(r'\d+',job):
                entry.update(state='uncertain',stdout=result.stdout,stderr=result.stderr,returncode=result.returncode);save(path,record)
                raise RuntimeError('No valid Slurm receipt.\n'+result.stdout+result.stderr)
            entry.update(state='submitted',job_id=job);save(path,record)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--partition',default='gpu-l4-24g');p.add_argument('--cpu-partition',default='cpu-zen4,cpu-skylake')
    p.add_argument('--conda-env',default='MetaboliteRNA');p.add_argument('--max-gpus',type=int,default=8);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    print(json.dumps(submit(Path.cwd(),a.partition,a.cpu_partition,a.conda_env,a.max_gpus,a.dry_run),indent=2))
