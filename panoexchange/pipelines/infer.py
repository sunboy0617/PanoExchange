"""One entry point for Stage1, Stage2 and end-to-end inference in separate environments."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path

def parser():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--case',required=True);p.add_argument('--stage',choices=['stage1','stage2','all'],default='all')
 p.add_argument('--output-dir',default='outputs/inference');p.add_argument('--cache-dir',default='cache/inference')
 p.add_argument('--stage1-checkpoint');p.add_argument('--stage2-checkpoint')
 p.add_argument('--steps',type=int,default=50);p.add_argument('--stage1-steps',type=int,default=50)
 p.add_argument('--seed',type=int,default=42);p.add_argument('--stage1-seed',type=int,default=123)
 p.add_argument('--pers-guidance',type=float,default=3.);p.add_argument('--pano-guidance',type=float,default=5.)
 p.add_argument('--check-inputs',action='store_true')
 p.add_argument('--phase',choices=['projection','stage1','encode','geometry','stage2'],help=argparse.SUPPRESS)
 return p

def main():
 a=parser().parse_args()
 from panoexchange.data.case import load_case
 r=load_case(a.case)
 if a.check_inputs:
  print(json.dumps({'valid':True,'sample_id':r['sample_id'],'agents':r['num_agents'],'frames':77,'uses_future_rgb':False}));return
 from panoexchange.utils.settings import activate_dependencies,model_config,ROOT
 from . import context
 assets=activate_dependencies();context.configure(a.output_dir,a.cache_dir,a.stage1_checkpoint,a.stage2_checkpoint)
 vis,cache,_=context.paths(r)
 checkpoint=context.STAGE2
 if not (checkpoint/'COMPLETE').is_file():raise ValueError('Stage2 checkpoint must be complete')
 meta=json.loads((checkpoint/'metadata.json').read_text());cfg=model_config(meta['config'])
 for k in context.streams(r['num_agents']):cfg['sizes'][k]=cfg['sizes']['pano' if k=='pano' else 'a'].copy()
 cfg.update(inference_steps=a.steps,stage1_steps=a.stage1_steps,inference_seed=a.seed,stage1_seed=a.stage1_seed,pers_guidance=a.pers_guidance,pano_guidance=a.pano_guidance)
 source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'panoexchange').rglob('*.py'))}
 signature={'implementation':source_hashes,'case':r,'first_frame_files':{k:context.stamp(v['video']) for k,v in r['streams'].items() if k!='pano'},'config':cfg,'stage1_checkpoint':str(context.STAGE1),'stage2_checkpoint':str(checkpoint),'stage1_adapter_stamp':context.stamp(context.STAGE1/'pytorch_lora_weights.safetensors'),'stage2_adapter_stamp':context.stamp(checkpoint/'adapters.safetensors')}
 digest=context.digest(signature)
 if not a.phase:
  phases=['projection','stage1'] if a.stage=='stage1' else ['encode','geometry','stage2'] if a.stage=='stage2' else list(context.PHASES)
  for phase in phases:
   py=assets['stage1_python' if phase=='stage1' else 'stage2_python']
   cmd=[py,'-m','panoexchange.pipelines.infer',*sys.argv[1:],'--phase',phase]
   env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
   subprocess.run(cmd,cwd=ROOT,env=env,check=True)
  print('Results:',vis);return
 import fcntl
 with (cache/'.worker.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  run=cache/'run.json'
  if run.exists() and json.loads(run.read_text())['digest']!=digest:raise ValueError('Inputs/settings changed; use fresh output and cache directories')
  context.write(run,{'digest':digest,**signature})
  needed={'projection':[], 'stage1':['projection'],'encode':['stage1'],'geometry':['projection','encode'],'stage2':['encode','geometry']}[a.phase]
  artifacts={'projection':[vis/'stage1/projection.png',cache/'mask.png',cache/'pers_depth.pt'],'stage1':[vis/'stage1/pano.png'],'encode':[cache/'input.pt'],'geometry':[cache/'geometry.pt'],'stage2':[vis/'stage2'/f'{k}.mp4' for k in context.streams(r['num_agents'])]}
  done=cache/(a.phase+'.complete.json')
  dependencies={phase:[context.stamp(p) for p in artifacts[phase]] for phase in needed if all(p.is_file() for p in artifacts[phase])}
  if done.exists() and json.loads(done.read_text())['digest']==digest and json.loads(done.read_text()).get('dependencies')==dependencies and all(p.is_file() for p in artifacts[a.phase]):
   print('Reusing completed phase:',a.phase);return
  for phase in needed:
   if not (cache/(phase+'.complete.json')).exists() or not all(p.is_file() for p in artifacts[phase]):raise ValueError('Missing prerequisite '+phase)
  if a.phase in ('encode','geometry','stage2'):
   from panoexchange.stage2.multiagent import install
   install(r['num_agents'])
  from . import engines
  constructor={'projection':engines.Projection,'stage1':engines.Stage1,'encode':engines.Encode,'geometry':engines.Geometry,'stage2':engines.Stage2}[a.phase]
  start=time.time();constructor(cfg,r['num_agents'])(r,r)
  if not all(p.is_file() for p in artifacts[a.phase]):raise RuntimeError('Phase did not produce required outputs')
  context.write(done,{'digest':digest,'phase':a.phase,'dependencies':dependencies,'elapsed_seconds':time.time()-start})
if __name__=='__main__':main()
