"""Public inference schema: first-frame RGB, explicit native camera poses, text."""
import json
from pathlib import Path
import numpy as np
from panoexchange.stage2.multiagent import streams

def load_case(path):
 path=Path(path).resolve();r=json.loads(path.read_text())
 def asset(name):
  q=Path(name)
  if q.is_absolute() or '..' in q.parts:raise ValueError('Example JSON references must be relative to the case directory')
  q=(path.parent/q).resolve()
  if not q.is_relative_to(path.parent):raise ValueError('Example JSON reference escapes case directory')
  return json.loads(q.read_text())
 if 'prompts_file' in r:
  prompts=asset(r.pop('prompts_file'));r['stage1_prompt']=prompts.pop('stage1');r['prompts']=prompts
 if 'cameras_file' in r:r['streams']=asset(r.pop('cameras_file'))
 n=r['num_agents'];names=streams(n)
 if r.get('coordinate_system')!='panoworld_native_common':raise ValueError('Convert poses to panoworld_native_common first; see docs/inputs.md')
 if r.get('num_frames')!=77 or r.get('fps')!=15:raise ValueError('This validated profile uses 77 frames at 15 fps')
 scale=r['translation_scale']
 if not np.isfinite(scale) or scale<=0:raise ValueError('translation_scale must be positive')
 if set(r['streams'])!=set(names):raise ValueError('Expected streams '+str(names))
 if set(r['prompts'])!=set(names) or not all(isinstance(v,str) and v.strip() for v in r['prompts'].values()):raise ValueError('Supply a prompt per stream')
 if not r.get('stage1_prompt','').strip():raise ValueError('Supply a static stage1_prompt')
 sid=Path(r['sample_id'])
 if sid.is_absolute() or '..' in sid.parts or str(sid)=='.':raise ValueError('Unsafe sample_id')
 for k in names:
  s=r['streams'][k];T=np.asarray(s['c2w'],float)
  if T.shape!=(77,4,4) or not np.isfinite(T).all() or not np.allclose(T[:,3,:],[0,0,0,1]):raise ValueError('Invalid pose sequence: '+k)
  if not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1e-3) or not np.allclose(np.linalg.det(T[:,:3,:3]),1,atol=1e-3):raise ValueError('Rotations must be right-handed orthonormal matrices')
  if k!='pano':
   K=np.asarray(s['K'],float)
   if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0:raise ValueError('Invalid intrinsics')
   if len(s['source_hw'])!=2 or min(s['source_hw'])<=0:raise ValueError('Invalid source_hw')
   q=Path(s['initial_image']);q=q if q.is_absolute() else path.parent/q
   if not q.is_file():raise FileNotFoundError(q)
   from PIL import Image
   with Image.open(q) as im:
    if (im.height,im.width)!=tuple(s['source_hw']):raise ValueError('source_hw must match initial image')
   s['video']=str(q.resolve()) # compatible first-frame reader; never consumes future RGB.
 r['caption_provenance']=r.get('caption_provenance',{'source':'user-provided'})
 return r
