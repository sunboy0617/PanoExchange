"""Persistent per-GPU phase engines; first-frame conditions only, no future RGB/depth input."""
import sys,importlib.util
import numpy as np
from PIL import Image
from .context import *
def save_tensor(p,x):
 import torch
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(x,tmp);tmp.replace(p)
def first(path,hw=None):
 import cv2
 if Path(path).suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
  im=Image.open(path).convert('RGB')
  return im.resize((hw[1],hw[0]),Image.Resampling.LANCZOS) if hw else im
 cap=cv2.VideoCapture(str(path));ok,bgr=cap.read();cap.release()
 if not ok:raise ValueError('Cannot decode first frame: '+str(path))
 im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
 return im.resize((hw[1],hw[0]),Image.Resampling.LANCZOS) if hw else im
class Projection:
 def __init__(self,cfg,n):
  from panoexchange.stage2.multiagent import depth_backend
  self.cfg=cfg;self.n=n;self.backend=depth_backend(cfg)
  from panoexchange.geometry import projection
  self.geo=projection
 def __call__(self,case,raw):
  import cv2
  from panoexchange.stage2.exchange.depth_cache import encode_view
  vis,cache,_=paths(case);dest=vis/'stage1';dest.mkdir(parents=True,exist_ok=True)
  names=streams(self.n)[:-1];poses=np.array([raw['streams'][k]['c2w'][0] for k in names],float);poses[:,:3,3]/=raw['translation_scale']
  target=np.array(raw['streams']['pano']['c2w'][0],float);target[:3,3]/=raw['translation_scale']
  views=[dict(name=k,stream=k,rgb=np.array(first(raw['streams'][k]['video'])),K=np.array(raw['streams'][k]['K'],np.float32),pose=poses[i]) for i,k in enumerate(names)]
  preds=self.backend.predict(views,joint_pair=True)
  # ERP renderer expects CARLA/optical target axes; native -> optical basis.
  basis=np.array([[0,0,-1],[-1,0,0],[0,1,0]],float);target[:3,:3]=target[:3,:3]@basis
  rays=self.geo.erp_rays(target,960,1920);rendered=[]
  for v,p in zip(views,preds):
   mesh,faces,colors=self.geo.make_mesh(p['rgb'],p['depth'],p['valid'],p['K'],p['pose'],self.cfg['edge_threshold'])
   rgb,depth,mask=self.geo.render(mesh,faces,colors,rays,p['pose'][:3,3]);rendered.append((rgb,depth,mask))
   Image.fromarray(v['rgb']).save(dest/f"pers_{p['name']}.png");Image.fromarray(rgb).save(dest/f"projection_{p['name']}.png")
  colors=np.stack([v[0] for v in rendered]).astype(float);z=np.stack([v[1] for v in rendered]);m=np.stack([v[2] for v in rendered])
  nearest=np.where(m,z,np.inf).min(0);farthest=np.where(m,z,-np.inf).max(0)
  conflict=(m.sum(0)>1)&((farthest-nearest)>np.maximum(.5,.1*nearest))
  known=cv2.erode(m.any(0).astype(np.uint8),np.ones((3,3),np.uint8),iterations=1).astype(bool)&~conflict
  assert known.any() and not known.all(),'Degenerate projection mask'
  fused=((colors*m[...,None]).sum(0)/np.maximum(m.sum(0),1)[...,None]).astype(np.uint8);fused[~known]=0
  Image.fromarray(fused).save(dest/'projection.png');Image.fromarray((~known).astype(np.uint8)*255).save(cache/'mask.png')
  Image.fromarray(known.astype(np.uint8)*255).save(dest/'projection_known_mask.png')
  # Reuse N first-frame predicted depths for Stage2; no GT audit depths consumed.
  save_tensor(cache/'pers_depth.pt',{'views':[encode_view(p) for p in preds],'pose_unit':'metres_native_pano_origin'})
  write(cache/'projection.json',dict(agents=self.n,known_fraction=float(known.mean()),all_pers_firstframes=True,pano_target='explicit input pano camera pose',gt_pano_used=False,gt_depth_used=False,depth_scale_mode='none',fusion='average consistent observed surfaces; discard conflicts'))
class Stage1:
 def __init__(self,cfg,n):
  from panoexchange.stage1 import common as m
  from panoexchange.stage1.validate_stage1_lora import generate
  self.generate=generate;self.prompt=m.pano_prompt;self.cfg=m.load_config(str(ROOT/'configs/stage1/inference.yaml'))
  self.cfg['validation']['steps']=cfg.get('stage1_steps',50)
  self.seed=cfg.get('stage1_seed',123)
  self.pipe=m.make_pipeline(self.cfg,device='cpu',adapter=str(STAGE1));self.pipe.enable_model_cpu_offload()
 def __call__(self,case,raw):
  vis,cache,_=paths(case);condition=Image.open(vis/'stage1/projection.png').convert('RGB');mask=Image.open(cache/'mask.png').convert('L')
  condition=Image.composite(Image.new('RGB',condition.size,(127,127,127)),condition,mask)
  prompt=self.prompt(raw['stage1_prompt']);out=self.generate(self.pipe,condition,mask,prompt,self.cfg,self.seed)
  Image.composite(out,condition,mask).save(vis/'stage1/pano.png')
  write(cache/'stage1.json',dict(checkpoint=str(STAGE1),steps=self.cfg["validation"]["steps"],seed=self.seed,prompt=prompt,known_pixels_composited=True))
class Encode:
 def __init__(self,cfg,n):
  from panoexchange.stage2.wan.runtime import load_pipe
  self.pipe=load_pipe('cuda','encoders');self.cfg=cfg;self.n=n
 def __call__(self,case,raw):
  import torch
  from panoexchange.stage2.wan.data import validate_record
  vis,cache,_=paths(case);names=streams(self.n)
  with torch.no_grad():
   neg=self.pipe.prompter.encode_prompt('',positive=False,device='cuda')[0].cpu()
   rec=dict(schema=2,cache_encoding='multiagent_initial_only_v1',fingerprint=digest([raw,stamp(vis/'stage1/pano.png')]),sample_id=case['sample_id'],coordinate_system='panoworld_native_common',translation_scale=raw['translation_scale'],fps=15.,pano_initial_source='stage1_composited',prompt_schema='per_stream_v1',context={},negative_context={k:neg for k in names},streams={})
   for k in names:
    h,w=self.cfg['sizes'][k];src=raw['streams'][k]
    im=Image.open(vis/'stage1/pano.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS) if k=='pano' else first(src['video'],(h,w))
    if k=='pano':im.save(cache/'pano_input.png')
    pixels=torch.from_numpy(np.array(im,dtype=np.float32)/127.5-1).permute(2,0,1).unsqueeze(1).to(torch.bfloat16)
    z=self.pipe.vae.encode([pixels],device='cuda',tiled=False)[0].cpu();poses=torch.tensor(src['c2w'],dtype=torch.float32)
    stream=dict(initial=z,latent_shape=[z.shape[0],20,z.shape[-2],z.shape[-1]],c2w=poses[::4],image_hw=[h,w],frame_indices=torch.arange(20)*4,source_frame_indices=torch.arange(20)*4)
    if k!='pano':
     K=torch.tensor(src['K'],dtype=torch.float32);K[0]*=w/src['source_hw'][1];K[1]*=h/src['source_hw'][0];stream.update(K=K,c2w_rgb=poses)
    rec['streams'][k]=stream;rec['context'][k]=self.pipe.prompter.encode_prompt(raw['prompts'][k],positive=True,device='cuda')[0].cpu()
   validate_record(rec,training=False);save_tensor(cache/'input.pt',rec)
  write(cache/'encode.json',dict(fingerprint=rec['fingerprint'],initial_only=True,future_gt_latents=False,prompts=raw['prompts'],caption_provenance=raw['caption_provenance']))
class Geometry:
 def __init__(self,cfg,n):
  from panoexchange.stage2.multiagent import depth_backend
  self.backend=depth_backend(cfg);self.cfg=cfg;self.n=n
 def __call__(self,case,raw):
  import torch,copy
  from panoexchange.stage2.exchange.geometry import reference_cameras,cube_views,SurfaceScene
  from panoexchange.stage2.exchange.depth_cache import encode_view,decode_view
  from panoexchange.stage2.exchange.geometry import mesh_from_depth
  from panoexchange.stage2.exchange.center_geometry import build_surface_centers
  from panoexchange.stage2.exchange.compact import compact_source
  from panoexchange.stage2.exchange.common import camera_digest
  from panoexchange.stage2.exchange.data import validate_geometry
  vis,cache,_=paths(case);rec=torch.load(cache/'input.pt',map_location='cpu',weights_only=True);cams=reference_cameras(rec);scale=rec['translation_scale']
  # Match training/cache preparation: depth for correspondence uses the resized
  # model input images and scaled intrinsics, not Stage1's full-resolution views.
  pair=[]
  for k in streams(self.n)[:-1]:
   cam=cams[k];K=cam['K'][0] if cam['K'].ndim==3 else cam['K']
   pair.append(dict(name=k,stream=k,rgb=np.array(first(raw['streams'][k]['video'],rec['streams'][k]['image_hw'])),K=K,pose=cam['c2w'][0]))
  views=[encode_view(v) for v in self.backend.predict(pair,joint_pair=True)]
  im=np.array(Image.open(cache/'pano_input.png').convert('RGB'))
  for face in cube_views(im,cams['pano']['c2w'][0],self.cfg['cube_size'],self.cfg['cube_fov']):views.extend(encode_view(v) for v in self.backend.predict([face]))
  payload=dict(schema=1,representation='multiagent_da3_depth_fp16_bitmask_v1',views=views)
  assert len(views)==self.n+6 and len({v['name'] for v in views})==len(views)
  meshes=[]
  for item in views:
   v=decode_view(item);assert v['valid'].any()
   meshes.append(mesh_from_depth(v['rgb'],v['depth'],v['confidence'],v['valid'],v['K'],v['pose'],scale,self.cfg['edge_threshold']))
  scene=SurfaceScene(meshes)
  directions,coverage=build_surface_centers(scene,cams,scale,self.cfg)
  compact={d:{s:{k:torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v,np.ndarray) else v for k,v in compact_source(g).items()} for s,g in sources.items()} for d,sources in directions.items()}
  geo=dict(schema=3,representation='surface_centers_v2',architecture='pointcloud_local_v2',sample_id=rec['sample_id'],latent_fingerprint=rec['fingerprint'],camera_digest=camera_digest(rec),candidate_config={k:self.cfg[k] for k in ['max_surfaces','visibility_abs_m','visibility_rel','edge_threshold']},directions=compact)
  validate_geometry(rec,geo,self.cfg);save_tensor(cache/'geometry.pt',geo);save_tensor(cache/'depth.pt',payload);write(cache/'geometry.json',dict(coverage=coverage,gt_depth_used=False,generated_pano_depth=True,agents=self.n))
class Stage2:
 def __init__(self,cfg,n):
  import torch
  from panoexchange.stage2.exchange.runtime import build_model,load_adapter
  from .decoder import make_vae
  self.cfg=cfg;self.n=n;self.model=build_model(cfg,'cuda');load_adapter(self.model,STAGE2);self.model.eval().requires_grad_(False);self.decoder=make_vae()
 def __call__(self,case,raw):
  import torch,imageio.v2 as imageio
  from panoexchange.stage2.exchange.data import collate,validate_geometry
  from panoexchange.stage2.exchange.runtime import to_device
  from panoexchange.stage2.wan.data import validate_record,validate_config
  from panoexchange.stage2.exchange.pipeline import generate
  vis,cache,_=paths(case);dest=vis/'stage2';dest.mkdir(parents=True,exist_ok=True)
  rec=torch.load(cache/'input.pt',map_location='cpu',weights_only=True);geo=torch.load(cache/'geometry.pt',map_location='cpu',weights_only=True)
  validate_record(rec,training=False);validate_config(rec,self.cfg);validate_geometry(rec,geo,self.cfg)
  assert all('target' not in v for v in rec['streams'].values())
  rec['pointcloud_geometry']=geo['directions'];batch=to_device(collate([rec]),'cuda')
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   latents=generate(self.model,batch,{k:v['latent_shape'] for k,v in rec['streams'].items()},self.cfg.get('inference_steps',50),self.cfg['sigma_shift'],{k:self.cfg.get('pano_guidance',5.) if k=='pano' else self.cfg.get('pers_guidance',3.) for k in streams(self.n)},self.cfg.get('inference_seed',42))
   del batch
   for k in streams(self.n):
    v=self.decoder.vae.decode(latents.pop(k),device='cuda',tiled=True)[0].float().clamp(-1,1);frames=((v.permute(1,2,3,0)+1)*127.5).byte().cpu().numpy()
    tmp=dest/f'{k}.tmp.mp4';imageio.mimwrite(tmp,frames,fps=15,macro_block_size=1,codec='libx264',pixelformat='yuv420p',output_params=['-movflags','+faststart']);tmp.replace(dest/f'{k}.mp4');del v,frames
  write(cache/'stage2.json',dict(checkpoint=str(STAGE2),steps=self.cfg.get('inference_steps',50),seed=self.cfg.get('inference_seed',42),pers_guidance=self.cfg.get('pers_guidance',3.),pano_guidance=self.cfg.get('pano_guidance',5.),agents=self.n,joint_denoising=True,shared_pov=True,gt_pano_firstframe=False))
