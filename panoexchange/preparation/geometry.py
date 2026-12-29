#!/usr/bin/env python3
"""First-frame DA3 -> reusable compact depth -> local correspondence sidecars.

Runs GPU inference ONLY when explicitly invoked. Never re-encodes old latents.
"""
from panoexchange.utils.paths import ROOT, owned_path
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from panoexchange.utils.settings import activate_dependencies
activate_dependencies()
import torch
from panoexchange.stage2.exchange.common import *
from panoexchange.stage2.exchange.geometry import reference_cameras,cube_views,SurfaceScene
from panoexchange.stage2.exchange.center_geometry import build_surface_centers
from panoexchange.stage2.exchange.compact import compact_source
from panoexchange.stage2.exchange.depth_cache import make_depth_cache,validate_depth_cache,depth_reports,meshes_from_depth_cache
from panoexchange.stage2.exchange.data import validate_geometry
from panoexchange.stage2.wan.data import validate_record,validate_config
from panoexchange.stage2.wan.runtime import read_config

def initial_image(stream,hw):
    from PIL import Image
    if 'initial_image' in stream:
        with Image.open(stream['initial_image']) as im:im=im.convert('RGB').copy()
    else:
        import imageio.v2 as imageio
        reader=imageio.get_reader(stream['video'])
        try:im=Image.fromarray(reader.get_data(stream.get('start_frame',0))).convert('RGB')
        finally:reader.close()
    return np.asarray(im.resize((hw[1],hw[0]),Image.Resampling.LANCZOS)).copy()

def validate_raw(record,row):
    if record['sample_id']!=row['sample_id'] or row['coordinate_system']!='panoworld_native_common':raise ValueError('Raw/cache identity mismatch')
    if abs(float(record['translation_scale'])-float(row['translation_scale']))>1e-8:raise ValueError('Raw/cache scale mismatch')
    if record.get('pano_initial_source')!=row.get('pano_initial_source'):raise ValueError('Initial pano provenance mismatch')
    for k in STREAMS:
        s=record['streams'][k];raw=row['streams'][k]
        if 'start_frame' in raw:
            expected=np.arange(len(s['c2w']))*4+raw['start_frame']
            if not np.array_equal(np.asarray(s.get('source_frame_indices',[])),expected):
                raise ValueError(f'Raw/cache source-frame mismatch {k}')
        if not np.allclose(np.asarray(raw['c2w'])[::4],s['c2w'].numpy(),atol=2e-4):raise ValueError(f'Raw/cache camera mismatch {k}')
        if k!='pano':
            K=np.asarray(raw['K'],float).copy();h,w=s['image_hw'];K[0]*=w/raw['source_hw'][1];K[1]*=h/raw['source_hw'][0]
            if not np.allclose(K,s['K'].numpy(),atol=1e-3):raise ValueError('Raw/cache intrinsics mismatch')
    # Recompute the exact original prepare_cache fingerprint: detects wrong first-frame sources.
    sources=[]
    for s in row['streams'].values():
        for key in ('video','initial_image'):
            if key in s:
                st=Path(s[key]).stat();sources.append([s[key],st.st_size,st.st_mtime_ns])
    sizes={k:list(record['streams'][k]['image_hw']) for k in STREAMS}
    fp=hashlib.sha256(json.dumps({'row':row,'sizes':sizes,'sources':sources,'schema':2},sort_keys=True).encode()).hexdigest()
    if fp!=record.get('fingerprint'):
        raise ValueError('Raw manifest/source files do not reproduce the existing latent fingerprint. Use its original raw manifest; do not silently mix initial images.')

def tensors(value):return {k:torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v,np.ndarray) else v for k,v in value.items()}

def geometry_identity(source,record,cameras,depth_cfg,vendor_hash,model_stamp,local_hash):
    inputs={}
    first_cameras={}
    for key in STREAMS:
        stream=source['streams'][key]
        inputs[key]=file_stamp(stream.get('initial_image',stream['video']))
        if 'start_frame' in stream:
            inputs[key]['source_frame'] = stream['start_frame'] if 'initial_image' not in stream else None
        camera=cameras[key]
        first_cameras[key]={'c2w':np.asarray(camera['c2w'][0]).round(8).tolist(),
                            'image_hw':list(camera['image_hw'])}
        if key!='pano':
            K=camera['K'][0] if np.asarray(camera['K']).ndim==3 else camera['K']
            first_cameras[key]['K']=np.asarray(K).round(8).tolist()
    return {'schema':'da3_depth_cache_v1','sample_id':record['sample_id'],'source_inputs':inputs,
            'first_cameras':first_cameras,'depth_config':depth_cfg,'vendor_hash':vendor_hash,
            'model_stamp':model_stamp,'local_hash':local_hash}

def depth_camera_inputs(source,config):
    """Camera-only input, matching prepare_cache float32 operations exactly.

    No text, VAE tensors, fabricated latent shapes or training cache is created.
    Only usable for depth; correspondence creation still validates real latents.
    """
    if source['coordinate_system']!='panoworld_native_common':
        raise ValueError('Unsupported camera coordinate system')
    record={'sample_id':source['sample_id'],'translation_scale':source['translation_scale'],'streams':{}}
    poses={k:torch.tensor(source['streams'][k]['c2w'],dtype=torch.float32).numpy()[:1] for k in STREAMS}
    ref=np.linalg.inv(poses['pano'][0]).astype(np.float64)
    cameras={}
    for k in STREAMS:
        h,w=config['sizes'][k]
        if h%32 or w%32:raise ValueError('Wan dimensions must be multiples of 32')
        record['streams'][k]={'image_hw':[h,w]}
        cameras[k]={'c2w':ref@poses[k].astype(np.float64),'image_hw':(h,w)}
        if k!='pano':
            raw=source['streams'][k]
            K=torch.tensor(raw['K'],dtype=torch.float32)
            K[0]*=w/raw['source_hw'][1];K[1]*=h/raw['source_hw'][0]
            cameras[k]['K']=K.numpy().astype(np.float64)
    return record,cameras

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/stage2/release.yaml'))
    p.add_argument('--manifest',help='Existing prepared latent manifest')
    p.add_argument('--depth-from-raw',action='store_true',help='Depth only: use raw cameras/images without captions or latent caches')
    p.add_argument('--raw-manifest',required=True,help='Original raw scene manifest used for that cache')
    p.add_argument('--cache-root',default=str(DATASET_CACHE_ROOT),
                   help='Dedicated dataset-side geometry cache root')
    p.add_argument('--output-manifest',required=True)
    p.add_argument('--sample-id');p.add_argument('--limit',type=int)
    p.add_argument('--mode',choices=['all','depth','correspondences'],default='all')
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1)
    p.add_argument('--max-surfaces',type=int,choices=[1,2])
    p.add_argument('--visibility-abs-m',type=float)
    p.add_argument('--visibility-rel',type=float)
    args=p.parse_args();config=read_config(args.config)
    if args.depth_from_raw:
        if args.mode!='depth' or args.manifest:p.error('--depth-from-raw requires --mode depth and no --manifest')
    elif not args.manifest:p.error('--manifest is required unless --depth-from-raw')
    for key in ('max_surfaces','visibility_abs_m','visibility_rel'):
        value=getattr(args,key)
        if value is not None:config[key]=value
    if config['visibility_abs_m']<=0 or config['visibility_rel']<0:
        p.error('visibility tolerances must be non-negative and abs-m must be positive')
    if not 0<=args.shard_index<args.num_shards:raise ValueError('Invalid shard')
    root=cache_path(args.cache_root);out=owned_path(args.output_manifest)
    out.parent.mkdir(parents=True,exist_ok=True);root.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(f'Choose a new manifest name; cached geometry is reusable: {out}')
    rows=read_rows(args.raw_manifest if args.depth_from_raw else args.manifest)[args.shard_index::args.num_shards]
    if args.sample_id:rows=[r for r in rows if r['sample_id']==args.sample_id]
    if args.limit:rows=rows[:args.limit]
    if not rows:raise ValueError('No selected samples')
    wanted={r['sample_id'] for r in rows};raw={}
    with open(args.raw_manifest) as f:
        for line in f:
            if line.strip():
                r=json.loads(line)
                if r['sample_id'] in wanted:raw[r['sample_id']]=r
    missing=sorted(wanted-set(raw))
    if missing:
        raise ValueError(f'Raw manifest misses {len(missing)}/{len(wanted)} selected samples; examples: {missing[:5]}')
    depth_keys=('da3_source','da3_model','process_res','cube_size','cube_fov','sky_threshold','confidence_percentile')
    depth_cfg={k:config[k] for k in depth_keys}
    # Fingerprint vendor implementation/config and local model file metadata, without loading it.
    vendor=Path(config['da3_source'])/'depth_anything_3'
    vendor_hash=digest({str(p.relative_to(vendor)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(vendor.rglob('*.py'))})
    model_stamp=[file_stamp(p) for p in sorted(Path(config['da3_model']).rglob('*')) if p.is_file()]
    local_hash=digest({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'pcwan').glob('*.py') if p.name in ('geometry.py','depth.py','depth_cache.py')})
    candidate_cfg={k:config[k] for k in ('max_surfaces','visibility_abs_m','visibility_rel','edge_threshold')}
    backend=None;success=0;failures=[]
    with out.open('x') as log:
        for row in rows:
            try:
                source=raw[row['sample_id']]
                if args.depth_from_raw:
                    record,cameras=depth_camera_inputs(source,config)
                else:
                    cache=resolve_path(row['cache'],args.manifest)
                    record=torch.load(cache,map_location='cpu',weights_only=True)
                    validate_record(record);validate_config(record,config);validate_raw(record,source)
                    cameras=reference_cameras(record)
                scale=float(record['translation_scale'])
                identity=geometry_identity(source,record,cameras,depth_cfg,vendor_hash,model_stamp,local_hash)
                gid=digest(identity)
                depth_path=cache_path(root/'geometry'/gid[:2]/f'{gid}.pt')
                meta_path=cache_path(root/'metadata'/gid[:2]/f'{gid}.json')
                payload=None
                if not depth_path.is_file():
                    if args.mode=='correspondences':raise FileNotFoundError(f'Run depth mode first: {depth_path}')
                    from panoexchange.stage2.exchange.depth import DepthBackend
                    if backend is None:backend=DepthBackend(config)
                    images={k:initial_image(source['streams'][k],record['streams'][k]['image_hw']) for k in STREAMS}
                    pair=[{'name':k,'stream':k,'rgb':images[k],'pose':cameras[k]['c2w'][0],
                           'K':cameras[k]['K'][0] if cameras[k]['K'].ndim==3 else cameras[k]['K']} for k in ('a','b')]
                    predictions=backend.predict(pair,joint_pair=True)
                    for face in cube_views(images['pano'],cameras['pano']['c2w'][0],int(config['cube_size']),float(config['cube_fov'])):
                        predictions.extend(backend.predict([face]))
                    payload=make_depth_cache(predictions,identity)
                    atomic_cache_torch(depth_path,payload)
                if payload is None:
                    payload=torch.load(depth_path,map_location='cpu',weights_only=True)
                validate_depth_cache(payload,identity)
                if not meta_path.is_file():
                    atomic_cache_json(meta_path,{'identity':identity,'sources':depth_reports(payload),
                        'note':'Reusable fp16 DA3 depth with packed validity. Dense meshes are reconstructed only in memory.'})
                if args.mode=='depth':
                    entry={'sample_id':row['sample_id']} if args.depth_from_raw else row
                    log.write(json.dumps({**entry,'depth_cache':str(depth_path),'metadata':str(meta_path)})+'\n');log.flush();success+=1
                    print(f'Prepared depth {success}/{len(rows)}: {row["sample_id"]}',flush=True)
                    continue
                correspondence_identity={'geometry_id':gid,'camera_digest':camera_digest(record),
                            'candidate_config':candidate_cfg,'correspondence_schema':3}
                if any('start_frame' in s for s in source['streams'].values()):
                    correspondence_identity['latent_fingerprint']=record['fingerprint']
                cid=digest(correspondence_identity)
                correspondence=cache_path(root/'correspondence'/cid[:2]/f'{cid}.pt')
                coverage=cache_path(root/'coverage'/cid[:2]/f'{cid}.json')
                correspondence_payload=None
                if not correspondence.exists():
                    meshes=meshes_from_depth_cache(payload,scale,config['edge_threshold'])
                    scene=SurfaceScene(meshes)
                    directions,stats=build_surface_centers(scene,cameras,scale,config)
                    data={d:{s:tensors(compact_source(v))
                             for s,v in src.items()} for d,src in directions.items()}
                    correspondence_payload={'schema':3,'representation':'surface_centers_v2',
                        'architecture':VERSION,'sample_id':row['sample_id'],
                        'latent_fingerprint':record['fingerprint'],'camera_digest':camera_digest(record),
                        'candidate_config':candidate_cfg,'directions':data,'geometry_id':gid}
                    atomic_cache_torch(correspondence,correspondence_payload)
                    atomic_cache_json(coverage,stats)
                if correspondence_payload is None:
                    correspondence_payload=torch.load(correspondence,map_location='cpu',weights_only=True)
                validate_geometry(record,correspondence_payload,config)
                log.write(json.dumps({'sample_id':row['sample_id'],'cache':str(cache),'geometry':str(correspondence),
                                      'depth_cache':str(depth_path),'metadata':str(meta_path),
                                      'latent_fingerprint':record['fingerprint']})+'\n');log.flush();success+=1
                print(f'Prepared {row["sample_id"]}: {correspondence}',flush=True)
            except Exception as exc:
                failures.append({'sample_id':row['sample_id'],'error':str(exc)})
                print(f'FAILED {row["sample_id"]}: {exc}',flush=True)
    failure_report=str(out)+'.failures.json'
    atomic_json(failure_report,failures)
    if failures:
        print(f'Prepared {success}/{len(rows)}. Failures: {len(failures)}. Report: {failure_report}')
        raise SystemExit(1)
    print(f'Prepared {success}/{len(rows)}. Failures: 0. Empty report: {failure_report}')

if __name__=='__main__':main()
