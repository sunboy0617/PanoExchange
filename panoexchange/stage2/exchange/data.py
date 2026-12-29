import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from panoexchange.stage2.wan.data import collate as legacy_collate, validate_record, validate_config
from .common import VERSION,DIRECTIONS,read_rows,resolve_path,camera_digest
from .compact import FIELDS

def validate_geometry(record,geometry,config):
    if (geometry.get('schema')!=3 or geometry.get('representation')!='surface_centers_v2'
            or geometry.get('architecture')!=VERSION):
        raise ValueError('Wrong point-cloud geometry schema; regenerate correspondence sidecars (DA3 depth caches remain reusable)')
    if record['sample_id']!=geometry['sample_id'] or camera_digest(record)!=geometry['camera_digest']:
        raise ValueError('Geometry sample/camera mismatch')
    if record.get('fingerprint')!=geometry['latent_fingerprint']:
        raise ValueError('Latent cache fingerprint mismatch')
    # Online grid size/radius and learned center offsets intentionally do not
    # participate in this check: the same center cache supports all of them.
    for key in ('max_surfaces','visibility_abs_m','visibility_rel','edge_threshold'):
        if geometry['candidate_config'][key]!=config[key]:raise ValueError(f'Candidate config mismatch: {key}')
    for direction,(target,sources) in DIRECTIONS.items():
        shape=record['streams'][target]['latent_shape'];t=shape[1];q=(shape[-2]//2)*(shape[-1]//2)
        for source in sources:
            g=geometry['directions'][direction][source]
            base=(t,q,int(config['max_surfaces']))
            if set(g) != set(FIELDS):
                raise ValueError(f'Bad geometry fields: {direction}/{source}: {sorted(g)}')
            if (tuple(g['center_grid'].shape)!=base+(2,) or tuple(g['valid'].shape)!=base
                    or tuple(g['visible'].shape)!=base or tuple(g['confidence'].shape)!=base
                    or tuple(g['projected_depth'].shape)!=base):
                raise ValueError(f'Bad geometry shape: {direction}/{source}')
            if (not torch.isfinite(g['center_grid']).all() or not torch.isfinite(g['confidence']).all()
                    or not torch.isfinite(g['projected_depth']).all()):raise ValueError('Nonfinite geometry')
            if ((g['confidence']<0)|(g['confidence']>1)).any():raise ValueError('Invalid confidence')
            if (g['projected_depth']<0).any():raise ValueError('Invalid projected depth')
            if (g['visible'] & ~g['valid']).any():raise ValueError('Visible geometry must be projection-valid')

class CachedDataset(Dataset):
    def __init__(self,manifest,config=None,training=True):
        self.manifest=Path(manifest).resolve();self.rows=read_rows(manifest);self.config=config;self.training=training
        if not self.rows:raise ValueError('Empty point-cloud manifest')
        for r in self.rows:
            for key in ('cache','geometry'):
                if not resolve_path(r[key],manifest).is_file():raise FileNotFoundError(r[key])
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        x=torch.load(resolve_path(row['cache'],self.manifest),map_location='cpu',weights_only=True)
        validate_record(x,training=self.training)
        if x['sample_id']!=row['sample_id']:raise ValueError('Manifest/cache sample mismatch')
        if self.config:validate_config(x,self.config)
        g=torch.load(resolve_path(row['geometry'],self.manifest),map_location='cpu',weights_only=True)
        validate_geometry(x,g,self.config)
        x['pointcloud_geometry']=g['directions']
        if not self.training:
            for s in x['streams'].values():s.pop('target',None)
        return x

def collate(records):
    batch=legacy_collate(records)
    batch['pointcloud_geometry']={}
    for direction,(_,sources) in DIRECTIONS.items():
        batch['pointcloud_geometry'][direction]={}
        for source in sources:
            compact={k:torch.stack([r['pointcloud_geometry'][direction][source][k] for r in records])
                     for k in records[0]['pointcloud_geometry'][direction][source]}
            batch['pointcloud_geometry'][direction][source]=compact
    return batch
