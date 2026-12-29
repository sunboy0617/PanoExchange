import hashlib
import json
import os
from pathlib import Path

from panoexchange.utils.paths import ROOT, CACHE_ROOT as DATASET_CACHE_ROOT, owned_path, cache_path
VERSION = 'pointcloud_local_v2'
STREAMS = ('a', 'b', 'pano')
DIRECTIONS = {'a_reads_pano': ('a', ('pano',)),
              'b_reads_pano': ('b', ('pano',)),
              'pano_reads_agents': ('pano', ('a', 'b'))}

def atomic_json(path, value):
    path = owned_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)

def atomic_torch(path, value):
    import torch
    path = owned_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)

def atomic_cache_json(path, value):
    path = cache_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)

def atomic_cache_torch(path, value):
    import torch
    path = cache_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)

def read_rows(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    ids = [r['sample_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate sample IDs: {path}')
    return rows

def resolve_path(path, manifest):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (Path(manifest).resolve().parent / path).resolve()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def file_stamp(path):
    p = Path(path).resolve(); s = p.stat()
    return {'path': str(p), 'size': s.st_size, 'mtime_ns': s.st_mtime_ns}

def camera_digest(record):
    import numpy as np
    h = hashlib.sha256()
    h.update(str(record['translation_scale']).encode())
    for key in STREAMS:
        s = record['streams'][key]
        for name in ('c2w', 'K', 'frame_indices'):
            if name in s:
                x = s[name].detach().cpu().numpy() if hasattr(s[name], 'detach') else np.asarray(s[name])
                h.update(name.encode()); h.update(np.asarray(x, dtype=np.float64).tobytes())
        h.update(json.dumps([s['image_hw'], s['latent_shape']]).encode())
    return h.hexdigest()

