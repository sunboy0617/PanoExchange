"""Paths for one case; initialized by the CLI before importing phase engines."""
import hashlib,json,os
from pathlib import Path
from panoexchange.utils.paths import ROOT,owned_path,cache_path
from panoexchange.utils.settings import settings
from panoexchange.stage2.multiagent import streams
SETTINGS=settings()
STAGE1=Path(SETTINGS['stage1_checkpoint']);STAGE2=Path(SETTINGS['stage2_checkpoint'])
OUTPUT=None;CACHE=None
PHASES=('projection','stage1','encode','geometry','stage2')
def configure(output,cache,stage1=None,stage2=None):
 global OUTPUT,CACHE,STAGE1,STAGE2
 OUTPUT=owned_path(output);CACHE=cache_path(cache)
 if stage1:STAGE1=Path(stage1).resolve()
 if stage2:STAGE2=Path(stage2).resolve()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def stamp(p):
 p=Path(p);s=p.stat();return [str(p.resolve()),s.st_size,s.st_mtime_ns]
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def paths(case):
 sid=case['sample_id'];v=(OUTPUT/sid).resolve();c=(CACHE/sid).resolve()
 if not v.is_relative_to(OUTPUT) or not c.is_relative_to(CACHE):raise ValueError('Unsafe sample_id')
 v.mkdir(parents=True,exist_ok=True);c.mkdir(parents=True,exist_ok=True)
 return v,c,v/'status'
