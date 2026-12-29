"""Explicit local asset settings; no machine-specific paths in public configs."""
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def settings():
 p=Path(os.environ.get('PANOEXCHANGE_SETTINGS',ROOT/'.local/runtime.json')).expanduser()
 if not p.is_file():raise FileNotFoundError(f'Copy configs/runtime.example.json to {p} and set local model paths.')
 return json.loads(p.read_text())
def activate_dependencies():
 # Only dependency locations, never the source MoVerse/PanoWorld application modules.
 s=settings();vendor=ROOT/'third_party'
 if str(vendor) not in sys.path:sys.path.insert(0,str(vendor))
 da=s.get('da3_source')
 if da and da not in sys.path:sys.path.insert(0,da)
 return s
def model_config(config):
 s=settings();c=dict(config)
 for k in ['pano_lora','pano_action','pov_control_checkpoint','perspective_base_checkpoint','da3_source','da3_model']:
  if k in s:c[k]=s[k]
 return c
