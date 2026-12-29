"""Output locations. Migration defaults never write into source workspaces."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUTPUT_ROOT=Path(os.environ.get('PANOEXCHANGE_OUTPUT_ROOT',ROOT/'outputs')).expanduser().resolve()
CACHE_ROOT=Path(os.environ.get('PANOEXCHANGE_CACHE_ROOT',ROOT/'cache')).expanduser().resolve()
def _within(path,root):
 p=Path(path).expanduser().resolve()
 if p==root or root in p.parents:return p
 raise ValueError(f'Output must be inside {root}; got {p}. Configure the output/cache root explicitly.')
def owned_path(path):return _within(path,OUTPUT_ROOT)
def cache_path(path):return _within(path,CACHE_ROOT)
