"""Select the number of synchronized agents once per inference process.

Learned module names/weights remain unchanged. N-agent training is not exposed.
"""
import importlib
_ACTIVE=None
def streams(n):
 if n not in (2,3,4):raise ValueError('Supported agent counts: 2, 3, 4')
 return tuple('abcd'[:n])+('pano',)
def install(n):
 global _ACTIVE
 if _ACTIVE is not None and _ACTIVE!=n:raise RuntimeError('Use a separate process for a different agent count')
 names=streams(n);agents=names[:-1]
 directions={k+'_reads_pano':(k,('pano',)) for k in agents};directions['pano_reads_agents']=('pano',agents)
 modules=['wan.geometry','wan.data','exchange.common','exchange.geometry','exchange.center_geometry','exchange.data','exchange.model','exchange.pipeline','exchange.exchange']
 for name in modules:
  m=importlib.import_module('panoexchange.stage2.'+name)
  if hasattr(m,'STREAMS'):m.STREAMS=names
  if hasattr(m,'DIRECTIONS'):m.DIRECTIONS=directions
 _ACTIVE=n
 return names
def depth_backend(cfg):
 from .exchange.depth import DepthBackend
 return DepthBackend(cfg)
