"""Local feature reads from cached surface correspondences, with legacy null or candidate-only attention."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from panoexchange.stage2.wan.candidates import sample_map, duplicate_log_count
from .common import DIRECTIONS, STREAMS

class PointCloudLocalRead(nn.Module):
    def __init__(self, dim, config):
        super().__init__()
        self.width = int(config['exchange_width'])
        self.heads = int(config['exchange_heads'])
        self.chunk = int(config.get('query_chunk_size', 128))
        self.surfaces = int(config['max_surfaces'])
        self.grid_size = int(config.get('local_grid_size', 5))
        self.radius = float(config.get('local_grid_radius', 1.0))
        self.candidates_per_surface = self.grid_size * self.grid_size
        self.offset_bound = float(config.get('offset_bound', .25))
        if self.width % self.heads or self.chunk < 1 or self.surfaces not in (1, 2):
            raise ValueError('Invalid point-cloud exchange configuration')
        if (self.grid_size < 1 or self.grid_size % 2 != 1 or self.radius < 0
                or (self.grid_size > 1 and self.radius == 0)
                or not 0 <= self.offset_bound <= .5):
            raise ValueError('Invalid feature-cell neighborhood/offset radius')
        self.norm = nn.LayerNorm(dim)
        self.q, self.k, self.v = (nn.Linear(dim, self.width) for _ in range(3))
        # Relative position, surface confidence, log projected depth and noise.
        # The MLP is shared by every candidate, so grid size never changes the
        # trainable parameter count.
        self.bias = nn.Sequential(nn.Linear(5,32), nn.SiLU(), nn.Linear(32,self.heads))
        nn.init.zeros_(self.bias[-1].weight); nn.init.zeros_(self.bias[-1].bias)
        self.read_mode = config.get("read_mode", "legacy_null")
        if self.read_mode == "legacy_null":
            self.null_key = nn.Parameter(torch.randn(self.heads,self.width//self.heads)*.02)
            self.null_bias = nn.Parameter(torch.zeros(self.heads))
            self.gate = nn.Linear(dim+1, 1)
        elif self.read_mode == "candidate_conf":
            self.gate = nn.Linear(1, 1)
        elif self.read_mode == "candidate_head":
            # Independent affine gate on [normalized query, confidence, noise, best match].
            self.head_gate_weight = nn.Parameter(torch.zeros(self.heads, self.width // self.heads + 3))
            self.head_gate_bias = nn.Parameter(torch.zeros(self.heads))
        elif self.read_mode not in ("candidate_fixed", "candidate_only"):
            raise ValueError(f"Unknown read_mode: {self.read_mode}")
        if self.read_mode in ("legacy_null", "candidate_conf"):
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.out = nn.Linear(self.width,dim,bias=False)
        nn.init.zeros_(self.out.weight)
        axis=torch.linspace(-self.radius,self.radius,self.grid_size)
        relative=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1)[...,[1,0]].reshape(-1,2)
        self.register_buffer('relative_template',relative,persistent=False)
        mode=config.get('local_offsets','fixed')
        if mode not in ('fixed','learned_bounded'): raise ValueError(mode)
        # Predict one shared correction per surface center, not one parameterized
        # branch per grid point.  3x3/5x5/7x7 therefore share checkpoint shapes.
        self.offset = nn.Linear(dim, self.surfaces*2) if mode=='learned_bounded' else None
        if self.offset is not None:
            nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)
        self.capture_diagnostics=False
        self.last_matches=None

    @staticmethod
    def diagnostic_query_ids(query_hw, count, device):
        if query_hw is None:
            return torch.linspace(0,count-1,min(32,count),device=device).round().long().unique()
        h,w=(int(query_hw[0]),int(query_hw[1]))
        targets=((.50,.50),(.42,.50),(.58,.50),(.50,.42),(.50,.58),
                 (.42,.42),(.58,.42),(.42,.58),(.58,.58))
        values=[]
        for x,y in targets:
            ix=min(w-1,max(0,round(x*w-.5)));iy=min(h-1,max(0,round(y*h-.5)))
            index=iy*w+ix
            if index<count and index not in values:values.append(index)
        return torch.tensor(values,device=device,dtype=torch.long)

    def forward(self, query, sources, geometry, sigma, query_hw=None, center_only=False,
                force_candidates=False):
        # geometry: source-key -> [B,T,Q,S,...] projected surface centers.
        # The local SxK sampling grid is constructed online below.
        b,t,n,_=query.shape
        normalized=self.norm(query)
        queries=self.q(normalized)
        sn=torch.as_tensor(sigma,device=query.device).float().reshape(-1)
        if sn.numel()==1: sn=sn.expand(b)
        sn=sn[:,None].expand(b,t).clone(); sn[:,0]=0
        projected=[]
        for name,feat,hw in sources:
            h,w=hw
            x=self.norm(feat)
            projected.append((name,torch.cat((self.k(x),self.v(x)),-1).reshape(b,t,h,w,2*self.width),hw))
        relative_template=(self.relative_template.new_zeros((1,2))
                           if center_only else self.relative_template)
        candidates_per_surface=int(relative_template.shape[0])
        chunks=[]; metrics=[]; captures=[]
        ids=self.diagnostic_query_ids(query_hw,n,query.device)
        for start in range(0,n,self.chunk):
            end=min(start+self.chunk,n); nq=end-start
            keys=[]; values=[]; biases=[]; validities=[]; coords=[]
            anchor_confidences = []
            for name,kv,hw in projected:
                g=geometry[name]
                center=g['center_grid'][:,:,start:end].float()  # B,T,Q,S,2
                valid_center=(g['valid'][:,:,start:end].bool()
                              & g['visible'][:,:,start:end].bool())
                conf_center=g['confidence'][:,:,start:end].float()
                depth_center=g['projected_depth'][:,:,start:end].float()
                if self.offset is not None:
                    shift=torch.tanh(self.offset(normalized[:,:,start:end])).reshape(b,t,nq,self.surfaces,2)
                    center=center+shift.float()*self.offset_bound*center.new_tensor([2/hw[1],2/hw[0]])
                relative=relative_template.to(center)
                normalized_offset=relative*center.new_tensor([2/hw[1],2/hw[0]])
                grid=center.unsqueeze(-2)+normalized_offset.reshape(1,1,1,1,-1,2)
                valid=valid_center.unsqueeze(-1).expand(*valid_center.shape,candidates_per_surface)
                conf=conf_center.unsqueeze(-1).expand_as(valid)
                depth=depth_center.unsqueeze(-1).expand_as(conf)
                if name=='pano':
                    grid=torch.stack((torch.remainder(grid[...,0]+1,2)-1,grid[...,1]),-1)
                    valid=valid & (grid[...,1].abs()<=1)
                else: valid=valid & (grid.abs()<=1).all(-1)
                if self.read_mode in ("candidate_conf", "candidate_head"):
                    # Count an anchor only if at least one sampled pixel survived.
                    anchor_confidences.append(conf_center.masked_fill(~valid.any(-1), 0).amax(-1))
                grid=grid.flatten(3,4); valid=valid.flatten(3,4); conf=conf.flatten(3,4)
                depth=depth.flatten(3,4)
                kk,vv=sample_map(kv,grid,name=='pano').chunk(2,-1)
                rel=relative.reshape(1,1,1,1,candidates_per_surface,2).expand(
                    b,t,nq,self.surfaces,candidates_per_surface,2).flatten(3,4)
                noise=sn[:,:,None,None].expand_as(conf)
                f=torch.stack((rel[...,0],rel[...,1],conf,torch.log1p(depth.clamp_min(0)),noise),-1)
                density=duplicate_log_count(grid,valid,hw,name=='pano')
                bias=self.bias(f.to(query.dtype)).float()+conf.clamp_min(1e-6).log()[...,None]-density[...,None]
                keys.append(kk); values.append(vv); biases.append(bias); validities.append(valid); coords.append(grid)
            kk=torch.cat(keys,3).reshape(b,t,nq,-1,self.heads,self.width//self.heads)
            vv=torch.cat(values,3).reshape_as(kk)
            valid=torch.cat(validities,3)
            q=F.layer_norm(queries[:,:,start:end].reshape(b,t,nq,self.heads,-1).float(),(self.width//self.heads,))
            kk=F.layer_norm(kk.float(),(self.width//self.heads,))
            logits=(q.unsqueeze(3)*kk).sum(-1)/math.sqrt(self.width//self.heads)
            if self.read_mode == "candidate_head":
                best_match = logits.masked_fill(~valid[..., None], float('-inf')).amax(dim=3)
            logits=(logits+torch.cat(biases,3)).masked_fill(~valid[...,None],float('-inf'))
            if self.read_mode == "legacy_null" and not force_candidates:
                nk=F.layer_norm(self.null_key.float(),(self.width//self.heads,))
                null=((q*nk).sum(-1)/math.sqrt(self.width//self.heads)+self.null_bias).unsqueeze(3)
                weights=torch.softmax(torch.cat((logits,null),3),3)
                gate=torch.sigmoid(self.gate(torch.cat((normalized[:,:,start:end],sn[:,:,None,None].expand(b,t,nq,1).to(query.dtype)),-1)))
                candidate_weights = weights[:,:,:,:-1]
                coverage_stat = weights[:,:,:,-1].mean()
            else:
                has_candidate = valid.any(dim=3, keepdim=True)
                # Avoid an all -inf softmax; zero its entire row afterwards.
                safe_logits = logits.masked_fill(~has_candidate[..., None], 0)
                candidate_weights = safe_logits.softmax(dim=3).masked_fill(~valid[..., None], 0)
                if force_candidates and self.read_mode == "legacy_null":
                    # Causal inference ablation: remove null from this direction,
                    # while retaining the checkpoint's learned target/noise gate.
                    gate=torch.sigmoid(self.gate(torch.cat((normalized[:,:,start:end],sn[:,:,None,None].expand(b,t,nq,1).to(query.dtype)),-1)))
                    gate = gate * has_candidate
                elif self.read_mode == "candidate_head":
                    best_match = best_match.masked_fill(~has_candidate, 0)
                    conf = torch.stack(anchor_confidences, -1).amax(-1, keepdim=True)
                    cues = torch.stack((conf.expand_as(best_match),
                                        sn[:, :, None, None].expand_as(best_match),
                                        best_match), dim=-1)
                    gate_input = torch.cat((q, cues), dim=-1)
                    gate_logits = (gate_input * self.head_gate_weight).sum(-1) + self.head_gate_bias
                    gate = gate_logits.sigmoid() * has_candidate
                elif self.read_mode == "candidate_conf":
                    confidence = torch.stack(anchor_confidences, -1).amax(-1, keepdim=True)
                    gate = self.gate(confidence.to(query.dtype)).sigmoid() * has_candidate
                elif self.read_mode == "candidate_fixed":
                    gate = has_candidate.to(query.dtype) * 0.5
                else:
                    gate = None
                coverage_stat = (~has_candidate).float().mean()
            head_messages = (candidate_weights.unsqueeze(-1) * vv.float()).sum(3)
            if self.read_mode == "candidate_head":
                message = (gate.unsqueeze(-1) * head_messages).flatten(-2)
                update = self.out(message.to(query.dtype))
            elif gate is None:
                update = self.out(head_messages.flatten(-2).to(query.dtype))
            else:
                update = gate * self.out(head_messages.flatten(-2).to(query.dtype))
            chunks.append(update)
            read_stat = has_candidate.float().mean() if gate is None else gate.mean().detach()
            metrics.append(torch.stack((coverage_stat.detach(), read_stat, valid.float().mean()))*nq)
            if self.capture_diagnostics and not self.training:
                sel=ids[(ids>=start)&(ids<end)]-start
                if sel.numel():
                    base_rms=query[:,:,start:end].float().pow(2).mean(-1).sqrt().clamp_min(1e-8)
                    update_ratio=(update.float().pow(2).mean(-1).sqrt()/base_rms)
                    captures.append({'query_indices':(sel+start).cpu(),
                        'candidate_grid':torch.cat(coords,3)[:,:,sel].detach().cpu(),
                        'candidate_weight':candidate_weights[:,:,sel].detach().cpu(),
                        'candidate_valid':valid[:,:,sel].detach().cpu(),
                        'update_ratio':update_ratio[:,:,sel].detach().cpu()})
                    if gate is not None:
                        captures[-1]["gate"] = gate[:,:,sel].detach().cpu()
                    if self.read_mode == "legacy_null" and not force_candidates:
                        captures[-1]["null_weight"] = weights[:,:,sel,-1].detach().cpu()
        self.last_matches=None
        if captures:
            self.last_matches={'read_mode':self.read_mode, 'force_candidates':bool(force_candidates),
                'source_names':[s[0] for s in sources],
                'grid_size':1 if center_only else self.grid_size,
                'grid_radius':0.0 if center_only else self.radius,
                'center_only':bool(center_only),
                'candidates_per_source':self.surfaces*candidates_per_surface,
                **{k:torch.cat([c[k] for c in captures],0 if k=='query_indices' else 2) for k in captures[0]}}
        return torch.cat(chunks,2),sum(metrics)/n

class PointCloudPanoExchange(nn.Module):
    def __init__(self,dim,config):
        super().__init__()
        self.write=PointCloudLocalRead(dim,config)
        self.read=PointCloudLocalRead(dim,config)
        self.capture_diagnostics=False
        self.last_matches={}
        # Inference-only causal diagnostic controls.  They are deliberately
        # plain Python values, so checkpoint/state-dict shapes stay unchanged.
        self.direction_scales={direction:1.0 for direction in DIRECTIONS}
        self.center_only_directions=set()
        self.force_candidate_directions=set()

    def forward(self,features,geometry,grids,timestep):
        results={}; stats={}; self.last_matches={}
        for direction,(target,sources) in DIRECTIONS.items():
            reader=self.write if target=='pano' else self.read
            reader.capture_diagnostics=self.capture_diagnostics
            update,s=reader(features[target],[(k,features[k],grids[k]) for k in sources],
                            geometry[direction],timestep/1000.,grids[target],
                            center_only=direction in self.center_only_directions,
                            force_candidates=direction in self.force_candidate_directions)
            scale=float(self.direction_scales.get(direction,1.0))
            results[target]=features[target]+scale*update
            stats[target]=s
            if reader.last_matches is not None:
                matches=dict(reader.last_matches)
                matches['direction_scale']=scale
                matches['raw_update_ratio']=matches['update_ratio']
                matches['update_ratio']=matches['update_ratio']*abs(scale)
                self.last_matches[direction]=matches
        return results,torch.cat((stats['pano'], ((stats['a']+stats['b'])*.5 if len(STREAMS)==3 else torch.stack([stats[k] for k in STREAMS if k!='pano']).mean(0))))
