import math
import torch
from torch import nn
import torch.nn.functional as F
from .candidates import project_candidates, sample_map, range_samples, pano_reference, duplicate_log_count


class CandidateRead(nn.Module):
    """Query-centred positive range hypotheses, one shared null candidate.

    Key/value projections precede sampling, avoiding [Q,K,backbone_dim] tensors.
    Per-query chunking bounds intermediate memory. Null value is exactly zero.
    """
    def __init__(self, dim, width, heads, near_m, far_m, samples, chunk_size):
        super().__init__()
        if not (0 < near_m < far_m) or samples < 2 or chunk_size < 1 or width % heads:
            raise ValueError("Invalid geometric candidate configuration")
        self.heads, self.width, self.chunk_size = heads, width, chunk_size
        self.norm = nn.LayerNorm(dim)
        self.q, self.k, self.v = (nn.Linear(dim,width) for _ in range(3))
        self.bias = nn.Sequential(nn.Linear(5,32),nn.SiLU(),nn.Linear(32,heads))
        self.null_key = nn.Parameter(torch.randn(heads, width//heads)*.02)
        self.null_bias = nn.Parameter(torch.zeros(heads))
        self.gate = nn.Linear(dim+1,1)
        self.out = nn.Linear(width,dim,bias=False)
        nn.init.zeros_(self.bias[-1].weight)
        nn.init.zeros_(self.bias[-1].bias)
        # Nonzero sigmoid gate; only output projection is zero-initialized.
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.out.weight)
        self.register_buffer("ranges_m",torch.logspace(math.log10(near_m),math.log10(far_m),samples),persistent=False)
        self.capture_diagnostics = False
        self.last_matches = None

    def forward(self, query, qgeom, sources, sigma, translation_scale):
        # sources: (feature [B,T,N,D], grid H/W, source camera, projection kind).
        b,t,n,_ = query.shape
        normalized = self.norm(query)
        queries = self.q(normalized)
        projected = []
        for feature,hw,camera,kind in sources:
            feat = self.norm(feature)
            h,w = hw
            kv = torch.cat((self.k(feat),self.v(feat)),-1).reshape(b,t,h,w,2*self.width)
            projected.append((kv,camera,kind,hw))
        sigma = sigma.float().reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(b)
        if sigma.numel() != b:
            raise ValueError("Noise level must be scalar or per sample")
        frame_sigma = sigma[:,None].expand(b,t).clone()
        frame_sigma[:,0] = 0  # fused initial images are clean in all three streams
        pieces, statistics, captures = [], [], []
        self.last_matches = None
        for start in range(0,n,self.chunk_size):
            end = min(n,start+self.chunk_size)
            g = qgeom[:,:,start:end]
            points,ranges = range_samples(g,self.ranges_m,translation_scale)
            keys,values,biases,valids,positions = [],[],[],[],[]
            for kv,cam,kind,hw in projected:
                grid,valid,source_dir,source_range = project_candidates(points,cam,kind)
                sampled_k,sampled_v = sample_map(kv,grid,kind=="pano").chunk(2,-1)
                # Explicit relative geometry plus noise level, all dimensionless.
                query_dir = g[...,3:].float().unsqueeze(-2)
                cosine = (query_dir*source_dir).sum(-1)
                baseline = torch.linalg.vector_norm(g[...,:3].float()-cam["c2w"][...,:3,3][:,:,None].float(),dim=-1)
                relative = torch.stack((
                    torch.log(self.ranges_m/self.ranges_m[0])[None,None,None,:].expand_as(cosine),
                    cosine, (baseline[...,None]/ranges).clamp_max(100),
                    torch.log((source_range/ranges).clamp(1e-4,1e4)),
                    frame_sigma[:,:,None,None].expand_as(cosine)), -1)
                keys.append(sampled_k); values.append(sampled_v)
                density = duplicate_log_count(grid,valid,hw,kind=="pano")
                biases.append(self.bias(relative.to(query.dtype))-density[...,None])
                valids.append(valid)
                positions.append(grid)
            kk,vv = torch.cat(keys,3),torch.cat(values,3)
            valid = torch.cat(valids,3)
            bias = torch.cat(biases,3)
            nq, nc = end-start,kk.shape[3]
            q = queries[:,:,start:end].reshape(b,t,nq,self.heads,-1)
            kk = kk.reshape(b,t,nq,nc,self.heads,-1)
            vv = vv.reshape(b,t,nq,nc,self.heads,-1)
            # Per-head Q/K normalization, including the learned null key.
            q = F.layer_norm(q.float(), (q.shape[-1],))
            kk = F.layer_norm(kk.float(), (kk.shape[-1],))
            logits = (q.float().unsqueeze(3)*kk.float()).sum(-1)/math.sqrt(self.width/self.heads)
            logits = (logits+bias.float()).masked_fill(~valid[...,None],float("-inf"))
            nk = F.layer_norm(self.null_key.float(), (self.null_key.shape[-1],))
            null = ((q*nk).sum(-1)/math.sqrt(self.width/self.heads)+self.null_bias).unsqueeze(3)
            weights = torch.softmax(torch.cat((logits,null),3),dim=3)
            message = (weights[:,:,:,:-1].unsqueeze(-1)*vv.float()).sum(3).flatten(-2)
            sn = frame_sigma[:,:,None,None].expand(b,t,nq,1).to(query.dtype)
            gate = torch.sigmoid(self.gate(torch.cat((normalized[:,:,start:end],sn),-1)))
            pieces.append(gate*self.out(message.to(query.dtype)))
            # Detached diagnostics; no entropy/null penalties without correspondence labels.
            statistics.append(torch.stack((weights[:,:,:,-1].detach().mean(),gate.detach().mean(),
                                            valid.float().mean())) * nq)
            if self.capture_diagnostics and not self.training:
                # Uniformly cover the flattened spatial grid.  The old modulo
                # stride could alias with the grid width (for example a stride
                # of 13 on a 26-column POV grid only sampled two columns).
                # Retain all candidate probabilities for these bounded queries
                # so diagnostics can render an actual epipolar attention map.
                diagnostic_ids = torch.linspace(
                    0, n-1, min(32,n), device=query.device
                ).round().long().unique()
                selected_ids = diagnostic_ids[
                    (diagnostic_ids >= start) & (diagnostic_ids < end)
                ]
                chosen = selected_ids-start
                if chosen.numel():
                    ww = weights[:,:,chosen,:-1].detach()
                    top_weight, index = ww.topk(min(4,nc),dim=3)
                    uv = torch.cat(positions,3)[:,:,chosen]
                    uv = uv.unsqueeze(-2).expand(-1,-1,-1,-1,self.heads,-1)
                    top_uv = uv.gather(3,index[...,None].expand(*index.shape,2))
                    captures.append({"query_index":selected_ids.cpu(),
                        "source_index":(index//self.ranges_m.numel()).cpu(),
                        "range_index":(index%self.ranges_m.numel()).cpu(),
                        "source_grid":top_uv.detach().cpu(),"weight":top_weight.cpu(),
                        "candidate_grid":torch.cat(positions,3)[:,:,chosen].detach().cpu(),
                        "candidate_weight":ww.cpu(),
                        "candidate_valid":valid[:,:,chosen].detach().cpu(),
                        "null_weight":weights[:,:,chosen,-1].detach().cpu(),
                        "gate":gate[:,:,chosen].detach().cpu(),
                        "valid":valid[:,:,chosen].detach().cpu()})
        if captures:
            self.last_matches = {"source_names":[s[3] for s in sources],
                "query_indices":torch.cat([x["query_index"] for x in captures]),
                **{key:torch.cat([x[key] for x in captures],dim=2) for key in captures[0] if key!="query_index"}}
        return torch.cat(pieces,2),sum(statistics)/n


class GeometricPanoExchange(nn.Module):
    def __init__(self, dim, config):
        super().__init__()
        kw = dict(width=config["exchange_width"],heads=config["exchange_heads"],
            near_m=config["candidate_near_m"],far_m=config["candidate_far_m"],
            samples=config["candidate_samples"],chunk_size=config["candidate_chunk_size"])
        self.write,self.read = CandidateRead(dim,**kw),CandidateRead(dim,**kw)
        if config.get("global_exchange",False):
            raise ValueError("PanoExchange v2 uses geometric candidates only; set global_exchange: false")
        self.capture_diagnostics = False
        self.last_matches = {}

    def forward(self,features,geometry,grids,cameras,timestep):
        a,b,p = (features[k] for k in ("a","b","pano"))
        geometry,cameras = pano_reference(geometry,cameras)
        self.last_matches = {}
        self.write.capture_diagnostics = self.read.capture_diagnostics = self.capture_diagnostics
        scale = cameras["pano"]["translation_scale"]
        sigma = timestep/1000.0
        update,sw = self.write(p,geometry["pano"],[(a,grids["a"],cameras["a"],"a"),
            (b,grids["b"],cameras["b"],"b")],sigma,scale)
        result,stats = {"pano":p+update},[sw]
        if self.write.last_matches is not None:
            self.last_matches["pano_reads_agents"] = self.write.last_matches
        for key,x in (("a",a),("b",b)):
            update,sr = self.read(x,geometry[key],[(p,grids["pano"],cameras["pano"],"pano")],sigma,scale)
            result[key]=x+update
            stats.append(sr)
            if self.read.last_matches is not None:
                self.last_matches[f"{key}_reads_pano"] = self.read.last_matches
        # Separate write/read values: null probability, gate, geometric candidate validity.
        return result,torch.cat((stats[0],(stats[1]+stats[2])*.5))
