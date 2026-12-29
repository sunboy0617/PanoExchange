import torch
from torch import nn
import torch.nn.functional as F


class RayAttention(nn.Module):
    """Geometry-conditioned soft attention; not a depth-based correspondence."""
    def __init__(self, dim, width=256, heads=4, kv_grid=(8, 16)):
        super().__init__()
        if width % heads:
            raise ValueError("attention width must divide heads")
        self.heads, self.kv_grid = heads, tuple(kv_grid)
        self.norm = nn.LayerNorm(dim)
        self.geometry = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))
        self.q, self.k, self.v = (nn.Linear(dim, width) for _ in range(3))
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def pool(self, x, g, hw):
        b, f, n, d = x.shape
        h, w = hw
        ph, pw = min(h, self.kv_grid[0]), min(w, self.kv_grid[1])
        def pool_one(v):
            c = v.shape[-1]
            v = v.reshape(b*f, h, w, c).permute(0, 3, 1, 2)
            return F.adaptive_avg_pool2d(v, (ph, pw)).flatten(2).transpose(1, 2).reshape(b, f, ph*pw, c)
        g = pool_one(g)
        g = torch.cat((g[..., :3], F.normalize(g[..., 3:], dim=-1)), -1)
        return pool_one(x), g

    def forward(self, query, qgeom, sources):
        # Each timestamp exchanges only spatial tokens; temporal modeling stays in Wan.
        b, f, n, _ = query.shape
        xs, gs = zip(*(self.pool(x, g, hw) for x, g, hw in sources))
        source, sgeom = torch.cat(xs, 2), torch.cat(gs, 2)
        q = self.q(self.norm(query)) + self.geometry(qgeom.to(query.dtype))
        k = self.k(self.norm(source)) + self.geometry(sgeom.to(source.dtype))
        v = self.v(self.norm(source))
        def split(x):
            return x.reshape(b*f, x.shape[2], self.heads, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(q), split(k), split(v))
        y = y.transpose(1, 2).reshape(b, f, n, -1)
        return self.out(y)


class PanoExchange(nn.Module):
    def __init__(self, dim, **kwargs):
        super().__init__()
        self.write = RayAttention(dim, **kwargs)
        self.read = RayAttention(dim, **kwargs)

    def forward(self, features, geometry, grids):
        a, b, p = (features[k] for k in ("a", "b", "pano"))
        p = p + self.write(p, geometry["pano"], [(a, geometry["a"], grids["a"]), (b, geometry["b"], grids["b"])])
        a = a + self.read(a, geometry["a"], [(p, geometry["pano"], grids["pano"])])
        b = b + self.read(b, geometry["b"], [(p, geometry["pano"], grids["pano"])])
        return {"a": a, "b": b, "pano": p}
