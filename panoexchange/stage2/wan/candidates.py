"""Depth-free candidate geometry. Hypothesized ranges are NOT estimated depth.

Rays and poses use the common frame documented in geometry.py. The input
translation_scale is model units / metre; candidate ranges are configured in metres.
"""
import torch
import torch.nn.functional as F


def pano_reference(geometry, cameras):
    """Per-timestamp rigid change of frame; preserves all baselines and rotations.

    Used only for spatial exchange. Original trajectories still drive Wan controls.
    """
    with torch.autocast(device_type=cameras["pano"]["c2w"].device.type,enabled=False):
        return _pano_reference_fp32(geometry,cameras)


def _pano_reference_fp32(geometry,cameras):
    reference = cameras["pano"]["c2w"].float()
    rt = reference[..., :3, :3].transpose(-1, -2)
    origin = reference[..., :3, 3]
    gs, cs = {}, {}
    for key, cam in cameras.items():
        pose = cam["c2w"].float()
        relative = torch.zeros_like(pose)
        relative[..., :3, :3] = rt @ pose[..., :3, :3]
        relative[..., :3, 3] = (rt @ (pose[..., :3, 3]-origin).unsqueeze(-1)).squeeze(-1)
        relative[..., 3, 3] = 1
        cs[key] = {**cam, "c2w": relative}
        g = geometry[key].float()
        o = torch.einsum("btij,btnj->btni", rt, g[..., :3]-origin[:, :, None])
        d = torch.einsum("btij,btnj->btni", rt, g[..., 3:])
        gs[key] = torch.cat((o, F.normalize(d, dim=-1)), -1)
    return gs, cs


def duplicate_log_count(grid, valid, hw, periodic=False, tolerance=.25):
    """Density correction for candidates within tolerance source-feature pixels.

    Applied separately per source: two agents remain distinct observations.
    No hard quantization or candidate deletion; -log(count) offsets repeated keys.
    """
    h, w = hw
    delta = (grid.unsqueeze(-2)-grid.unsqueeze(-3)).abs()
    dx = delta[..., 0]
    if periodic:
        dx = torch.remainder(dx, 2.)
        dx = torch.minimum(dx, 2.-dx)
    distance = torch.maximum(dx*w/2, delta[..., 1]*h/2)
    count = ((distance <= tolerance) & valid.unsqueeze(-2)).sum(-1).clamp_min(1)
    return count.float().log()


def project_candidates(points, camera, kind):
    """World [B,T,Q,K,3] -> normalized image coordinates and geometric validity.

    Validity means in front/in bounds, NOT unoccluded. No future depth is used.
    ERP longitude wraps periodically, POV uses optical RDF coordinates.
    """
    with torch.autocast(device_type=points.device.type, enabled=False):
        pose = camera["c2w"].float()
        delta = points.float() - pose[..., :3, 3][:, :, None, None]
        local = torch.einsum("btji,btqkj->btqki", pose[..., :3, :3], delta)
        distance = torch.linalg.vector_norm(local, dim=-1)
        valid = torch.isfinite(local).all(-1) & (distance > 1e-6)
        if kind == "pano":
            lon = torch.atan2(-local[..., 1], -local[..., 0])
            lat = torch.atan2(-local[..., 2], torch.linalg.vector_norm(local[..., :2], dim=-1))
            grid = torch.stack((lon/torch.pi, -2*lat/torch.pi), -1)
        else:
            K = camera["K"].float()
            if K.ndim == 3:
                K = K[:, None].expand(-1, pose.shape[1], -1, -1)
            uv = torch.einsum("btij,btqkj->btqki", K, local)
            depth = local[..., 2]
            uv = uv[..., :2] / uv[..., 2:].clamp_min(1e-6)
            h,w = camera["image_hw"]
            grid = torch.stack((2*uv[..., 0]/w-1, 2*uv[..., 1]/h-1), -1)
            valid = valid & (depth > 1e-6) & (grid.abs() <= 1).all(-1)
        # Invalid samples still go through grid_sample; ensure no NaNs/Infs there.
        grid = torch.nan_to_num(grid, nan=0., posinf=2., neginf=-2.).clamp(-2,2)
        direction = F.normalize(delta, dim=-1)
    return grid, valid, direction, distance


def sample_map(features, grid, periodic=False):
    """B,T,H,W,C feature map -> B,T,Q,K,C; periodic bilinear ERP seam.

    Compute sampling in fp32 (including CPU tests); cast back after interpolation.
    """
    b,t,h,w,c = features.shape
    q,k = grid.shape[2:4]
    with torch.autocast(device_type=features.device.type, enabled=False):
        x = features.float().reshape(b*t,h,w,c).permute(0,3,1,2)
        g = grid.float().reshape(b*t,q,k,2)
        if periodic:
            x = torch.cat((x[..., -1:],x,x[..., :1]),-1)
            gx = torch.remainder(g[..., 0]+1,2)-1
            # align_corners=False: original pixel-centre coordinate shifted by 1.
            g = torch.stack((gx*w/(w+2),g[..., 1]),-1)
        y = F.grid_sample(x,g,mode="bilinear",padding_mode="border",align_corners=False)
        y = y.permute(0,2,3,1).reshape(b,t,q,k,c)
    return y.to(features.dtype)


def range_samples(geometry, ranges_m, translation_scale):
    b = geometry.shape[0]
    scale = translation_scale.float().reshape(b,1,1,1)
    ranges = ranges_m.to(geometry.device).float()[None,None,None,:] * scale
    points = geometry[..., :3].float().unsqueeze(-2) + ranges[...,None]*geometry[...,3:].float().unsqueeze(-2)
    return points, ranges
