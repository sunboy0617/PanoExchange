"""Position encodings for split native/ray joint self-attention."""

import torch
from torch.nn import functional as F


def _apply_complex_rope(x, freqs):
    """Apply complex RoPE to [B,H,N,D] using [N,1,D/2] frequencies."""
    if x.shape[-1] % 2:
        raise ValueError("RoPE dimension must be even")
    z = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
    f = freqs.transpose(0, 1).unsqueeze(0).to(device=x.device)
    return torch.view_as_real(z * f).flatten(-2).to(dtype=x.dtype)


def temporal_rope(x, freqs, temporal_dim):
    """Keep Wan's temporal RoPE and leave the remaining head channels unrotated."""
    if temporal_dim <= 0 or temporal_dim > x.shape[-1] or temporal_dim % 2:
        raise ValueError("Invalid temporal RoPE dimension")
    count = temporal_dim // 2
    return torch.cat((_apply_complex_rope(x[..., :temporal_dim], freqs[..., :count]),
                      x[..., temporal_dim:]), dim=-1)


def ray_frames(poses, geometry, grid, kind, origin, origin_scale, eps=1e-6):
    """Create ray-to-world SE(3) frames for every token.

    ``geometry`` is [B,F,H*W,6] from geometry.rays.  POV uses local +Y as
    camera-down; PanoWorld ERP uses local +Z.  The frame columns are right,
    down, ray and scaled origin.
    """
    if kind not in ("a", "b", "pano"):
        raise ValueError(f"Unknown stream {kind!r}")
    b, f = poses.shape[:2]
    h, w = grid
    if geometry.shape != (b, f, h * w, 6):
        raise ValueError("Ray geometry/grid mismatch")
    rotation = poses[..., :3, :3].float()
    down_axis = rotation[..., 2] if kind == "pano" else rotation[..., 1]
    right_axis = -rotation[..., 1] if kind == "pano" else rotation[..., 0]
    z = geometry[..., 3:].float()
    down = down_axis[:, :, None, :].expand_as(z)
    right_hint = right_axis[:, :, None, :].expand_as(z)
    x_raw = torch.cross(down, z, dim=-1)
    x_fallback = right_hint - (right_hint * z).sum(-1, keepdim=True) * z
    # The deterministic world-axis fallback only matters at a degenerate pole.
    world = torch.eye(3, device=z.device, dtype=z.dtype)
    choice = z.abs().argmin(-1)
    world_hint = F.one_hot(choice, 3).to(z.dtype) @ world
    world_fallback = world_hint - (world_hint * z).sum(-1, keepdim=True) * z
    use_right = x_raw.norm(dim=-1, keepdim=True) < eps
    x_raw = torch.where(use_right, x_fallback, x_raw)
    use_world = x_raw.norm(dim=-1, keepdim=True) < eps
    x = F.normalize(torch.where(use_world, world_fallback, x_raw), dim=-1)
    y = F.normalize(torch.cross(z, x, dim=-1), dim=-1)
    r = torch.stack((x, y, z), dim=-1)
    o = (geometry[..., :3].float() - origin) / float(origin_scale)
    frame = torch.zeros((*geometry.shape[:-1], 4, 4), device=z.device, dtype=torch.float32)
    frame[..., :3, :3] = r
    frame[..., :3, 3] = o
    frame[..., 3, 3] = 1
    return frame.flatten(1, 2)


def invert_ray_frames(frames):
    """Analytic inverse for rigid ray frames, computed once outside DiT blocks."""
    rotation = frames[..., :3, :3]
    translation = frames[..., :3, 3]
    inverse = torch.zeros_like(frames)
    inverse[..., :3, :3] = rotation.transpose(-1, -2)
    inverse[..., :3, 3] = -torch.einsum(
        "bnij,bnj->bni", inverse[..., :3, :3], translation)
    inverse[..., 3, 3] = 1
    return inverse


def relative_ray_qk(q, k, frames, inverse_frames, temporal_dim):
    """Encode Q/K so their dot product contains T_query^-1 T_key."""
    if q.shape != k.shape or q.ndim != 4:
        raise ValueError("Expected matching [B,H,N,D] Q/K")
    if q.shape[-1] <= temporal_dim or (q.shape[-1] - temporal_dim) % 4:
        raise ValueError("Ray channels must be a positive multiple of four")
    if (frames.shape != (q.shape[0], q.shape[2], 4, 4)
            or inverse_frames.shape != frames.shape):
        raise ValueError("Ray frame/token mismatch")
    q_time, q_ray = q[..., :temporal_dim], q[..., temporal_dim:]
    k_time, k_ray = k[..., :temporal_dim], k[..., temporal_dim:]
    groups = (q.shape[-1] - temporal_dim) // 4
    q_ray = q_ray.reshape(*q_ray.shape[:-1], groups, 4)
    k_ray = k_ray.reshape(*k_ray.shape[:-1], groups, 4)
    with torch.autocast(device_type=q.device.type, enabled=False):
        transform = frames.float()
        inverse = inverse_frames.float()
        q_encoded = torch.einsum("bhngc,bncd->bhngd", q_ray.float(), inverse)
        k_encoded = torch.einsum("bhngc,bndc->bhngd", k_ray.float(), transform)
    q_out = torch.cat((q_time, q_encoded.flatten(-2).to(q.dtype)), -1)
    k_out = torch.cat((k_time, k_encoded.flatten(-2).to(k.dtype)), -1)
    return q_out, k_out
