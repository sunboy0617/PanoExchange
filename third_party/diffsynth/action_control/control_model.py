# MIT License
#
# Copyright (c) Authors of
# "PanoWorld: Real-World Panoramic Generation" https://arxiv.org/abs/2607.09661
#
import torch
from torch import nn

from einops import rearrange, repeat
from typing import Tuple

from .probe_torch import PropeDotProductAttention
from ..models.wan_video_dit import flash_attention


def patch_dit(pipe, method, height, width, attn_compress=1, adaptation_method="parallel"):
    """Install panoramic relray + absmap camera control on the DiT blocks."""
    method = "relray_absmap"
    patch_factor = pipe.vae.upsampling_factor * 2
    patches_x = width // patch_factor
    patches_y = height // patch_factor

    for block in pipe.dit.blocks:
        block.cam_self_attn = ControlSelfAttention(
            pipe.dit.dim,
            pipe.dit.dim // attn_compress,
            block.num_heads // attn_compress,
            patches_x=patches_x,
            patches_y=patches_y,
            image_width=width,
            image_height=height,
            emb_dim=3,
            adaptation_method=adaptation_method,
        )

    pipe.dit.camera_condition = method
    return ["cam_self_attn"]


def viewmats_panorama(
    pose: torch.Tensor,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build relray viewmats for equirectangular panorama poses."""
    from .utils import equirectangular_unproject_grid, world_to_ray_mats_panoramic

    c2w = pose.to(device=device)
    B, T = c2w.shape[0], c2w.shape[1]
    R = c2w[..., :3, :3]

    rays_cam = equirectangular_unproject_grid(height, width, device)
    rays_cam = rays_cam.to(dtype=dtype).unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)
    rays_world = torch.einsum("btij,bthwj->bthwi", R, rays_cam)
    rays_world = rays_world / rays_world.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    raymats = world_to_ray_mats_panoramic(rays_world, c2w)
    return rearrange(raymats, "B T H W ... -> B (T H W) ...")


def compute_up_lat_map_panorama(
    R: torch.Tensor,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Absolute-map camera embedding for panorama (up + latitude)."""
    from .utils import equirectangular_unproject_grid, compute_up_lat_map_panoramic

    B, T = R.shape[0], R.shape[1]
    rays_cam = equirectangular_unproject_grid(height, width, device).to(dtype)
    rays_cam = rays_cam.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)
    d_world = torch.einsum("btij,bthwj->bthwi", R, rays_cam)
    d_world = d_world / d_world.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    up_3d, _ = compute_up_lat_map_panoramic(d_world, device)
    up_map = up_3d[..., :2]
    lat_map = torch.atan2(
        -d_world[..., 2],
        (d_world[..., 0].pow(2) + d_world[..., 1].pow(2)).sqrt().clamp_min(1e-8),
    ).unsqueeze(-1)
    return up_map.to(dtype), lat_map.to(dtype)


class ControlSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        attn_dim: int,
        num_heads: int,
        patches_x: int = 8,
        patches_y: int = 8,
        image_width: int = 128,
        image_height: int = 128,
        freq_base: float = 100.0,
        freq_scale: float = 1.0,
        precompute_coeffs: bool = True,
        emb_dim: int | None = None,
        adaptation_method: str = "parallel",
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.patches_x = patches_x
        self.patches_y = patches_y
        self.image_width = image_width
        self.image_height = image_height
        self.adaptation_method = adaptation_method

        self.q_proj = nn.Linear(dim, attn_dim)
        self.k_proj = nn.Linear(dim, attn_dim)
        self.v_proj = nn.Linear(dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, dim)
        if emb_dim is not None:
            self.cam_encoder = nn.Linear(emb_dim, dim)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.prope_attn = PropeDotProductAttention(
            head_dim=self.head_dim,
            patches_x=patches_x,
            patches_y=patches_y,
            image_width=image_width,
            image_height=image_height,
            freq_base=freq_base,
            freq_scale=freq_scale,
            precompute_coeffs=precompute_coeffs,
        )

    def forward(self, x: torch.Tensor, control_camera_dit_input: dict):
        B, T, _ = x.shape
        N = control_camera_dit_input["viewmats"].shape[1]
        H, W = self.patches_y, self.patches_x
        assert T == N * H * W or T == N, f"Expected token shape ({N}x{H}x{W} or {N}), got {T}"

        if hasattr(self, "cam_encoder") and "cam_emb" in control_camera_dit_input:
            cam_emb = control_camera_dit_input["cam_emb"].to(
                device=self.cam_encoder.weight.device,
                dtype=self.cam_encoder.weight.dtype,
            )
            y = self.cam_encoder(cam_emb)
            if y.shape[1] != T:
                hw = T // cam_emb.shape[1]
                y = repeat(y, "b f d -> b (f hw) d", hw=hw)
            x = x + y

        x = x.to(self.q_proj.weight.dtype)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        self.prope_attn._precompute_and_cache_apply_fns(
            viewmats=control_camera_dit_input["viewmats"],
            Ks=control_camera_dit_input.get("K", None),
            coeffs_x=control_camera_dit_input.get("coeffs_x", None),
            coeffs_y=control_camera_dit_input.get("coeffs_y", None),
        )

        q = self.prope_attn._apply_to_q(q)
        k = self.prope_attn._apply_to_kv(k)
        v = self.prope_attn._apply_to_kv(v)

        q = rearrange(q, "b h t d -> b t (h d)")
        k = rearrange(k, "b h t d -> b t (h d)")
        v = rearrange(v, "b h t d -> b t (h d)")

        # Original camera-attention call. PRoPE's float32 viewmat arithmetic
        # can promote q/k/v, which FlashAttention does not support.
        # out = flash_attention(q, k, v, num_heads=self.num_heads)
        flash_dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        q = q.to(dtype=flash_dtype)
        k = k.to(dtype=flash_dtype)
        v = v.to(dtype=flash_dtype)
        out = flash_attention(q, k, v, num_heads=self.num_heads)
        out = rearrange(out, "b t (h d) -> b h t d", h=self.num_heads)
        out = self.prope_attn._apply_to_o(out)
        out = out.transpose(1, 2).reshape(B, T, -1)
        # PRoPE applies float32 geometric transforms and can therefore promote
        # the attention output even when the pretrained projection is bf16.
        # Linear requires matching dtypes; retain fp32 geometry internally and
        # cast only at the learned projection boundary.
        out = out.to(dtype=self.out_proj.weight.dtype)
        return self.out_proj(out)
