"""Wan2.2-Fun-5B Control-Camera conditioning for the shared POV tower."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.relu(self.conv1(x))) + x


class FunCameraAdapter(nn.Module):
    """Architecture used by Wan2.2-Fun-5B-Control-Camera.

    The 5B checkpoint uses 24 input channels (four RGB-frame Plucker maps),
    pixel-unshuffle 16, then a stride-2 convolution. Its output therefore has
    the same H/32 x W/32 grid as Wan latent patches.
    """

    def __init__(self, in_dim: int, out_dim: int, downscale_factor: int = 16):
        super().__init__()
        self.downscale_factor = int(downscale_factor)
        self.pixel_unshuffle = nn.PixelUnshuffle(self.downscale_factor)
        self.conv = nn.Conv2d(
            in_dim * self.downscale_factor * self.downscale_factor,
            out_dim,
            kernel_size=(2, 2),
            stride=(2, 2),
            padding=0,
        )
        self.residual_blocks = nn.Sequential(ResidualBlock(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        x = self.residual_blocks(self.conv(self.pixel_unshuffle(x)))
        x = x.reshape(batch, frames, x.shape[1], x.shape[2], x.shape[3])
        return x.permute(0, 2, 1, 3, 4).contiguous()


def build_ti2v_input(latents: torch.Tensor) -> torch.Tensor:
    """Build the official 48 noisy + 4 mask + 48 first-frame input."""
    if latents.ndim != 5 or latents.shape[1] != 48:
        raise ValueError("Wan2.2-Fun POV latents must be [B,48,F,H,W]")
    condition = torch.zeros_like(latents)
    condition[:, :, :1] = latents[:, :, :1]
    mask = latents.new_zeros((latents.shape[0], 4, latents.shape[2], latents.shape[3], latents.shape[4]))
    mask[:, :, :1] = 1
    return torch.cat((latents, mask, condition), dim=1)


def _relative_metric_poses(c2w_rgb: torch.Tensor, translation_scale: torch.Tensor) -> torch.Tensor:
    """Match VideoX-Fun get_relative_pose while undoing dataset model scaling."""
    poses = c2w_rgb.float().clone()
    scale = torch.as_tensor(translation_scale, device=poses.device, dtype=poses.dtype).reshape(-1, 1, 1)
    if scale.shape[0] != poses.shape[0] or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Each POV camera requires a positive translation_scale")
    poses[..., :3, 3] /= scale
    return torch.linalg.inv(poses[:, :1]) @ poses


def _plucker_group(K: torch.Tensor, poses: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Return [B,24,H,W] in VideoX-Fun's channel-major four-frame order."""
    batch, group = poses.shape[:2]
    if group != 4:
        raise ValueError("Control-Camera temporal groups must contain four RGB poses")
    # Camera projection is numerical geometry, not a learned bf16 operation.
    # Explicitly disable an enclosing training/inference autocast region.
    with torch.autocast(device_type=poses.device.type, enabled=False):
        poses = poses.float()
        K = K.float()
        yy, xx = torch.meshgrid(
            torch.arange(height, device=poses.device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=poses.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
        directions = torch.einsum("bij,hwj->bhwi", torch.linalg.inv(K), pixels)
        directions = F.normalize(directions, dim=-1)[:, None].expand(-1, group, -1, -1, -1)
        directions = F.normalize(
            torch.einsum("bgij,bghwj->bghwi", poses[..., :3, :3], directions), dim=-1
        )
        origins = poses[..., :3, 3][:, :, None, None].expand_as(directions)
        # VideoX-Fun ray_condition concatenates cross(ray_o, ray_d), ray_d.
        plucker = torch.cat((torch.linalg.cross(origins, directions, dim=-1), directions), dim=-1)
        return plucker.permute(0, 4, 1, 2, 3).reshape(batch, 24, height, width)


def camera_tokens(
    adapter: FunCameraAdapter,
    camera: dict,
    latent_frames: int,
    expected_grid: tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Apply official four-frame Plucker grouping and the pretrained adapter.

    Processing one latent time at a time avoids materializing both full
    [B,24,F,H,W] POV controls simultaneously.
    """
    required = 4 * (latent_frames - 1) + 1
    poses = camera.get("c2w_rgb")
    if poses is None or poses.shape[1] != required:
        raise ValueError(f"Control-Camera requires {required} RGB poses, got {None if poses is None else poses.shape[1]}")
    K = camera.get("K")
    if K is None or K.ndim != 3 or K.shape[-2:] != (3, 3):
        raise ValueError("Control-Camera POV requires batched 3x3 intrinsics")
    height, width = map(int, camera["image_hw"])
    if height % 32 or width % 32:
        raise ValueError("Control-Camera resolution must be divisible by 32")
    poses = _relative_metric_poses(poses, camera["translation_scale"])
    train_adapter = torch.is_grad_enabled() and any(p.requires_grad for p in adapter.parameters())
    context = nullcontext() if train_adapter else torch.no_grad()
    outputs = []
    with context:
        for latent_index in range(latent_frames):
            if latent_index == 0:
                indices = (0, 0, 0, 0)
            else:
                start = 4 * latent_index - 3
                indices = (start, start + 1, start + 2, start + 3)
            control = _plucker_group(K, poses[:, indices], height, width)
            parameter = next(adapter.parameters())
            control = control.to(device=parameter.device, dtype=parameter.dtype).unsqueeze(2)
            outputs.append(adapter(control))
    result = torch.cat(outputs, dim=2).to(dtype=dtype)
    if tuple(result.shape[-2:]) != tuple(expected_grid) or result.shape[2] != latent_frames:
        raise ValueError(
            f"Camera adapter grid {tuple(result.shape[2:])} does not match "
            f"Wan grid {(latent_frames, *expected_grid)}"
        )
    return result
