"""Pose I/O and panoramic ray geometry for action-conditioned inference."""

import os
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

# World frame: -x forward, +y left, -z up (matches panorama Plücker rays).
_DEBUG_POSE = os.getenv("DEBUG_POSE", "0") == "1"


def _translation_to_pose_3x4(translation: np.ndarray) -> np.ndarray:
    """Convert (N, 3) translations to (N, 3, 4) poses with identity rotation."""
    pose = np.zeros((translation.shape[0], 3, 4), dtype=np.float32)
    pose[:, 0, 0] = 1.0
    pose[:, 1, 1] = 1.0
    pose[:, 2, 2] = 1.0
    pose[:, :, 3] = translation
    return pose


def _load_pose_from_npy(npy_path: str):
    """Load (N, 3) translations or complete (N, 3, 4) camera poses."""
    try:
        data = np.asarray(np.load(npy_path), dtype=np.float32)
    except Exception as e:
        print(f"Failed to load npy: {npy_path}: {e}")
        return None

    if data.ndim == 2 and data.shape[1] == 3:
        translation = data
        pose_3x4 = _translation_to_pose_3x4(translation)
    elif data.ndim == 3 and data.shape[1:] == (3, 4):
        # Previous behavior discarded the rotation of a complete pose:
        # translation = data[:, :, 3]
        # pose_3x4 = _translation_to_pose_3x4(translation)
        # Keep the complete pose so converted PanFlow trajectories follow the
        # same rotation-and-translation convention used during training.
        pose_3x4 = data
        translation = data[:, :, 3]
    else:
        print(f"Unsupported npy shape {data.shape} in {npy_path}; expected (N, 3) or (N, 3, 4)")
        return None

    pose = torch.from_numpy(pose_3x4).unsqueeze(0).to(torch.float32)
    cam_emb = torch.from_numpy(translation).to(torch.float32)
    if _DEBUG_POSE:
        print(f"Loaded npy {npy_path}: {translation.shape[0]} frames")
    return {"pose": pose, "cam_emb": cam_emb, "z": torch.tensor(0.0, dtype=torch.float32)}


def process_traj_file(
    txt_path,
    sampling_start_idx: Optional[int] = None,
    num_frames: int = 81,
):
    """
    Load camera trajectory for inference.

    Supports:
      - .npy: (N, 3) translations or (N, 3, 4) poses
      - .txt/.csv: columns rel_x, rel_y, rel_z, downsampled every 4 frames to 21 steps

    Returns:
      pose:    [1, T, 3, 4] identity rotation + translation (for c2w)
      cam_emb: [T, 3] translations only
      z:       scalar height feature (from raw_z when present, else 0)
    """
    if txt_path is None:
        return None
    if isinstance(txt_path, str) and txt_path.endswith(".npy"):
        return _load_pose_from_npy(txt_path)

    try:
        df = pd.read_csv(txt_path)
    except Exception as e:
        print(f"Failed to read trajectory file {txt_path}: {e}")
        return None

    if len(df) == 0:
        print(f"Empty trajectory file: {txt_path}")
        return None

    required_cols = ["rel_x", "rel_y", "rel_z"]
    if not all(col in df.columns for col in required_cols):
        print(f"Missing columns {required_cols} in {txt_path}")
        return None

    rel_xyz = df[required_cols].dropna().values.astype(np.float32)
    if _DEBUG_POSE:
        print(f"Loaded {len(rel_xyz)} frames from {txt_path}")

    z = torch.tensor(0.0, dtype=torch.float32)
    if "raw_z" in df.columns:
        df_z = df[["raw_z"]].dropna()
        if len(df_z) > 0:
            z_val = float(df_z["raw_z"].values[0])
            z_val = (z_val - (-9.2643)) / 11.3553
            z = torch.tensor(np.clip(z_val, -3, 3), dtype=torch.float32)

    if sampling_start_idx is not None:
        end_idx = sampling_start_idx + num_frames
        if end_idx > len(rel_xyz):
            raise ValueError(
                f"Sampling range exceeds trajectory length: "
                f"start={sampling_start_idx}, num_frames={num_frames}, total={len(rel_xyz)}"
            )
        rel_xyz = rel_xyz[sampling_start_idx:end_idx]

    sample_step = 4
    sample_indices = list(range(0, len(rel_xyz), sample_step))
    if len(sample_indices) < 21:
        last_idx = sample_indices[-1] if sample_indices else 0
        sample_indices += [last_idx] * (21 - len(sample_indices))
    sample_indices = sample_indices[:21]
    rel_xyz_sampled = rel_xyz[sample_indices]

    pose_3x4 = _translation_to_pose_3x4(rel_xyz_sampled)
    pose = torch.from_numpy(pose_3x4).unsqueeze(0).to(torch.float32)
    cam_emb = torch.from_numpy(rel_xyz_sampled).to(torch.float32)
    return {"pose": pose, "cam_emb": cam_emb, "z": z}


def equirectangular_unproject_grid(
    height: int,
    width: int,
    device: Union[torch.device, str] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unit ray directions for an equirectangular panorama grid [H, W, 3]."""
    lon = (torch.arange(width, device=device) + 0.5) / width * 2 * torch.pi - torch.pi
    lat = torch.pi / 2 - (torch.arange(height, device=device) + 0.5) / height * torch.pi
    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")

    x = -torch.cos(lat_grid) * torch.cos(lon_grid)
    y = -torch.cos(lat_grid) * torch.sin(lon_grid)
    z = -torch.sin(lat_grid)
    rays = torch.stack([x, y, z], dim=-1)
    return rays / (torch.norm(rays, dim=-1, keepdim=True) + 1e-8)


def world_to_ray_mats_panoramic(
    rays_sphere: torch.Tensor,
    c2w: torch.Tensor,
) -> torch.Tensor:
    """
    Build per-ray world-to-local transforms for panorama relray conditioning.

    Local frame: z = ray direction, y = left, x = y x z (right-handed).
    """
    if rays_sphere.dim() == 3:
        rays_sphere = rays_sphere.unsqueeze(0).unsqueeze(0)
    elif rays_sphere.dim() == 4:
        rays_sphere = rays_sphere.unsqueeze(1)

    B, T, H, W, _ = rays_sphere.shape
    cam_pos = c2w[..., :3, 3]
    z_axis = rays_sphere

    world_up = torch.tensor([0, 0, -1], device=rays_sphere.device, dtype=rays_sphere.dtype)
    world_up = world_up.view(1, 1, 1, 1, 3).expand(B, T, H, W, -1)

    y_axis = torch.cross(world_up, z_axis, dim=-1)
    y_norm = torch.norm(y_axis, dim=-1, keepdim=True)
    y_axis = y_axis / (y_norm + 1e-8)

    degenerate = y_norm.squeeze(-1) < 1e-6
    if degenerate.any():
        world_right = torch.tensor([-1, 0, 0], device=rays_sphere.device, dtype=rays_sphere.dtype)
        world_right = world_right.view(1, 1, 1, 1, 3).expand(B, T, H, W, -1)
        y_axis[degenerate] = world_right[degenerate]

    x_axis = torch.cross(y_axis, z_axis, dim=-1)
    x_axis = x_axis / (torch.norm(x_axis, dim=-1, keepdim=True) + 1e-8)

    raymats = torch.zeros(B, T, H, W, 4, 4, device=rays_sphere.device, dtype=rays_sphere.dtype)
    raymats[..., 0, :3] = x_axis
    raymats[..., 1, :3] = y_axis
    raymats[..., 2, :3] = z_axis

    cam_pos_expanded = cam_pos.view(B, T, 1, 1, 3).expand(B, T, H, W, 3)
    raymats[..., :3, 3] = -torch.einsum(
        "bthwij,bthwj->bthwi", raymats[..., :3, :3], cam_pos_expanded
    )
    raymats[..., 3, 3] = 1.0
    return raymats


def compute_up_lat_map_panoramic(
    rays: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Up and lateral direction maps from world-space ray directions [B, T, H, W, 3]."""
    B, T, H, W, _ = rays.shape
    world_up = torch.tensor([0, 0, -1], device=device, dtype=rays.dtype)
    world_up = world_up.view(1, 1, 1, 1, 3).expand(B, T, H, W, -1)

    up_parallel = torch.sum(world_up * rays, dim=-1, keepdim=True) * rays
    up_perp = world_up - up_parallel
    up_norm = torch.norm(up_perp, dim=-1, keepdim=True)
    up_map = up_perp / (up_norm + 1e-8)

    degenerate = up_norm.squeeze(-1) < 1e-6
    if degenerate.any():
        world_x = torch.tensor([-1, 0, 0], device=device, dtype=rays.dtype)
        world_x = world_x.view(1, 1, 1, 1, 3).expand(B, T, H, W, -1)
        up_map[degenerate] = world_x[degenerate]

    lat_map = torch.cross(rays, up_map, dim=-1)
    lat_map = lat_map / (torch.norm(lat_map, dim=-1, keepdim=True) + 1e-8)
    return up_map, lat_map


def plucker_from_rays_panoramic(
    rays: torch.Tensor,
    origin: torch.Tensor,
) -> torch.Tensor:
    """Plücker coordinates [direction, moment] with moment = origin x direction."""
    B, T, H, W, _ = rays.shape
    origin_expanded = origin.view(B, T, 1, 1, 3).expand(-1, -1, H, W, -1)
    moment = torch.cross(origin_expanded, rays, dim=-1)
    return torch.cat([rays, moment], dim=-1)
