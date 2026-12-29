"""
Visual and numerical validation for panorama Plücker coordinates.

Checks:
  1. Equirectangular rays are unit-length and cover the sphere
  2. Plücker constraint d·m = 0, |d| = 1
  3. Consistency with control_model / utils
  4. Geometric meaning of viewmats_panorama

Outputs are saved under panorama_plucker_validation/.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.action_control.utils import (
    equirectangular_unproject_grid,
    plucker_from_rays_panoramic,
    world_to_ray_mats_panoramic,
)
from diffsynth.action_control.control_model import viewmats_panorama

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "panorama_plucker_validation")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32


def get_c2w_identity(B=1, T=1, device=torch.device("cpu"), dtype=torch.float32):
    """Identity c2w with zero translation."""
    c2w = torch.eye(4, device=device, dtype=dtype)
    return c2w.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1).clone()


def panorama_plucker_from_c2w(c2w, rays_cam, convention="md"):
    """Compute world-space Plücker coords from c2w and camera rays."""
    if rays_cam.dim() == 3:
        rays_cam = rays_cam.unsqueeze(0).unsqueeze(0)
    R = c2w[..., :3, :3]
    t = c2w[..., :3, 3]
    d_world = torch.einsum("btij,bthwj->bthwi", R, rays_cam)
    d_world = d_world / d_world.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    rays_o = t[..., None, None, :].expand_as(d_world)
    m = torch.cross(rays_o, d_world, dim=-1)
    if convention == "md":
        return torch.cat([m, d_world], dim=-1), d_world, rays_o
    return torch.cat([d_world, m], dim=-1), d_world, rays_o


def run_numerical_checks(H=32, W=64, B=1, T=2):
    results = {}

    rays = equirectangular_unproject_grid(H, W, DEVICE).to(DTYPE)
    norms = torch.norm(rays, dim=-1)
    results["ray_unit"] = torch.allclose(norms, torch.ones_like(norms))
    results["ray_norm_max_err"] = (norms - 1.0).abs().max().item()

    c2w = get_c2w_identity(B, T, DEVICE, DTYPE)
    rays_exp = rays.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)
    origin = c2w[..., :3, 3]
    plucker_dm = plucker_from_rays_panoramic(rays_exp, origin)
    d = plucker_dm[..., :3]
    m = plucker_dm[..., 3:]
    dot_dm = (d * m).sum(dim=-1)
    results["plucker_perp_dm"] = dot_dm.abs().max().item() < 1e-5
    results["plucker_dot_max"] = dot_dm.abs().max().item()

    plucker_md, d_world, _ = panorama_plucker_from_c2w(c2w, rays_exp, convention="md")
    dot_md = (plucker_md[..., 3:] * plucker_md[..., :3]).sum(dim=-1)
    results["plucker_perp_md"] = dot_md.abs().max().item() < 1e-5
    results["d_world_norm"] = d_world.norm(dim=-1).mean().item()

    pose_4x4 = torch.eye(4, device=DEVICE, dtype=DTYPE).unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1).clone()
    viewmats = viewmats_panorama(pose_4x4, H, W, DEVICE, DTYPE)
    results["viewmats_shape"] = tuple(viewmats.shape)
    expected_view = B * T * H * W
    results["viewmats_count_ok"] = viewmats.shape[0] == B and viewmats.shape[1] == expected_view
    R_part = viewmats[0, :1].reshape(4, 4)[:3, :3]
    orth = R_part @ R_part.T
    results["viewmat_orthogonal"] = torch.allclose(
        orth, torch.eye(3, device=DEVICE, dtype=DTYPE), atol=1e-5
    )
    return results


def visualize_rays_and_plucker(H=64, W=128, save_prefix=""):
    rays = equirectangular_unproject_grid(H, W, DEVICE).to(DTYPE).cpu().numpy()
    c2w = get_c2w_identity(1, 1, DEVICE, DTYPE)
    rays_exp = torch.from_numpy(rays).to(DEVICE).unsqueeze(0).unsqueeze(0)
    plucker_md, d_world, _ = panorama_plucker_from_c2w(c2w, rays_exp, convention="md")
    plucker_md = plucker_md[0, 0].cpu().numpy()
    d_world = d_world[0, 0].cpu().numpy()
    m = plucker_md[:, :, :3]
    d = plucker_md[:, :, 3:]
    dot_dm = (d * m).sum(axis=-1)
    m_norm = np.linalg.norm(m, axis=-1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    rgb = (rays - rays.min()) / (rays.max() - rays.min() + 1e-8)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Ray direction (RGB)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(m_norm, cmap="viridis")
    axes[0, 1].set_title("|moment|")
    plt.colorbar(axes[0, 1].images[0], ax=axes[0, 1], shrink=0.6)
    axes[0, 1].axis("off")

    im = axes[1, 0].imshow(dot_dm, cmap="RdBu", vmin=-1e-6, vmax=1e-6)
    axes[1, 0].set_title("d·m (expect 0)")
    plt.colorbar(im, ax=axes[1, 0], shrink=0.6)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(np.linalg.norm(d_world, axis=-1), cmap="viridis")
    axes[1, 1].set_title("|d_world| (expect 1)")
    axes[1, 1].axis("off")

    plt.suptitle("Panorama Plücker verification")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{save_prefix}rays_plucker.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def visualize_viewmats_sample(H=32, W=64, B=1, T=1, save_prefix=""):
    c2w = get_c2w_identity(B, T, DEVICE, DTYPE)
    viewmats = viewmats_panorama(c2w, H, W, DEVICE, DTYPE)
    V = viewmats.shape[1]
    R_all = viewmats[0, :, :3, :3].reshape(V, 3, 3)
    dets = torch.det(R_all).cpu().numpy()
    eye = torch.eye(3, device=DEVICE).unsqueeze(0).expand(V, -1, -1)
    orth_err = (R_all @ R_all.transpose(-1, -2) - eye).norm(dim=(-1, -2)).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(dets, bins=50, color="steelblue", edgecolor="black", alpha=0.7)
    axes[0].axvline(1.0, color="red", linestyle="--", label="det=1")
    axes[0].set_title("det(R) of viewmats")
    axes[0].legend()

    axes[1].hist(orth_err, bins=50, color="coral", edgecolor="black", alpha=0.7)
    axes[1].set_title("||R R^T - I||")
    axes[1].legend()

    plt.suptitle("viewmats_panorama rotation check")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{save_prefix}viewmats_check.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def main():
    print("=" * 60)
    print("Panorama Plücker validation")
    print("=" * 60)
    print(f"Output: {OUTPUT_DIR}")
    print(f"Device: {DEVICE}\n")

    results = run_numerical_checks(H=32, W=64, B=1, T=2)
    print("--- Numerical checks ---")
    for key, value in results.items():
        print(f"  {key}: {value}")

    all_ok = (
        results.get("ray_unit", False)
        and results.get("plucker_perp_dm", False)
        and results.get("plucker_perp_md", False)
        and results.get("viewmats_count_ok", False)
        and results.get("viewmat_orthogonal", False)
    )
    print("\nPASS" if all_ok else "\nFAIL")

    for path in (
        visualize_rays_and_plucker(H=64, W=128),
        visualize_viewmats_sample(H=32, W=64),
    ):
        print(f"Saved: {path}")

    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Panorama Plücker validation summary\n")
        f.write("=" * 50 + "\n")
        for key, value in results.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\nPass: {all_ok}\n")
    print(f"Saved: {summary_path}")
    return results, all_ok


if __name__ == "__main__":
    main()
