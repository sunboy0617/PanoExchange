"""
Check that pose motion direction matches the panorama coordinate convention.

Convention: -x forward, +y left, -z up.
  t = pose[:3, 3]: negative x = forward, positive y = left, negative z = up.
  delta = t[i+1] - t[i]: delta[0]<0 forward, delta[1]>0 left, delta[2]<0 up.

Usage:
  python check_motion_direction.py --pose path/to/pose.txt
  python check_motion_direction.py --pose path/to/pose.npy --check_plucker
"""

import argparse
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _load_pose_npy(path):
    data = np.asarray(np.load(path), dtype=np.float32)
    if data.ndim == 2 and data.shape[1] == 3:
        return data
    if data.ndim == 3 and data.shape[1:] == (3, 4):
        return data[:, :, 3]
    raise ValueError(f"Unsupported shape {data.shape}, need (N,3) or (N,3,4)")


def _load_pose_txt(path):
    import pandas as pd

    df = pd.read_csv(path)
    for col in ["rel_x", "rel_y", "rel_z"]:
        if col not in df.columns:
            raise ValueError(f"Missing column {col}, got {list(df.columns)}")
    return df[["rel_x", "rel_y", "rel_z"]].values.astype(np.float32)


def load_pose(path: str) -> np.ndarray:
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    low = path.lower()
    if low.endswith(".npy"):
        return _load_pose_npy(path)
    if low.endswith(".txt") or low.endswith(".csv"):
        return _load_pose_txt(path)
    try:
        return _load_pose_npy(path)
    except Exception:
        return _load_pose_txt(path)


def motion_direction_report(t: np.ndarray) -> dict:
    delta = np.diff(t, axis=0)
    report = {"num_frames": t.shape[0], "delta": delta, "t": t, "per_frame": []}
    for i, d in enumerate(delta):
        parts = []
        if abs(d[0]) > 1e-6:
            parts.append("forward" if d[0] < 0 else "backward")
        if abs(d[1]) > 1e-6:
            parts.append("left" if d[1] > 0 else "right")
        if abs(d[2]) > 1e-6:
            parts.append("up" if d[2] < 0 else "down")
        report["per_frame"].append({
            "from": i,
            "to": i + 1,
            "delta": d.copy(),
            "motion": "+".join(parts) if parts else "static",
        })
    return report


def check_plucker_origin_matches_pose(pose_path: str, H: int = 32, W: int = 64):
    import torch
    from diffsynth.action_control import utils as ac_utils

    t = load_pose(pose_path)
    N = t.shape[0]
    pose_4x4 = np.zeros((1, N, 4, 4), dtype=np.float32)
    pose_4x4[:, :, 0, 0] = 1
    pose_4x4[:, :, 1, 1] = 1
    pose_4x4[:, :, 2, 2] = 1
    pose_4x4[:, :, 3, 3] = 1
    pose_4x4[:, :, :3, 3] = t

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c2w = torch.from_numpy(pose_4x4).to(device)
    rays_cam = ac_utils.equirectangular_unproject_grid(H, W, device)
    rays_cam = rays_cam.float().unsqueeze(0).unsqueeze(0).expand(1, N, -1, -1, -1)
    R = c2w[..., :3, :3]
    rays_world = torch.einsum("btij,bthwj->bthwi", R, rays_cam)
    rays_world = rays_world / rays_world.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ac_utils.world_to_ray_mats_panoramic(rays_world, c2w)
    cam_pos_from_c2w = c2w[0, :, :3, 3].cpu().numpy()
    return np.allclose(cam_pos_from_c2w, t, atol=1e-5), cam_pos_from_c2w, t


def main():
    parser = argparse.ArgumentParser(description="Check pose motion direction (-x fwd, +y left, -z up)")
    parser.add_argument("--pose", type=str, required=True, help="Pose .npy or .txt/.csv with rel_x,rel_y,rel_z")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--check_plucker", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "motion_direction_check")
    os.makedirs(out_dir, exist_ok=True)

    t = load_pose(args.pose)
    report = motion_direction_report(t)

    lines = [
        "=" * 60,
        "Motion direction check (-x forward, +y left, -z up)",
        "=" * 60,
        f"Pose file: {args.pose}",
        f"Frames: {report['num_frames']}",
        "",
        "Per-frame delta = t[i+1] - t[i]:",
    ]
    for item in report["per_frame"][:20]:
        d = item["delta"]
        lines.append(
            f"  {item['from']}->{item['to']}: "
            f"delta=({d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f}) => {item['motion']}"
        )
    if len(report["per_frame"]) > 20:
        lines.append(f"  ... {len(report['per_frame'])} segments total")
    lines.append("")

    if args.check_plucker:
        try:
            ok, cam_pos, t_in = check_plucker_origin_matches_pose(args.pose)
            if ok:
                lines.append("Plücker check: ray origins match pose translation OK")
            else:
                lines.append(f"Plücker check: max error {np.abs(cam_pos - t_in).max():.6f}")
        except Exception as e:
            lines.append(f"Plücker check skipped: {e}")
    else:
        lines.append("(add --check_plucker to verify ray origins)")

    report_txt = "\n".join(lines)
    print(report_txt)

    report_path = os.path.join(out_dir, "motion_direction_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_txt)
    print(f"Saved: {report_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        T = report["t"]
        ax.plot(T[:, 0], T[:, 1], T[:, 2], "b-o", markersize=2)
        ax.scatter(T[0, 0], T[0, 1], T[0, 2], c="green", s=80, label="first frame")
        ax.set_xlabel("X (neg=forward)")
        ax.set_ylabel("Y (pos=left)")
        ax.set_zlabel("Z (neg=up)")
        ax.legend()
        ax.set_title("Trajectory")
        plot_path = os.path.join(out_dir, "trajectory_3d.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {plot_path}")
    except Exception as e:
        print(f"Trajectory plot skipped: {e}")

    return report


if __name__ == "__main__":
    main()
