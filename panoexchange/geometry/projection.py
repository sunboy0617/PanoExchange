#!/usr/bin/env python3
"""CARLA mono A/B -> joint DA3 depth -> world meshes -> target-center ERP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from depth_anything_3.api import DepthAnything3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--process-res", type=int, default=504)
    p.add_argument("--erp-height", type=int, default=512)
    p.add_argument("--stage1-height", type=int, default=960)
    p.add_argument("--edge-threshold", type=float, default=0.08)
    p.add_argument("--sky-threshold", type=float, default=0.5)
    p.add_argument("--confidence-percentile", type=float, default=5.0)
    p.add_argument("--depth-consistency-rel", type=float, default=0.10)
    p.add_argument("--depth-consistency-abs", type=float, default=0.50)
    p.add_argument(
        "--depth-scale-mode", choices=["baseline", "none"], default="none",
        help="Scale DA3 depth from its predicted camera baseline, or keep raw metric depth.",
    )
    p.add_argument(
        "--mask-erode-iterations", type=int, default=1,
        help="Remove only the least reliable projected boundary before Stage1.",
    )
    p.add_argument(
        "--mask-feather-radius", type=int, default=3,
        help="Gaussian feather radius for the Stage1 inpaint-mask boundary.",
    )
    return p.parse_args()


def read_video_frame(path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {index} from {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_frame_record(path: Path, index: int) -> dict:
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == index:
                return json.loads(line)
    raise IndexError(index)


def build_faces(depth, valid, threshold):
    h, w = depth.shape
    grid = np.arange(h * w, dtype=np.int32).reshape(h, w)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    za, zb, zc, zd = depth[:-1, :-1], depth[:-1, 1:], depth[1:, :-1], depth[1:, 1:]
    va, vb, vc, vd = valid[:-1, :-1], valid[:-1, 1:], valid[1:, :-1], valid[1:, 1:]
    diag_ad = np.abs(np.log(np.maximum(za, 1e-6)) - np.log(np.maximum(zd, 1e-6)))
    diag_bc = np.abs(np.log(np.maximum(zb, 1e-6)) - np.log(np.maximum(zc, 1e-6)))
    use_ad = diag_ad <= diag_bc
    groups = [
        (np.stack([a, b, d], -1), np.stack([za, zb, zd], -1), va & vb & vd, use_ad),
        (np.stack([a, d, c], -1), np.stack([za, zd, zc], -1), va & vd & vc, use_ad),
        (np.stack([a, b, c], -1), np.stack([za, zb, zc], -1), va & vb & vc, ~use_ad),
        (np.stack([b, d, c], -1), np.stack([zb, zd, zc], -1), vb & vd & vc, ~use_ad),
    ]
    faces = []
    for tri, z, all_valid, selected in groups:
        rel = (z.max(-1) - z.min(-1)) / np.maximum(z.min(-1), 1e-6)
        faces.append(tri[all_valid & selected & (rel <= threshold)])
    return np.concatenate(faces).astype(np.int32)


def make_mesh(rgb, depth, valid, K, T_c2w, edge_threshold):
    h, w = depth.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    points_cam = np.stack([
        (xx - K[0, 2]) / K[0, 0] * depth,
        (yy - K[1, 2]) / K[1, 1] * depth,
        depth,
    ], -1)
    points_world = points_cam.reshape(-1, 3) @ T_c2w[:3, :3].T + T_c2w[:3, 3]
    faces = build_faces(depth, valid, edge_threshold)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(points_world.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    colors = rgb.reshape(-1, 3).astype(np.float32)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors / 255.0)
    return mesh, faces, colors


def erp_rays(T_c2w, height, width):
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    uu, vv = np.meshgrid(u, v)
    lon = uu * (2 * np.pi) - np.pi
    elev = np.pi / 2 - vv * np.pi
    direction_camera = np.stack([
        np.cos(elev) * np.sin(lon),
        -np.sin(elev),
        np.cos(elev) * np.cos(lon),
    ], -1)
    direction_world = direction_camera @ T_c2w[:3, :3].T
    origin = np.broadcast_to(T_c2w[:3, 3].astype(np.float32), direction_world.shape)
    return np.concatenate([origin, direction_world], -1).astype(np.float32)


def render(mesh, faces, colors, rays, source_center=None):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    hit = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    depth = hit["t_hit"].numpy().astype(np.float32)
    mask = np.isfinite(depth)
    # A monocular depth mesh is a one-sided visible surface, not a closed object.
    # Open3D ray casting is two-sided, so a translated target can otherwise see
    # the back of that thin shell and incorrectly mark it as known condition.
    if source_center is not None and mask.any():
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        tri_points = vertices[faces]
        normals = np.cross(
            tri_points[:, 1] - tri_points[:, 0],
            tri_points[:, 2] - tri_points[:, 0],
        )
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        centroids = tri_points.mean(axis=1)
        source_side = np.sum(normals * (centroids - np.asarray(source_center)), axis=1)
        hit_indices = np.flatnonzero(mask.reshape(-1))
        primitive_all = hit["primitive_ids"].numpy().reshape(-1)[hit_indices].astype(np.int64)
        target_dirs = rays[..., 3:].reshape(-1, 3)[hit_indices]
        target_side = np.sum(normals[primitive_all] * target_dirs, axis=1)
        same_side = source_side[primitive_all] * target_side > 0
        mask_flat = mask.reshape(-1)
        mask_flat[hit_indices[~same_side]] = False
        mask = mask_flat.reshape(mask.shape)
        depth[~mask] = np.inf
    rgb = np.full((*mask.shape, 3), 127, np.uint8)
    if mask.any():
        primitive = hit["primitive_ids"].numpy()[mask].astype(np.int64)
        uv = hit["primitive_uvs"].numpy()[mask]
        tri = faces[primitive]
        weights = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], -1)
        rgb[mask] = np.clip((colors[tri] * weights[..., None]).sum(1), 0, 255).astype(np.uint8)
    return rgb, depth, mask


def save_rgb(path, array):
    Image.fromarray(array.astype(np.uint8)).save(path)


def save_mask(path, array):
    Image.fromarray(array.astype(np.uint8) * 255).save(path)


def save_gray(path, array):
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def angular_difference_deg(yaw_a, yaw_b):
    return abs((yaw_a - yaw_b + 180.0) % 360.0 - 180.0)


def main():
    args = parse_args()
    clip = Path(args.clip)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    frame = read_frame_record(clip / "frames.jsonl", args.frame)
    calibration = json.loads((clip / "calibration.json").read_text())
    ids = ["mono_a", "mono_b"]
    images = [read_video_frame(clip / "videos" / f"{v}.mp4", args.frame) for v in ids]
    gt_erp_full = read_video_frame(clip / "videos" / "panorama_erp.mp4", args.frame)

    # CARLA world is left-handed. Reflect world Y so the supplied optical-camera
    # transforms become proper rotations in a right-handed world for DA3.
    reflect = np.diag([1.0, -1.0, 1.0, 1.0])
    source_c2w = []
    for v in ids:
        T = np.asarray(frame["sensors"][v]["T_world_from_camera_optical"], np.float64)
        source_c2w.append(reflect @ T)
    source_c2w = np.stack(source_c2w)
    input_baseline = float(np.linalg.norm(
        source_c2w[0, :3, 3] - source_c2w[1, :3, 3]
    ))
    # Express the two supplied poses in camera-A coordinates and set their
    # pre-normalization baseline to 0.1. DA3's stock two-view normalization
    # otherwise takes the lower median of [0, baseline], clamps it to 0.1,
    # and presents an unrealistically huge baseline to the network.
    da3_c2w = np.stack([np.eye(4), np.linalg.inv(source_c2w[0]) @ source_c2w[1]])
    da3_c2w[1, :3, 3] *= 0.1 / input_baseline
    extrinsics_w2c = np.linalg.inv(da3_c2w)
    K = np.asarray(calibration["sensors"]["mono_a"]["K"], np.float32)
    intrinsics = np.stack([K, K])

    model = DepthAnything3.from_pretrained(args.model_dir).to("cuda")
    # The released API always runs full Umeyama pose alignment when poses are
    # supplied. Exactly two centers are rank-degenerate, so retain the resized
    # input intrinsics and skip only that post-hoc alignment step.
    def keep_two_view_prediction(extrinsics_arg, intrinsics_arg, pred, *unused, **unused_kw):
        pred.intrinsics = intrinsics_arg.numpy()
        return pred
    model._align_to_input_extrinsics_intrinsics = keep_two_view_prediction
    prediction = model.inference(
        images,
        extrinsics=extrinsics_w2c,
        intrinsics=intrinsics,
        align_to_input_ext_scale=False,
        process_res=args.process_res,
        process_res_method="upper_bound_resize",
    )
    depths = np.asarray(prediction.depth, np.float32)
    raw_depths = depths.copy()
    rgbs = np.asarray(prediction.processed_images, np.uint8)
    pred_K = np.asarray(prediction.intrinsics, np.float32)
    confs = (np.asarray(prediction.conf, np.float32)
             if prediction.conf is not None else np.ones_like(depths))
    skies = (np.asarray(prediction.sky, np.float32)
             if prediction.sky is not None else np.zeros_like(depths))
    predicted_ext = np.asarray(prediction.extrinsics, np.float64)
    if predicted_ext.shape[-2:] == (3, 4):
        bottom = np.broadcast_to(
            np.array([0.0, 0.0, 0.0, 1.0]), (*predicted_ext.shape[:-2], 1, 4)
        )
        predicted_ext = np.concatenate([predicted_ext, bottom], axis=-2)
    predicted_c2w = np.linalg.inv(predicted_ext)
    predicted_baseline = float(np.linalg.norm(
        predicted_c2w[0, :3, 3] - predicted_c2w[1, :3, 3]
    ))
    if predicted_baseline <= 1e-8:
        raise RuntimeError("DA3 predicted a zero camera baseline")
    baseline_depth_scale = input_baseline / predicted_baseline
    depth_scale = baseline_depth_scale if args.depth_scale_mode == "baseline" else 1.0
    depths *= depth_scale

    target_T = reflect @ np.asarray(
        frame["sensors"]["cube_front"]["T_world_from_camera_optical"], np.float64
    )
    height, width = args.erp_height, 2 * args.erp_height
    rays = erp_rays(target_T, height, width)

    rendered = {}
    self_rendered = {}
    face_counts = {}
    valid_fractions = {}
    for i, v in enumerate(ids):
        depth = depths[i]
        rgb = rgbs[i]
        if rgb.shape[:2] != depth.shape:
            rgb = cv2.resize(rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)
        sky = cv2.resize(skies[i], (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
        conf = cv2.resize(confs[i], (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
        valid = np.isfinite(depth) & (depth > 0) & (sky < args.sky_threshold)
        if valid.any() and args.confidence_percentile > 0:
            valid &= conf >= np.percentile(conf[valid], args.confidence_percentile)
        mesh, faces, colors = make_mesh(rgb, depth, valid, pred_K[i], source_c2w[i], args.edge_threshold)
        rendered[v] = render(mesh, faces, colors, rays, source_c2w[i, :3, 3])
        self_rays = erp_rays(source_c2w[i], height, width)
        self_rendered[v] = render(
            mesh, faces, colors, self_rays, source_c2w[i, :3, 3]
        )
        face_counts[v] = int(len(faces))
        valid_fractions[v] = float(valid.mean())
        save_rgb(out / f"{v}_input.png", images[i])
        save_rgb(out / f"{v}_processed.png", rgb)
        np.save(out / f"{v}_depth.npy", depth)
        np.save(out / f"{v}_depth_raw.npy", raw_depths[i])
        save_rgb(out / f"{v}_self_center_render.png", self_rendered[v][0])

    rgb_a, depth_a, mask_a = rendered["mono_a"]
    rgb_b, depth_b, mask_b = rendered["mono_b"]
    both = mask_a & mask_b
    depth_delta = np.full_like(depth_a, np.inf)
    depth_delta[both] = np.abs(depth_a[both] - depth_b[both])
    threshold = np.maximum(args.depth_consistency_abs,
                           args.depth_consistency_rel * np.minimum(depth_a, depth_b))
    consistent = both & (depth_delta <= threshold)
    conflict = both & ~consistent
    only_a, only_b = mask_a & ~mask_b, mask_b & ~mask_a
    a_front, b_front = conflict & (depth_a <= depth_b), conflict & (depth_b < depth_a)
    fused = np.full_like(rgb_a, 127)
    fused[only_a], fused[only_b] = rgb_a[only_a], rgb_b[only_b]
    fused[consistent] = ((rgb_a[consistent].astype(np.float32) +
                          rgb_b[consistent].astype(np.float32)) * 0.5).astype(np.uint8)
    fused[a_front], fused[b_front] = rgb_a[a_front], rgb_b[b_front]
    union = mask_a | mask_b

    source_map = np.zeros((*union.shape, 3), np.uint8)
    source_map[only_a] = [255, 80, 80]
    source_map[only_b] = [80, 80, 255]
    source_map[consistent] = [80, 255, 80]
    source_map[conflict] = [255, 200, 0]
    gt_erp = cv2.resize(gt_erp_full, (width, height), interpolation=cv2.INTER_AREA)

    save_rgb(out / "target_erp_gt.png", gt_erp)
    save_rgb(out / "mono_a_target_render.png", rgb_a)
    save_rgb(out / "mono_b_target_render.png", rgb_b)
    save_rgb(out / "fused_partial_erp_native.png", fused)
    save_rgb(out / "source_map.png", source_map)
    save_mask(out / "union_mask.png", union)
    save_mask(out / "overlap_mask.png", both)
    save_mask(out / "conflict_mask.png", conflict)
    np.savez(
        out / "camera_geometry.npz",
        intrinsics=pred_K,
        source_c2w=source_c2w,
        target_c2w=target_T,
        predicted_c2w=predicted_c2w,
        applied_depth_scale=np.asarray(depth_scale, np.float32),
    )

    hi_h, hi_w = args.stage1_height, 2 * args.stage1_height
    fused_hi = cv2.resize(fused, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR)
    known_raw = cv2.resize(union.astype(np.uint8), (hi_w, hi_h), interpolation=cv2.INTER_NEAREST)
    known = known_raw.copy()
    if args.mask_erode_iterations > 0:
        known = cv2.erode(
            known, np.ones((3, 3), np.uint8), iterations=args.mask_erode_iterations
        )
    known = known.astype(bool)
    condition = np.full((hi_h, hi_w, 3), 127, np.uint8)
    condition[known] = fused_hi[known]
    inpaint_mask = (~known).astype(np.uint8) * 255
    if args.mask_feather_radius > 0:
        radius = args.mask_feather_radius
        inpaint_mask = cv2.GaussianBlur(
            inpaint_mask, (2 * radius + 1, 2 * radius + 1), sigmaX=max(radius / 2, 0.5)
        )
    save_rgb(out / "stage1_partial_erp.png", condition)
    save_mask(out / "stage1_known_mask.png", known)
    save_gray(out / "stage1_inpaint_mask.png", inpaint_mask)
    preview = condition.copy()
    outline = cv2.dilate(known.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1).astype(bool) & ~known
    preview[outline] = [0, 255, 255]
    save_rgb(out / "stage1_condition_preview.png", preview)

    centers = [T[:3, 3] for T in source_c2w]
    target_center = target_T[:3, 3]
    yaw_a = frame["sensors"]["mono_a"]["rotation_carla_deg"]["yaw"]
    yaw_b = frame["sensors"]["mono_b"]["rotation_carla_deg"]["yaw"]
    error = np.abs(fused[union].astype(np.float32) - gt_erp[union].astype(np.float32))
    report = {
        "clip": str(clip.resolve()), "frame": args.frame,
        "motion_family": json.loads(
            (clip / "manifest.json").read_text(encoding="utf-8")
        ).get("motion_family"),
        "camera_baseline_m": float(np.linalg.norm(centers[0] - centers[1])),
        "yaw_difference_deg": float(angular_difference_deg(yaw_a, yaw_b)),
        "source_to_target_distance_m": {
            "mono_a": float(np.linalg.norm(centers[0] - target_center)),
            "mono_b": float(np.linalg.norm(centers[1] - target_center)),
        },
        "da3_is_metric": int(prediction.is_metric),
        "da3_predicted_baseline_before_rescale": predicted_baseline,
        "depth_scale_mode": args.depth_scale_mode,
        "baseline_depth_scale_candidate": baseline_depth_scale,
        "depth_scale_from_known_baseline": depth_scale,
        "mask_erode_iterations": args.mask_erode_iterations,
        "mask_feather_radius": args.mask_feather_radius,
        "processed_hw": list(map(int, depths.shape[-2:])),
        "mesh_faces": face_counts,
        "valid_source_fraction": valid_fractions,
        "coverage": {
            "mono_a": float(mask_a.mean()), "mono_b": float(mask_b.mean()),
            "union": float(union.mean()), "overlap": float(both.mean()),
            "consistent_overlap": float(consistent.mean()), "conflict": float(conflict.mean()),
            "second_view_gain_over_best_single": float(union.mean() - max(mask_a.mean(), mask_b.mean())),
            "stage1_known_before_erosion": float(known_raw.mean()),
            "stage1_known_after_erosion": float(known.mean()),
            "mono_a_self_center": float(self_rendered["mono_a"][2].mean()),
            "mono_b_self_center": float(self_rendered["mono_b"][2].mean()),
        },
        "observed_rgb_mae_vs_target_gt": float(error.mean()),
    }
    (out / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
