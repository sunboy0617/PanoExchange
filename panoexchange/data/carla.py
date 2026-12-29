#!/usr/bin/env python3
"""Build strict CARLA manifests with shared or per-stream text conditions.

Formal per-stream rows are admitted only when all three captions, videos and
77-frame camera trajectories are present and valid. Bad clips are reported and
skipped; configuration/schema errors remain fatal.
"""
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np


STREAM_SENSORS = {"a": "mono_a", "b": "mono_b", "pano": "cube_front"}
VIDEO_SENSORS = {"a": "mono_a", "b": "mono_b", "pano": "panorama_erp"}
TRAJECTORY_DIRECTORY = re.compile(r"traj_\d+")


class ClipRejected(ValueError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def is_trajectory_directory(path):
    """Accept completed trajectory directories, never retry/partial artifacts."""
    return path.is_dir() and TRAJECTORY_DIRECTORY.fullmatch(path.name) is not None


def valid_transform(value, label, right_handed=False):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ClipRejected("camera_trajectory", f"{label}: expected one finite 4x4 transform")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
        raise ClipRejected("camera_trajectory", f"{label}: invalid homogeneous last row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3):
        raise ClipRejected("camera_trajectory", f"{label}: non-orthonormal rotation")
    determinant = np.linalg.det(rotation)
    expected = 1.0 if right_handed else abs(determinant)
    if not np.isclose(expected, 1.0, atol=2e-3):
        raise ClipRejected("camera_trajectory", f"{label}: invalid rotation determinant {determinant}")
    if right_handed and determinant < 0:
        raise ClipRejected("camera_trajectory", f"{label}: expected right-handed rotation")
    return matrix


def convert_poses(frames, translation_scale, clip_id):
    # CARLA world -> right-handed world; native ERP axes -> optical axes.
    reflect = np.diag([1., -1., 1., 1.])
    native_to_optical = np.eye(4)
    native_to_optical[:3, :3] = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]

    def read(frame, sensor, frame_index):
        try:
            value = frame["sensors"][sensor]["T_world_from_camera_optical"]
        except (KeyError, TypeError) as error:
            raise ClipRejected(
                "camera_trajectory", f"{clip_id}: missing {sensor} pose at frame {frame_index}"
            ) from error
        return reflect @ valid_transform(value, f"{clip_id}/{sensor}/frame_{frame_index}")

    origin = read(frames[0], "cube_front", 0) @ native_to_optical
    try:
        inverse_origin = np.linalg.inv(origin)
    except np.linalg.LinAlgError as error:
        raise ClipRejected("camera_trajectory", f"{clip_id}: singular panorama origin") from error
    result = {}
    for key, sensor in STREAM_SENSORS.items():
        poses = np.stack([
            inverse_origin @ read(frame, sensor, index)
            @ (native_to_optical if key == "pano" else np.eye(4))
            for index, frame in enumerate(frames)
        ])
        poses[:, :3, 3] *= translation_scale
        for index, pose in enumerate(poses):
            valid_transform(pose, f"{clip_id}/{key}/converted_{index}", right_handed=True)
        result[key] = poses.tolist()
    return result


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
    return rows


def atomic_jsonl(path, rows):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def read_calibration(path, clip_id):
    try:
        calibration = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ClipRejected("calibration", f"{clip_id}: unreadable calibration.json") from error
    result = {}
    for key in ("a", "b"):
        sensor = STREAM_SENSORS[key]
        try:
            item = calibration["sensors"][sensor]
            matrix = np.asarray(item["K"], dtype=np.float64)
            height, width = int(item["height"]), int(item["width"])
        except (KeyError, TypeError, ValueError) as error:
            raise ClipRejected("calibration", f"{clip_id}: incomplete {sensor} calibration") from error
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                or abs(np.linalg.det(matrix)) < 1e-12 or min(height, width) <= 0):
            raise ClipRejected("calibration", f"{clip_id}: invalid {sensor} intrinsics/image size")
        result[key] = {"K": matrix.tolist(), "source_hw": [height, width]}
    return result


def build_record(clip, root, args, world_captions, perspective_captions, stage1):
    clip_id = clip.relative_to(root).as_posix()
    missing = []
    if clip_id not in world_captions:
        missing.append("pano")
    if args.perspective_captions:
        missing.extend(key for key in ("a", "b") if (clip_id, key) not in perspective_captions)
    if missing:
        raise ClipRejected("captions", f"{clip_id}: missing caption(s): {','.join(missing)}")
    if args.stage1_index and clip_id not in stage1:
        raise ClipRejected("stage1", f"{clip_id}: missing Stage1 initial panorama")

    frames_path = clip / "frames.jsonl"
    try:
        frames = load_jsonl(frames_path)
    except (OSError, ValueError) as error:
        raise ClipRejected("frames", f"{clip_id}: unreadable frames.jsonl: {error}") from error
    if len(frames) < args.num_frames:
        raise ClipRejected("frames", f"{clip_id}: only {len(frames)} frames, need {args.num_frames}")
    frames = frames[:args.num_frames]
    if [frame.get("index") for frame in frames] != list(range(args.num_frames)):
        raise ClipRejected("frames", f"{clip_id}: non-contiguous frame indices")
    try:
        timestamps = np.asarray([frame["relative_time_seconds"] for frame in frames], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ClipRejected("timestamps", f"{clip_id}: missing/invalid timestamps") from error
    differences = np.diff(timestamps)
    if (not np.isfinite(timestamps).all() or not np.isfinite(differences).all()
            or differences.size == 0 or differences[0] <= 0
            or not np.allclose(differences, differences[0], atol=1e-4)):
        raise ClipRejected("timestamps", f"{clip_id}: timestamps are non-finite, non-positive or irregular")

    intrinsics = read_calibration(clip / "calibration.json", clip_id)
    poses = convert_poses(frames, args.translation_scale, clip_id)
    videos = {}
    for key, sensor in VIDEO_SENSORS.items():
        video = clip / "videos" / f"{sensor}.mp4"
        if not video.is_file() or video.stat().st_size <= 0:
            raise ClipRejected("videos", f"{clip_id}: missing/empty {sensor}.mp4")
        videos[key] = video

    row = {
        "sample_id": clip_id,
        "num_frames": args.num_frames,
        "fps": float(1 / differences[0]),
        "translation_scale": args.translation_scale,
        "coordinate_system": "panoworld_native_common",
        "pano_initial_source": "oracle_gt" if args.oracle_gt_initial else "stage1",
        "streams": {},
    }
    if args.source_name:
        row["source_name"] = args.source_name
    if args.perspective_captions:
        row["prompt_schema"] = "per_stream_v1"
        row["prompts"] = {
            "a": perspective_captions[(clip_id, "a")],
            "b": perspective_captions[(clip_id, "b")],
            "pano": world_captions[clip_id],
        }
    else:
        row["prompt_schema"] = "shared_v1"
        row["prompt"] = world_captions[clip_id]
    for key in ("a", "b", "pano"):
        stream = {"video": str(videos[key]), "c2w": poses[key]}
        if key != "pano":
            stream.update(intrinsics[key])
        elif args.stage1_index:
            stream["initial_image"] = str(Path(stage1[clip_id]).resolve())
        row["streams"][key] = stream
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--source-name", help="Optional caption source_name filter, e.g. expanded or scenes")
    parser.add_argument("--captions", required=True, help="World-caption JSONL used by the pano stream")
    parser.add_argument("--perspective-captions", help="Perspective-caption JSONL with one row per (clip_id, stream a/b)")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sites", help="Text file: one site_XXXX/scene_XXXX per line")
    selection.add_argument("--clips", help="Text file: one exact site_XXXX/traj_YY or scene_XXX/traj_YY per line")
    selection.add_argument("--all-clips", action="store_true", help="Select every */traj_* directory under dataset-root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--rejects-output", help="JSONL report for clips excluded by data eligibility checks")
    parser.add_argument("--summary-output", help="JSON summary of selected/rejected counts")
    parser.add_argument("--translation-scale", type=float, required=True)
    parser.add_argument("--num-frames", type=int, default=77)
    parser.add_argument("--stage1-index")
    parser.add_argument("--oracle-gt-initial", action="store_true")
    args = parser.parse_args()
    if args.num_frames < 5 or (args.num_frames - 1) % 4 or args.translation_scale <= 0:
        parser.error("Need 4k+1 frames and positive common translation scale")
    if bool(args.stage1_index) == args.oracle_gt_initial:
        parser.error("Choose exactly one of --stage1-index / --oracle-gt-initial")
    for path in (args.output, args.rejects_output, args.summary_output):
        if path and Path(path).exists():
            raise FileExistsError(path)

    world_captions = {}
    for row in load_jsonl(args.captions):
        if args.source_name and row.get("source_name") not in (None, args.source_name):
            continue
        if row.get("caption_scope", "world_clip") != "world_clip" or row.get("stream") is not None:
            raise ValueError("--captions must contain world_clip rows without a stream")
        if row.get("frame_index") == 0 and isinstance(row.get("caption"), str) and row["caption"].strip():
            if row["clip_id"] in world_captions:
                raise ValueError(f"Duplicate world caption: {row['clip_id']}")
            world_captions[row["clip_id"]] = row["caption"].strip()

    perspective_captions = {}
    if args.perspective_captions:
        for row in load_jsonl(args.perspective_captions):
            if args.source_name and row.get("source_name") not in (None, args.source_name):
                continue
            stream = row.get("stream")
            if row.get("caption_scope") != "perspective_clip":
                raise ValueError("--perspective-captions must contain perspective_clip rows")
            if (row.get("frame_index") != 0 or stream not in ("a", "b")
                    or not isinstance(row.get("caption"), str) or not row["caption"].strip()):
                raise ValueError("Perspective captions require frame_index=0, stream a/b and non-empty caption")
            key = (row["clip_id"], stream)
            if key in perspective_captions:
                raise ValueError(f"Duplicate perspective caption: {key}")
            perspective_captions[key] = row["caption"].strip()

    stage1 = {}
    if args.stage1_index:
        for row in load_jsonl(args.stage1_index):
            if args.source_name and row.get("source_name") not in (None, args.source_name):
                continue
            if row.get("frame_index") != 0 or not Path(row["image"]).is_file():
                raise ValueError("Stage1 index must identify existing frame-0 ERP images")
            stage1[row["clip_id"]] = row["image"]

    root = Path(args.dataset_root).resolve()
    if not root.is_dir():
        raise ValueError(f"Unknown dataset root: {root}")
    if args.all_clips:
        clip_paths = sorted(
            path.resolve() for path in root.glob("*/traj_*")
            if is_trajectory_directory(path)
        )
    elif args.sites:
        sites = [line.strip() for line in Path(args.sites).read_text().splitlines() if line.strip()]
        clip_paths = []
        for site in sites:
            if Path(site).name != site or not (root / site).is_dir():
                raise ValueError(f"Unknown/invalid site {site}")
            clip_paths.extend(sorted(
                path.resolve() for path in (root / site).glob("traj_*")
                if is_trajectory_directory(path)
            ))
    else:
        clip_ids = [line.strip() for line in Path(args.clips).read_text().splitlines() if line.strip()]
        if len(set(clip_ids)) != len(clip_ids):
            raise ValueError("Duplicate clip id in --clips")
        clip_paths = []
        for clip_id in clip_ids:
            relative = Path(clip_id)
            if (relative.is_absolute() or len(relative.parts) != 2
                    or TRAJECTORY_DIRECTORY.fullmatch(relative.parts[1]) is None):
                raise ValueError(f"Unsafe clip id: {clip_id}")
            clip = (root / relative).resolve()
            if not clip.is_relative_to(root) or not clip.is_dir():
                raise ValueError(f"Unknown clip: {clip_id}")
            clip_paths.append(clip)
    if not clip_paths:
        raise ValueError("Selection contains no clip directories")

    rows, rejects = [], []
    for clip in clip_paths:
        clip_id = clip.relative_to(root).as_posix()
        try:
            rows.append(build_record(
                clip, root, args, world_captions, perspective_captions, stage1
            ))
        except ClipRejected as error:
            rejects.append({
                "source_name": args.source_name,
                "clip_id": clip_id,
                "reason": error.reason,
                "message": str(error),
            })
    if not rows:
        raise ValueError(f"No eligible clips; rejected={dict(Counter(r['reason'] for r in rejects))}")
    sample_ids = [row["sample_id"] for row in rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate sample_id after eligibility filtering")

    atomic_jsonl(args.output, rows)
    if args.rejects_output:
        atomic_jsonl(args.rejects_output, rejects)
    summary = {
        "source_name": args.source_name,
        "discovered": len(clip_paths),
        "selected": len(rows),
        "rejected": len(rejects),
        "rejected_by_reason": dict(sorted(Counter(row["reason"] for row in rejects).items())),
        "prompt_schema": "per_stream_v1" if args.perspective_captions else "shared_v1",
        "requirements": {
            "captions": ["a", "b", "pano"] if args.perspective_captions else ["shared"],
            "camera_trajectories": ["mono_a", "mono_b", "cube_front"],
            "videos": ["mono_a", "mono_b", "panorama_erp"],
            "num_frames": args.num_frames,
        },
        "output": str(Path(args.output).resolve()),
    }
    if args.summary_output:
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = summary_path.with_suffix(summary_path.suffix + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, summary_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
