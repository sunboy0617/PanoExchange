"""Compact, reusable DA3 predictions; dense meshes are reconstructed only in memory."""
from math import prod

import numpy as np
import torch

DEPTH_CACHE_SCHEMA = 1


def _pack_mask(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    return torch.from_numpy(np.packbits(mask.reshape(-1), bitorder="little").copy())


def _unpack_mask(bits, shape):
    if torch.is_tensor(bits):
        bits = bits.detach().cpu().numpy()
    flat = np.unpackbits(np.asarray(bits, dtype=np.uint8), count=prod(shape), bitorder="little")
    return flat.reshape(shape).astype(bool)


def encode_view(prediction):
    depth = np.asarray(prediction["depth"], dtype=np.float32)
    confidence = np.asarray(prediction["confidence"], dtype=np.float32)
    valid = np.asarray(prediction["valid"], dtype=bool)
    if depth.shape != confidence.shape or depth.shape != valid.shape or depth.ndim != 2:
        raise ValueError("Inconsistent DA3 depth/confidence/mask shapes")
    if not np.isfinite(depth[valid]).all() or not np.isfinite(confidence[valid]).all():
        raise ValueError("Non-finite valid DA3 prediction")
    if np.any(depth[valid] <= 0) or np.any((confidence[valid] < 0) | (confidence[valid] > 1)):
        raise ValueError("Invalid DA3 depth or confidence range")
    return {
        "name": str(prediction["name"]),
        "stream": str(prediction["stream"]),
        "shape": torch.tensor(depth.shape, dtype=torch.int32),
        "depth": torch.from_numpy(np.where(valid, depth, 0).astype(np.float16)),
        "confidence": torch.from_numpy(np.where(valid, confidence, 0).astype(np.float16)),
        "valid_bits": _pack_mask(valid),
        "K": torch.from_numpy(np.asarray(prediction["K"], dtype=np.float32).copy()),
        "pose": torch.from_numpy(np.asarray(prediction["pose"], dtype=np.float32).copy()),
    }


def decode_view(view):
    shape = tuple(int(x) for x in view["shape"].tolist())
    depth = view["depth"].detach().cpu().float().numpy().reshape(shape)
    confidence = view["confidence"].detach().cpu().float().numpy().reshape(shape)
    valid = _unpack_mask(view["valid_bits"], shape)
    return {
        "name": view["name"],
        "stream": view["stream"],
        "depth": depth,
        "confidence": confidence,
        "valid": valid,
        "K": view["K"].detach().cpu().float().numpy(),
        "pose": view["pose"].detach().cpu().float().numpy(),
        # Correspondence construction never consumes surface RGB. A zero image
        # keeps the generic raycaster usable for geometry-only diagnostics.
        "rgb": np.zeros((*shape, 3), dtype=np.uint8),
    }


def make_depth_cache(predictions, identity):
    payload = {
        "schema": DEPTH_CACHE_SCHEMA,
        "representation": "da3_depth_fp16_bitmask_v1",
        "identity": identity,
        "views": [encode_view(value) for value in predictions],
    }
    validate_depth_cache(payload, identity)
    return payload


def validate_depth_cache(payload, expected_identity=None):
    if payload.get("schema") != DEPTH_CACHE_SCHEMA or payload.get("representation") != "da3_depth_fp16_bitmask_v1":
        raise ValueError("Wrong DA3 depth cache schema")
    if expected_identity is not None and payload.get("identity") != expected_identity:
        raise ValueError("DA3 depth cache identity mismatch")
    names = []
    for view in payload.get("views", []):
        decoded = decode_view(view)
        names.append(decoded["name"])
        if decoded["K"].shape != (3, 3) or decoded["pose"].shape != (4, 4):
            raise ValueError("Invalid cached camera geometry")
        if not decoded["valid"].any():
            raise ValueError(f"No valid cached depth: {decoded['name']}")
        if not np.isfinite(decoded["depth"][decoded["valid"]]).all():
            raise ValueError("Non-finite cached depth")
    if len(names) != 8 or names[:2] != ["a", "b"] or len(set(names)) != len(names):
        raise ValueError(f"Expected A/B plus six unique pano faces, got {names}")


def depth_reports(payload):
    reports = []
    for item in payload["views"]:
        view = decode_view(item)
        valid = view["valid"]
        reports.append({
            "source": view["name"],
            "stream": view["stream"],
            "processed_hw": list(view["depth"].shape),
            "valid_fraction": float(valid.mean()),
            "median_depth_m": float(np.median(view["depth"][valid])),
        })
    return reports


def meshes_from_depth_cache(payload, scale, edge_threshold):
    from .geometry import mesh_from_depth

    validate_depth_cache(payload)
    meshes = []
    for item in payload["views"]:
        view = decode_view(item)
        mesh = mesh_from_depth(view["rgb"], view["depth"], view["confidence"], view["valid"],
                               view["K"], view["pose"], float(scale), float(edge_threshold))
        mesh["source_name"] = view["name"]
        meshes.append(mesh)
    return meshes
