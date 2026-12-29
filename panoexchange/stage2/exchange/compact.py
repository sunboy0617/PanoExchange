"""Compact, neighborhood-independent surface-center sidecars."""
import numpy as np


FIELDS = ("center_grid", "valid", "visible", "confidence", "projected_depth")


def compact_source(surface_centers):
    """Quantize only model-independent center geometry.

    No local offsets or per-neighbor masks are persisted.  Consequently one
    sidecar can be reused by 1x1/3x3/5x5/7x7 training runs.
    """
    missing = set(FIELDS) - set(surface_centers)
    if missing:
        raise ValueError(f"Missing surface-center fields: {sorted(missing)}")
    center = np.asarray(surface_centers["center_grid"], np.float32)
    valid = np.asarray(surface_centers["valid"], bool)
    visible = np.asarray(surface_centers["visible"], bool)
    confidence = np.asarray(surface_centers["confidence"], np.float32)
    depth = np.asarray(surface_centers["projected_depth"], np.float32)
    if center.shape[-1] != 2 or valid.shape != center.shape[:-1]:
        raise ValueError("Invalid surface-center shape")
    if visible.shape != valid.shape or confidence.shape != valid.shape or depth.shape != valid.shape:
        raise ValueError("Inconsistent surface-center fields")
    if np.any(visible & ~valid):
        raise ValueError("Visible centers must also be valid projections")
    if not np.isfinite(center).all() or not np.isfinite(confidence).all() or not np.isfinite(depth).all():
        raise ValueError("Non-finite surface-center geometry")
    tolerance = 1e-5
    if (np.any((confidence < -tolerance) | (confidence > 1 + tolerance))
            or np.any(depth < -tolerance)):
        raise ValueError(
            "Invalid surface confidence/depth: "
            f"confidence=[{confidence.min()}, {confidence.max()}], depth_min={depth.min()}"
        )
    # Keep the stored contract exact after tolerating only floating-point noise.
    confidence = np.clip(confidence, 0.0, 1.0)
    depth = np.maximum(depth, 0.0)
    return {
        "center_grid": np.ascontiguousarray(center.astype(np.float16)),
        "valid": np.ascontiguousarray(valid),
        "visible": np.ascontiguousarray(visible),
        "confidence": np.ascontiguousarray(confidence.astype(np.float16)),
        # Keep metric/world-scale depth in fp32; unlike normalized image
        # coordinates it can legally exceed fp16 range in open scenes.
        "projected_depth": np.ascontiguousarray(depth.astype(np.float32)),
    }

