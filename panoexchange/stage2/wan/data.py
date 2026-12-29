import json
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .geometry import STREAMS, validate_poses


def validate_context_field(value, name):
    if isinstance(value, dict):
        if set(value) != set(STREAMS):
            raise ValueError(f"{name} must contain exactly {STREAMS}")
        tensors = value.values()
        per_stream = True
    else:
        tensors = (value,)
        per_stream = False
    for tensor in tensors:
        if not torch.is_tensor(tensor) or tensor.ndim != 2 or not torch.isfinite(tensor).all():
            raise ValueError(f"Bad {name}")
    return per_stream


def validate_record(x, training=True):
    if x.get("schema") != 2:
        raise ValueError("Unsupported cache schema")
    if x.get("coordinate_system") != "panoworld_native_common":
        raise ValueError("Expected explicitly converted common-frame cameras")
    scale = float(x.get("translation_scale", float("nan")))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Cache must record positive model-units/metre translation_scale")
    frames = []
    for key in STREAMS:
        s = x["streams"][key]
        initial = s["initial"]
        shape = s["latent_shape"]
        if initial.ndim != 4 or initial.shape[1] != 1:
            raise ValueError(f"Bad initial latent for {key}")
        if tuple(initial.shape) != (shape[0],1,shape[2],shape[3]) or shape[1] < 2:
            raise ValueError("Expected [C,1,H,W] image latent and >=2 latent timesteps")
        if training and ("target" not in s or tuple(s["target"].shape) != tuple(shape)):
            raise ValueError("Training cache requires complete target video latent")
        pose = s["c2w"]
        validate_poses(pose.unsqueeze(0))
        if pose.shape[0] != shape[1]:
            raise ValueError("Camera/latent temporal length mismatch")
        if "frame_indices" in s:
            indices = torch.as_tensor(s["frame_indices"]).long()
            if not torch.equal(indices,torch.arange(shape[1])*4):
                raise ValueError("Expected latent pose timestamps [0,4,8,...]")
        if key != "pano":
            rgb_pose = s.get("c2w_rgb")
            if rgb_pose is None or rgb_pose.shape[0] != 4 * (shape[1] - 1) + 1:
                raise ValueError(f"{key}: Control-Camera requires all RGB-frame poses")
            validate_poses(rgb_pose.unsqueeze(0))
        frames.append(shape[1])
    if len(set(frames)) != 1:
        raise ValueError("Unsynchronized streams")
    context_is_per_stream = validate_context_field(x["context"], "context")
    negative_is_per_stream = validate_context_field(x["negative_context"], "negative_context")
    if context_is_per_stream != negative_is_per_stream:
        raise ValueError("Positive and negative contexts must use the same structure")
    prompt_schema = x.get("prompt_schema", "shared_v1")
    if prompt_schema not in ("shared_v1", "per_stream_v1"):
        raise ValueError(f"Unsupported prompt schema: {prompt_schema}")
    if (prompt_schema == "per_stream_v1") != context_is_per_stream:
        raise ValueError("prompt_schema does not match cached context structure")


def validate_config(record, config):
    for key in STREAMS:
        s = record["streams"][key]
        if tuple(s["image_hw"]) != tuple(config["sizes"][key]):
            raise ValueError(f"{key}: cache/model resolution mismatch")
        if s["latent_shape"][1] != (config["num_frames"]-1)//4+1:
            raise ValueError("Cache/model frame count mismatch")
        h,w = config["sizes"][key]
        if tuple(s["latent_shape"][-2:]) != (h//16,w//16):
            raise ValueError("Expected Wan2.2 spatial compression of 16")


class CachedDataset(Dataset):
    def __init__(self, manifest, config=None):
        manifest = Path(manifest).resolve()
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        self.paths = [Path(r["cache"]) if Path(r["cache"]).is_absolute() else manifest.parent/r["cache"] for r in rows]
        self.config = config
        if not self.paths or not all(p.is_file() for p in self.paths):
            raise ValueError("Empty manifest or missing cache files")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.load(self.paths[i], map_location="cpu", weights_only=True)
        validate_record(x)
        if self.config is not None:
            validate_config(x, self.config)
        return x


def collate(records):
    per_stream = isinstance(records[0]["context"], dict)
    for record in records:
        if isinstance(record["context"], dict) != per_stream:
            raise ValueError("A batch cannot mix shared and per-stream prompt caches")
        if isinstance(record["negative_context"], dict) != per_stream:
            raise ValueError("Positive and negative context structures differ")
    if per_stream:
        context = {
            key: torch.stack([record["context"][key] for record in records])
            for key in STREAMS
        }
        negative_context = {
            key: torch.stack([record["negative_context"][key] for record in records])
            for key in STREAMS
        }
    else:
        context = torch.stack([record["context"] for record in records])
        negative_context = torch.stack([record["negative_context"] for record in records])
    result = {"context": context, "negative_context": negative_context,
              "initial": {}, "target": {}, "cameras": {}}
    for key in STREAMS:
        ss = [r["streams"][key] for r in records]
        result["initial"][key] = torch.stack([s["initial"] for s in ss])
        if "target" in ss[0]:
            result["target"][key] = torch.stack([s["target"] for s in ss])
        if len({tuple(s["image_hw"]) for s in ss}) != 1:
            raise ValueError("Batch requires fixed per-stream resolutions")
        cam = {"c2w": torch.stack([s["c2w"] for s in ss]), "image_hw": tuple(ss[0]["image_hw"]),
               "frame_indices":torch.stack([torch.as_tensor(s.get("frame_indices",torch.arange(s["latent_shape"][1])*4)).long() for s in ss]),
               "translation_scale": torch.tensor([r["translation_scale"] for r in records],dtype=torch.float32)}
        if key != "pano":
            cam["K"] = torch.stack([s["K"] for s in ss])
            cam["c2w_rgb"] = torch.stack([s["c2w_rgb"] for s in ss])
        result["cameras"][key] = cam
    return result
