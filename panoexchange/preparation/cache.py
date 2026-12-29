#!/usr/bin/env python3
"""Encode synchronized RGB videos, separate first-frame images, and text once.

No future depth input. Cache provenance includes exact source/config fingerprint.
Run per shard on separate GPUs; shard manifests are deliberately separate.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from panoexchange.utils.settings import activate_dependencies
activate_dependencies()
import torch
import numpy as np
from PIL import Image
from panoexchange.stage2.wan.runtime import load_pipe, read_config
from panoexchange.stage2.wan.geometry import STREAMS
from panoexchange.stage2.wan.data import validate_record


# Full-frame VAE encoding is intentionally fingerprinted separately from the
# previous tiled cache. Tiled and non-tiled VAE outputs must never be mixed in
# one training manifest even though both use cache schema 2.
CACHE_ENCODING = "fullframe_oracle_first_latent_shared_negative_v1"


def read_video(path, count, hw, start_frame=0):
    import imageio.v2 as imageio
    h,w = hw
    reader = imageio.get_reader(path)
    try:
        if type(start_frame) is not int or start_frame < 0:
            raise ValueError('Invalid start_frame')
        frames = [Image.fromarray(reader.get_data(start_frame+i)).convert("RGB").resize((w,h), Image.Resampling.LANCZOS) for i in range(count)]
    finally:
        reader.close()
    return frames


def pixels(frames, device):
    a = np.stack([np.asarray(im, dtype=np.float32)/127.5-1 for im in frames])
    return torch.from_numpy(a).permute(3,0,1,2).to(device=device, dtype=torch.bfloat16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--output-manifest", required=True)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()
    cfg = read_config(args.config)
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard")
    output = Path(args.output_manifest)
    if output.exists():
        raise FileExistsError("Use a new shard manifest name; completed cache tensors are reusable")
    rows = [json.loads(s) for s in Path(args.manifest).read_text().splitlines() if s.strip()][args.shard_index::args.num_shards]
    pipe = load_pipe("cuda", "encoders")
    pipe.text_encoder.requires_grad_(False).eval()
    pipe.vae.requires_grad_(False).eval()
    cache_root = Path(args.cache_root).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as log, torch.no_grad():
        # Classifier-free dropout/inference uses the same empty prompt for
        # every sample and every stream. Encode it once per worker; using the
        # same tensor object for a/b/pano lets torch.save deduplicate storage.
        shared_negative = pipe.prompter.encode_prompt(
            "", positive=False, device="cuda")[0].cpu()
        for row in rows:
            if row["num_frames"] != cfg["num_frames"]:
                raise ValueError("Manifest/config frame count mismatch")
            # File metadata ensures changed Stage1/source files invalidate cache.
            source_stats = []
            for s in row["streams"].values():
                for key in ("video", "initial_image"):
                    if key in s:
                        st = Path(s[key]).stat()
                        source_stats.append([s[key],st.st_size,st.st_mtime_ns])
            fingerprint = hashlib.sha256(json.dumps({
                "row": row,
                "sizes": cfg["sizes"],
                "sources": source_stats,
                "schema": 2,
            }, sort_keys=True).encode()).hexdigest()
            dest = cache_root/(fingerprint+".pt")
            if dest.exists():
                cached = torch.load(dest, map_location="cpu", weights_only=True)
                validate_record(cached)
                if cached.get("fingerprint") != fingerprint:
                    raise ValueError("Cache fingerprint mismatch")
            else:
                prompt_schema = row.get("prompt_schema", "shared_v1")
                if prompt_schema == "per_stream_v1":
                    prompts = row.get("prompts")
                    if not isinstance(prompts, dict) or set(prompts) != set(STREAMS):
                        raise ValueError(f"per_stream_v1 requires prompts for {STREAMS}")
                    if any(not isinstance(prompts[key], str) or not prompts[key].strip() for key in STREAMS):
                        raise ValueError("Every stream prompt must be a non-empty string")
                    context = {
                        key: pipe.prompter.encode_prompt(prompts[key], positive=True, device="cuda")[0].cpu()
                        for key in STREAMS
                    }
                    negative_context = {key: shared_negative for key in STREAMS}
                elif prompt_schema == "shared_v1":
                    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                        raise ValueError("shared_v1 requires one non-empty prompt")
                    context = pipe.prompter.encode_prompt(row["prompt"], positive=True, device="cuda")[0].cpu()
                    negative_context = shared_negative
                else:
                    raise ValueError(f"Unsupported prompt schema: {prompt_schema}")
                result = {"schema":2, "cache_encoding":CACHE_ENCODING,
                          "fingerprint":fingerprint, "sample_id":row["sample_id"],
                          "coordinate_system":row["coordinate_system"], "fps":row["fps"],
                          "translation_scale":row["translation_scale"], "pano_initial_source":row["pano_initial_source"],
                          "prompt_schema":prompt_schema, "context":context,
                          "negative_context":negative_context, "streams":{}}
                for key in STREAMS:
                    s = row["streams"][key]
                    h,w = cfg["sizes"][key]
                    if h%32 or w%32:
                        raise ValueError("Wan dimensions must be multiples of 32")
                    images = read_video(s["video"], row["num_frames"], (h,w), s.get('start_frame', 0))
                    # Wan VAE consumes RGB tensors, but moves each input to its
                    # execution device internally. Keep pixels on CPU here to
                    # avoid a redundant GPU -> CPU -> GPU round trip.
                    z = pipe.vae.encode([pixels(images,"cpu")], device="cuda", tiled=False)[0].cpu()
                    if "initial_image" in s:
                        initial = Image.open(s["initial_image"]).convert("RGB").resize(
                            (w,h), Image.Resampling.LANCZOS)
                        z0 = pipe.vae.encode(
                            [pixels([initial],"cpu")], device="cuda", tiled=False)[0].cpu()
                    else:
                        # Oracle GT initial image is exactly video frame zero.
                        # Wan's causal VAE produces the identical first latent;
                        # retain a view so torch.save also shares its storage.
                        z0 = z[:, :1]
                    pose_rgb = torch.tensor(s["c2w"], dtype=torch.float32)
                    pose = pose_rgb[::4]
                    st = {"target":z, "initial":z0, "latent_shape":list(z.shape), "c2w":pose, "image_hw":[h,w],
                          "frame_indices":torch.arange(z.shape[1])*4}
                    if 'start_frame' in s:
                        st['source_frame_indices'] = torch.arange(z.shape[1])*4+s['start_frame']
                    if key != "pano":
                        K = torch.tensor(s["K"], dtype=torch.float32)
                        K[0] *= w/s["source_hw"][1]
                        K[1] *= h/s["source_hw"][0]
                        st["K"] = K
                        st["c2w_rgb"] = pose_rgb
                    result["streams"][key] = st
                validate_record(result)
                tmp = dest.with_suffix(f".{os.getpid()}.tmp")
                torch.save(result, tmp)
                os.replace(tmp, dest)
            log.write(json.dumps({"sample_id":row["sample_id"], "cache":str(dest), "fingerprint":fingerprint})+"\n")
            log.flush()
            print(f"Prepared {row['sample_id']}", flush=True)


if __name__ == "__main__":
    main()
