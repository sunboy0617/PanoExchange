# Data preprocessing scope

This initial release includes two dataset preparation tools:

- `scripts/preparation/cache.sh`: encode synchronized RGB videos, initial images
  and supplied text into latent/text caches.
- `scripts/preparation/geometry.sh`: estimate first-frame depth with DA3, then
  build point-cloud geometry and correspondence caches.

Automatic caption annotation and dataset collection are not included. The bundled
2/3/4-agent inference examples already contain complete prompts. Running them
requires neither tool: `demo.py` prepares its first-frame-only caches internally.
The dataset preparation CLIs currently operate on A/B/Pano records; this does not
limit the separate 3/4-agent demo inference path.

## Setup

Follow the root README to install the unified environment and configure
`.local/runtime.json`. The geometry tool requires the DA3 weights, while latent
caching requires the Wan text encoder and VAE. No annotation API key is needed.

Inspect the available arguments from the repository root:

```bash
bash scripts/preparation/cache.sh --help
bash scripts/preparation/geometry.sh --help
```

## Dataset manifests

These tools consume JSONL dataset manifests, not the split-file `examples/*/case.json`
format. Each raw record contains `sample_id`, `coordinate_system` set to
`panoworld_native_common`, `translation_scale`, `fps`, `num_frames` (77),
`pano_initial_source`, and `streams` for `a`, `b` and `pano`.

Every stream supplies a `video` path and 77 `c2w` poses. Perspective streams also
supply `source_hw` (height, width) and intrinsics `K`. A separate `initial_image`
may be supplied; otherwise the first video frame is used. Optional `start_frame`
selects a 77-frame segment of a longer video. Use absolute video/image paths.
Camera conventions are described in [inputs.md](inputs.md).

For separate captions, use `prompt_schema: "per_stream_v1"` and a `prompts`
mapping with non-empty `a`, `b`, `pano` strings. Alternatively, `shared_v1` uses
one non-empty `prompt`. This cache contains full target-video latents and is a
dataset preparation artifact, unlike the first-frame-only demo cache.

## Run latent caching, then geometry

Replace `/path/to/raw.jsonl` with your dataset manifest:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/preparation/cache.sh \
  --config configs/stage2/release.yaml \
  --manifest /path/to/raw.jsonl \
  --cache-root "$PWD/cache/dataset_latents" \
  --output-manifest "$PWD/outputs/preparation/latents.jsonl"

CUDA_VISIBLE_DEVICES=0 bash scripts/preparation/geometry.sh \
  --config configs/stage2/release.yaml \
  --raw-manifest /path/to/raw.jsonl \
  --manifest "$PWD/outputs/preparation/latents.jsonl" \
  --cache-root "$PWD/cache/dataset_geometry" \
  --output-manifest "$PWD/outputs/preparation/geometry.jsonl" \
  --mode all
```

Keep the same raw manifest and source files between steps; fingerprints guard
against mixing incompatible caches. Choose a fresh output-manifest filename on
reruns. Geometry output paths must be inside `outputs/` and cache paths inside
`cache/`, unless explicitly configured with `PANOEXCHANGE_OUTPUT_ROOT` and
`PANOEXCHANGE_CACHE_ROOT`.

Depth can also be prepared before captions/latents using `--depth-from-raw
--mode depth`, a raw manifest with initial images/videos and cameras, and no
`--manifest`. Correspondences still require the prepared latent manifest.

Both CLIs support `--shard-index` and `--num-shards`. For parallel runs, assign
one GPU and a distinct output-manifest filename to each shard. Inspect logs and
failure records before merging outputs; do not assume every input was successful.
