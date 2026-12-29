# Joint video generation examples

All examples include their own first-frame images, complete prompts and calibrated
camera trajectories. They do not require caption generation, original datasets,
GT panorama/depth, or existing latent caches.

Install the unified environment and configure `.local/runtime.json` as described
in the [root README](../README.md). Use the same Python executable for
`stage1_python` and `stage2_python`, and this repository's `third_party` directory
for `da3_source`. Trained checkpoints are required and are not yet publicly available.

| Example | Agents | Stage 1 steps | Run from repository root |
|---|---:|---:|---|
| `carla_night` | 2 | 30 | `GPU=0 bash scripts/inference/demo_2agent.sh` |
| `carla_3agent` | 3 | 50 | `GPU=0 bash scripts/inference/demo_3agent.sh` |
| `carla_4agent` | 4 | 50 | `GPU=0 bash scripts/inference/demo_4agent.sh` |

Each invocation uses one GPU. All profiles use Stage 1 checkpoint 5700 and Stage 2
`release_full_v1/checkpoint-010000`; `weights.json` records tested adapter hashes.
Stage 1 seed is 123. Stage 2 uses 50 steps, seed 42, perspective guidance 3 and
panorama guidance 5. The shared perspective model handles all agents.

Each example contains:

- `*_first.png`: perspective first-frame images.
- `prompts.json`: static Stage 1 description and per-stream video prompts.
- `cameras.json`: 77 poses per stream and perspective intrinsics.
- `case.json`: relative input references, agent count and coordinate conventions.
- `demo.json`: sampling parameters and checkpoint setting keys.
- `checksums.json`: input integrity hashes.

Use `--stage stage1` and then `--stage stage2` for separate phases. Use
`--settings /path/to/runtime.json` to select another local model configuration.
A lightweight input check is available with
`python demo.py --example carla_night --check-inputs`.

Generated images/videos are written to `outputs/demos/<example>/`; intermediate
artifacts go to `cache/demos/<example>/`. Results are generated locally, not
bundled in these directories. Videos have 77 frames at 15 fps. Perspective output
is 832×480, panoramic video 960×480, and Stage 1 panorama 1920×960 (width×height).

Changing inputs, checkpoints, code or sampling parameters requires fresh run
paths via `--output-dir` and `--cache-dir`; matching completed phases can be reused.
Both checkpoint configurations are currently needed even for Stage 1-only runs.

See [camera conventions and input format](../docs/inputs.md) and
[preprocessing tools](../docs/preprocessing.md).
