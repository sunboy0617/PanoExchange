# carla_4agent: 4-agent example

This directory contains the agents' first-frame RGB images, complete prompts,
and 77 camera poses per stream. Generated results and model weights are not
bundled. Compatible trained checkpoints are required; see the [root README](../../README.md).

After installing the unified environment and configuring model paths, run from
the repository root:

```bash
GPU=0 bash scripts/inference/demo_4agent.sh
```

Add `--stage stage1` or `--stage stage2` to run one stage. Stage 2 requires the
completed Stage 1 outputs and matching settings. Results are written to
`outputs/demos/carla_4agent/`, and caches to `cache/demos/carla_4agent/`.

See [the example guide](../README.md) for sampling settings and input format.
