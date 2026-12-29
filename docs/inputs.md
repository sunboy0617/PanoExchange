# Inference input contract

The unified entry point reads one JSON case. It does not accept an old training manifest directly.

Required top-level keys:

- `sample_id`: relative identifier without `..`.
- `num_agents`: 2, 3 or 4.
- `coordinate_system`: `panoworld_native_common`.
- `num_frames`: 77; `fps`: 15.
- `translation_scale`: positive scale used by the existing native pose representation. Translations divided by this value are metres.
- `stage1_prompt`: static scene caption.
- `prompts`: nonempty captions for `a`, `b`, optionally `c`, `d`, and `pano`.
- `streams`: the same keys as prompts. Every stream has a sequence of 77 `c2w` matrices, each 4×4. Perspective streams additionally have `initial_image`, `source_hw: [height,width]`, and a 3×3 intrinsic matrix `K` calibrated for that image.

Initial-image paths may be relative to the JSON. Future RGB and GT depth are not inference inputs. The panoramic stream supplies its actual target camera poses; the loader does not invent a midpoint or centroid. Native coordinate conventions must match the original conversion routines in `panoexchange/data/carla.py` and `stage2/wan/geometry.py`. Do not rename arbitrary OpenCV poses to this coordinate system without conversion.

The copied inference path samples the 77 camera poses at indices 0,4,...,76 for 20 latent time steps. Profile dimensions are 480×832 for perspective streams and 480×960 for panorama streams (height×width); projection and Stage 1 completion use 960×1920.

Each run writes stage images/videos under `outputs/<run>/<sample_id>` and cached projection/depth/latents/correspondences under `cache/<run>/<sample_id>`. Completed phases are reusable only with matching input/settings fingerprints. Use new run directories when changing checkpoints, seeds or inputs. Use separate processes for different agent counts.

Three bundled examples cover 2, 3 and 4 agents; see [the example guide](../examples/README.md). `--check-inputs` validates structure and basic camera/image integrity; it does not prove camera convention or geometric correctness.

## Bundled split-file examples

A case may reference `prompts_file` and `cameras_file` relative to its own directory.
The prompts JSON contains `stage1`, `a`, `b`, `pano`; the cameras JSON contains
the `streams` mapping described above. Relative `initial_image` paths are resolved
against the case directory. See `examples/README.md` for executable examples.
The effective Stage 1 prompt (including model trigger/style suffix) is saved by
the inference engine in `cache/<run>/<sample_id>/stage1.json`.
