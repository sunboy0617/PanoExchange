# Third-party provenance and licensing

`third_party/diffsynth` is a source-only copy of the local PanoWorld DiffSynth fork. `third_party/DiffSynth_LICENSE` preserves the license file found in that source tree. Review upstream provenance and modifications before redistribution.

Stage 1 includes local FLUX Fill and conditioning code copied from MoVerse. The source tree did not supply a root license in the inspected location; its upstream attribution and redistribution permissions must be reviewed before public release.

Wan, FLUX, Gimbal, FunCamera, DA3, model checkpoints and datasets are external dependencies/assets. No model weights or datasets are bundled. Their licenses and download terms must be documented separately. DA3 source is bundled under `third_party/depth_anything_3`, including its LICENSE, LICENSE.GenRec and source provenance note. Set `da3_source` to this repository's `third_party` directory. DA3 model weights remain external.

This working repository does not yet assign a license to the complete project. Provenance does not itself grant permission to redistribute.
