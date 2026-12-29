def make_vae():
 import torch
 from panoexchange.utils.model_paths import WAN22_TOKENIZER,wan22_model_configs
 from diffsynth.pipelines.wan_video_new import ModelConfig,WanVideoPipeline
 return WanVideoPipeline.from_pretrained(device='cuda',torch_dtype=torch.bfloat16,model_configs=[wan22_model_configs()[2]],tokenizer_config=ModelConfig(path=str(WAN22_TOKENIZER)))
