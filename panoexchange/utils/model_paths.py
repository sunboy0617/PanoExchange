from pathlib import Path
from .settings import settings,activate_dependencies
_s=settings()
WAN22_DIR=Path(_s['wan22_dir']).expanduser().resolve()
WAN22_TOKENIZER=WAN22_DIR/'google/umt5-xxl'
WAN22_T5=WAN22_DIR/'models_t5_umt5-xxl-enc-bf16.pth'
WAN22_VAE=WAN22_DIR/'Wan2.2_VAE.pth'
WAN22_DIT_SHARDS=[WAN22_DIR/f'diffusion_pytorch_model-{i:05d}-of-00003.safetensors' for i in range(1,4)]
def wan22_model_configs():
 activate_dependencies()
 from diffsynth.pipelines.wan_video_new import ModelConfig
 return [ModelConfig(path=str(WAN22_T5)),ModelConfig(path=list(map(str,WAN22_DIT_SHARDS))),ModelConfig(path=str(WAN22_VAE))]
