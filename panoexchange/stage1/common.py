"""Shared paths, configuration, prompt and model loading for Stage1 only."""
import json
import logging
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from .prompt_builder import build_pano_prompt

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path, records):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        for row in records: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    from panoexchange.utils.settings import settings
    assets=settings()
    cfg['base_model']=assets['flux_model']
    cfg['gimbal_lora']=assets['gimbal_lora']
    cfg['root'] = str(Path(cfg.get('root', ROOT)).resolve())
    for key in ['base_model', 'gimbal_lora', 'train_manifest', 'val_manifest', 'output_dir']:
        if cfg.get(key):
            p = Path(cfg[key]); cfg[key] = str(p if p.is_absolute() else Path(cfg['root']) / p)
    h,w = cfg['resolution']['height'],cfg['resolution']['width']
    if w != 2*h or h % 16: raise ValueError('ERP must be 2:1, height divisible by 16.')
    if cfg['training']['batch_size'] < 1: raise ValueError('batch_size must be positive.')
    if not 0 <= cfg['data'].get('caption_dropout',0) <= 1: raise ValueError('Invalid dropout.')
    return cfg

def pano_prompt(caption, back_prompt=''):
    if not isinstance(caption,str) or not caption.strip():
        raise ValueError('Missing caption; supply clip captions before training/inference.')
    return build_pano_prompt(caption.strip(), back_prompt)

def patch_peft_non_tp_loading():
    """Avoid PEFT 0.19's unnecessary TP imports for ordinary FLUX/DDP LoRA loading.

    Process-local only: genuine TP layers keep the original sharding behavior.
    Also applies to PEFT state restoration when resuming this training process.
    """
    import peft.utils.save_and_load as saving
    from peft.tuners.lora.layer import LoraLayer
    original=saving._maybe_shard_state_dict_for_tp
    if getattr(original,'_stage1_non_tp_guard',False):return

    def guarded(model,state_dict,adapter_name):
        for module in model.modules():
            if isinstance(module,LoraLayer):
                base=module.get_base_layer()
                if (getattr(base,'_hf_tp_plan',None) is not None and
                        getattr(base,'_hf_device_mesh',None) is not None):
                    return original(model,state_dict,adapter_name)
        return None

    guarded._stage1_non_tp_guard=True
    saving._maybe_shard_state_dict_for_tp=guarded

class _ClipTruncationFilter(logging.Filter):
    def filter(self,record):
        # Preserve T5 truncation warnings and all other warnings/errors.
        return not (record.levelno==logging.WARNING and record.getMessage().startswith(
            'The following part of your input was truncated because CLIP can only handle sequences up to'))

def configure_prompt_logging():
    logger=logging.getLogger('fluxfill_pipeline')
    if not any(isinstance(item,_ClipTruncationFilter) for item in logger.filters):
        logger.addFilter(_ClipTruncationFilter())

def make_pipeline(cfg, device='cpu', adapter=None):
    import torch
    from .fluxfill_pipeline import FluxFillPipeline
    patch_peft_non_tp_loading()
    configure_prompt_logging()
    pipe=FluxFillPipeline.from_pretrained(cfg['base_model'],torch_dtype=torch.bfloat16)
    gimbal_path = Path(cfg['gimbal_lora'])
    pipe.load_lora_weights(str(gimbal_path.parent), weight_name=gimbal_path.name,
                           adapter_name='gimbal', local_files_only=True)
    pipe.fuse_lora(lora_scale=1.0,adapter_names=['gimbal'])
    pipe.unload_lora_weights()
    for component in [pipe.transformer,pipe.vae,pipe.text_encoder,pipe.text_encoder_2]:
        component.requires_grad_(False); component.eval()
    if adapter:
        pipe.load_lora_weights(str(adapter), weight_name='pytorch_lora_weights.safetensors',
                               adapter_name='two_view', local_files_only=True)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe

def resolve_targets(transformer, requested):
    import torch
    actual=[name for name,module in transformer.named_modules()
            if isinstance(module,torch.nn.Linear) and
            name.startswith(('transformer_blocks.','single_transformer_blocks.')) and
            any(name.endswith('.'+suffix) for suffix in requested)]
    missing=[suffix for suffix in requested if not any(n.endswith('.'+suffix) for n in actual)]
    if missing: raise ValueError(f'LoRA target suffixes absent in installed model: {missing}')
    if not any(n.startswith('single_transformer_blocks.') for n in actual):
        raise ValueError('No single-block targets selected.')
    return actual

def save_adapter(transformer, directory, adapter_name='two_view'):
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file
    from diffusers.utils import convert_state_dict_to_diffusers
    from .fluxfill_pipeline import FluxFillPipeline
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    state={k:v.detach().cpu().contiguous() for k,v in
           get_peft_model_state_dict(transformer,adapter_name=adapter_name).items()}
    save_file(state,str(out/'adapter_model.safetensors'))
    FluxFillPipeline.save_lora_weights(str(out),
        transformer_lora_layers=convert_state_dict_to_diffusers(state),safe_serialization=True)

