import copy
import json
from pathlib import Path
import torch
from torch import nn
from .model import JointWan, LoRALinear
from .fun_camera import FunCameraAdapter


TRAIN_STAGES = ("exchange_only", "exchange_lora")


def adapter_parameter_names(model):
    """Return the complete checkpointable adapter state, independent of freezing."""
    parameter_ids = {id(p) for p in model.exchange.parameters()}
    for module in model.modules():
        if isinstance(module, LoRALinear):
            parameter_ids.update(id(p) for p in module.down.parameters())
            parameter_ids.update(id(p) for p in module.up.parameters())
    names = {name for name, parameter in model.named_parameters() if id(parameter) in parameter_ids}
    if not names or not any(name.startswith("exchange.") for name in names):
        raise RuntimeError("Failed to identify complete adapter parameter state")
    return names


def configure_trainable_parameters(model, train_stage):
    """Apply and verify the exact trainable whitelist for a training stage."""
    if train_stage not in TRAIN_STAGES:
        raise ValueError(f"train_stage must be one of {TRAIN_STAGES}, got {train_stage!r}")
    model.requires_grad_(False)
    model.exchange.requires_grad_(True)
    if train_stage == "exchange_lora":
        for module in model.modules():
            if isinstance(module, LoRALinear):
                module.down.requires_grad_(True)
                module.up.requires_grad_(True)
    actual = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    exchange = {name for name, _ in model.named_parameters() if name.startswith("exchange.")}
    adapters = adapter_parameter_names(model)
    expected = exchange if train_stage == "exchange_only" else adapters
    if actual != expected:
        raise RuntimeError(
            f"Trainable whitelist mismatch: missing={sorted(expected-actual)[:8]}, "
            f"extra={sorted(actual-expected)[:8]}"
        )
    return {
        "stage": train_stage,
        "trainable_names": sorted(actual),
        "trainable_parameters": sum(p.numel() for n, p in model.named_parameters() if n in actual),
        "checkpoint_names": sorted(adapters),
        "checkpoint_parameters": sum(p.numel() for n, p in model.named_parameters() if n in adapters),
    }


def read_config(path):
    import yaml
    from panoexchange.utils.settings import model_config
    return model_config(yaml.safe_load(Path(path).read_text()))


def load_pipe(device="cpu", components="all"):
    from panoexchange.utils.model_paths import wan22_model_configs, WAN22_TOKENIZER
    from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
    configs = wan22_model_configs()
    if components == "dit":
        configs = [configs[1]]
    elif components == "text":
        configs = [configs[0]]
    elif components == "encoders":
        configs = [configs[0], configs[2]]
    # Explicit local tokenizer prevents automatic remote downloads.
    return WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
        model_configs=configs, tokenizer_config=ModelConfig(path=str(WAN22_TOKENIZER)))


def load_fun_camera_pov(base, checkpoint):
    """Turn a Wan2.2-TI2V-5B module into the official Fun Control-Camera POV tower."""
    from safetensors import safe_open

    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    base.patch_embedding = nn.Conv3d(
        100,
        base.dim,
        kernel_size=tuple(base.patch_size),
        stride=tuple(base.patch_size),
        device=base.patch_embedding.weight.device,
        dtype=base.patch_embedding.weight.dtype,
    )
    base.in_dim = 100
    base.control_adapter = FunCameraAdapter(24, base.dim, downscale_factor=16).to(
        device=base.patch_embedding.weight.device,
        dtype=base.patch_embedding.weight.dtype,
    )

    expected = base.state_dict()
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        found = set(handle.keys())
        if found != set(expected):
            missing = sorted(set(expected) - found)
            extra = sorted(found - set(expected))
            raise ValueError(f"Control-Camera checkpoint mismatch: missing={missing[:8]}, extra={extra[:8]}")
        for name, reference in expected.items():
            shape = tuple(handle.get_slice(name).get_shape())
            if shape != tuple(reference.shape):
                raise ValueError(f"Control-Camera shape mismatch for {name}: {shape} vs {tuple(reference.shape)}")
        # Load in bounded batches rather than materializing another 10.5 GB state dict.
        keys = sorted(found)
        for start in range(0, len(keys), 32):
            payload = {name: handle.get_tensor(name) for name in keys[start:start + 32]}
            base.load_state_dict(payload, strict=False, assign=True)
    base._control_camera_checkpoint = str(checkpoint)
    return base


def build_model(config, device):
    from diffsynth.action_control.control_model import ControlSelfAttention
    from safetensors import safe_open
    pipe = load_pipe("cpu", "dit")
    if pipe.dit is None:
        raise RuntimeError("Local Wan DiT weights were not loaded")
    pov = copy.deepcopy(pipe.dit)
    pov = load_fun_camera_pov(pov, config["pov_control_checkpoint"])
    for path in (config["pano_lora"], config["pano_action"]):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    pipe.load_lora(pipe.dit, config["pano_lora"], alpha=1)
    height, width = config["sizes"]["pano"]
    # Wan2.2 VAE spatial compression = 16, DiT patch = 2.
    for block in pipe.dit.blocks:
        block.cam_self_attn = ControlSelfAttention(pipe.dit.dim, pipe.dit.dim//4, block.num_heads//4,
            patches_x=width//32, patches_y=height//32, image_width=width, image_height=height, emb_dim=3)
    action = {}
    with safe_open(config["pano_action"], framework="pt", device="cpu") as f:
        for key in f.keys():
            if "cam_self_attn" not in key:
                continue
            start = key.find("blocks.")
            if start >= 0:
                action[key[start:]] = f.get_tensor(key)
    expected = {k for k in pipe.dit.state_dict() if "cam_self_attn" in k}
    if set(action) != expected:
        raise ValueError(f"Action checkpoint mismatch: missing={sorted(expected-set(action))[:8]}, extra={sorted(set(action)-expected)[:8]}")
    pipe.dit.load_state_dict(action, strict=False)
    model = JointWan(pov, pipe.dit, config).to(device)
    model._trainable_summary = configure_trainable_parameters(model, config.get("train_stage", "exchange_lora"))
    # Keep every checkpointable adapter in fp32, including LoRA while frozen in
    # exchange_only, so a later exchange_lora warm start loses no precision.
    adapters = adapter_parameter_names(model)
    for name, p in model.named_parameters():
        p.data = p.data.float() if name in adapters else p.data.bfloat16()
    return model


def save_adapter(model, path, config, step):
    from safetensors.torch import save_file
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    adapter_names = adapter_parameter_names(model)
    state = {n: p.detach().cpu().contiguous() for n,p in model.named_parameters() if n in adapter_names}
    save_file(state, str(path / "adapters.safetensors"))
    trainable = sorted(n for n,p in model.named_parameters() if p.requires_grad)
    (path / "metadata.json").write_text(json.dumps({"schema": 2, "step": step, "config": config,
        "trainable_parameters": trainable, "adapter_parameters": sorted(adapter_names)}, indent=2))


def load_adapter(model, path):
    from safetensors.torch import load_file
    state = load_file(str(Path(path)/"adapters.safetensors"))
    expected = adapter_parameter_names(model)
    if set(state) != expected:
        raise ValueError("Complete adapter architecture mismatch; use checkpoint metadata config")
    model.load_state_dict(state, strict=False)


def to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k,v in batch.items()}
    return batch
