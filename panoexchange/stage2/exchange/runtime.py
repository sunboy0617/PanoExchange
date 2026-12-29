import copy
import json
import warnings
from pathlib import Path
import torch
from torch import nn
from .model import PointCloudJointWan, LoRALinear
from .common import owned_path, VERSION
from panoexchange.stage2.wan.fun_camera import FunCameraAdapter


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


def load_perspective_base(model, path):
    """Load the tuned POV control adapter and self-attention LoRA.

    The Perspective Base checkpoint contains one ``dit`` tower.  PanoExchange
    shares one ``pov`` tower between A and B, so the mapping is one-to-one.
    Pano weights and cross-attention LoRA remain at their normal initialization.
    """
    from safetensors import safe_open

    path = Path(path).resolve()
    if not (path / "COMPLETE").is_file():
        raise ValueError("Perspective Base initialization requires a complete checkpoint")
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata.get("architecture") != "wan22_fun_5b_perspective_camera_adapter_lora":
        raise ValueError(
            "--perspective-base-checkpoint requires a Perspective Base checkpoint, "
            f"got {metadata.get('architecture')!r}"
        )
    source_config = metadata.get("config", {})
    if (int(source_config.get("lora_rank", -1)) != int(model.config["lora_rank"])
            or float(source_config.get("lora_alpha", -1)) != float(model.config["lora_alpha"])):
        raise ValueError("Perspective Base and PanoExchange LoRA rank/alpha must match")
    expected_control = Path(model.config["pov_control_checkpoint"]).resolve()
    if Path(source_config.get("checkpoint", "")).resolve() != expected_control:
        raise ValueError("Perspective Base was trained from a different POV control checkpoint")

    target_parameters = dict(model.named_parameters())
    source_to_target = {}
    for target_name in target_parameters:
        if target_name.startswith("pov.control_adapter."):
            source_name = "dit." + target_name[len("pov."):]
        elif (target_name.startswith("pov.blocks.")
              and ".self_attn." in target_name
              and target_name.endswith((".down.weight", ".up.weight"))):
            source_name = "dit." + target_name[len("pov."):]
        else:
            continue
        source_to_target[source_name] = target_name
    adapter_path = path / "perspective_adapter.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(adapter_path)
    with safe_open(str(adapter_path), framework="pt", device="cpu") as handle:
        found = set(handle.keys())
        if found != set(source_to_target):
            raise ValueError(
                "Perspective Base parameter mismatch: "
                f"missing={sorted(set(source_to_target)-found)[:8]}, "
                f"extra={sorted(found-set(source_to_target))[:8]}"
            )
        with torch.no_grad():
            for source_name, target_name in source_to_target.items():
                value = handle.get_tensor(source_name)
                target = target_parameters[target_name]
                if value.shape != target.shape:
                    raise ValueError(
                        f"Perspective Base shape mismatch: {source_name} "
                        f"{tuple(value.shape)} vs {tuple(target.shape)}"
                    )
                target.copy_(value.to(dtype=target.dtype, device=target.device))
    return {
        "source": str(path),
        "source_step": metadata.get("step"),
        "loaded_control_adapter": sorted(
            target for target in source_to_target.values() if ".control_adapter." in target
        ),
        "loaded_pov_self_lora": sorted(
            target for target in source_to_target.values() if ".self_attn." in target
        ),
    }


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
    model = PointCloudJointWan(pov, pipe.dit, config)
    perspective_checkpoint = config.get("perspective_base_checkpoint")
    model._perspective_base_report = (
        load_perspective_base(model, perspective_checkpoint)
        if perspective_checkpoint else None
    )
    model = model.to(device)
    model._trainable_summary = configure_trainable_parameters(model, config.get("train_stage", "exchange_lora"))
    # Keep every checkpointable adapter in fp32, including LoRA while frozen in
    # exchange_only, so a later exchange_lora warm start loses no precision.
    adapters = adapter_parameter_names(model)
    for name, p in model.named_parameters():
        p.data = p.data.float() if name in adapters else p.data.bfloat16()
    return model


def save_adapter(model, path, config, step):
    from safetensors.torch import save_file
    path = owned_path(path)
    path.mkdir(parents=True, exist_ok=True)
    adapter_names = adapter_parameter_names(model)
    state = {n: p.detach().cpu().contiguous() for n,p in model.named_parameters() if n in adapter_names}
    save_file(state, str(path / "adapters.safetensors"))
    trainable = sorted(n for n,p in model.named_parameters() if p.requires_grad)
    # Newly saved adapters contain only generation parameters. Preserve original
    # checkpoint metadata on disk; omit obsolete objective settings in new saves.
    config = {k: v for k, v in config.items() if not k.startswith("corr_")}
    (path / "metadata.json").write_text(json.dumps({"schema": 2, "step": step, "config": config,
        "trainable_parameters": trainable, "adapter_parameters": sorted(adapter_names)}, indent=2))


def _drop_legacy_auxiliary_heads(state, source, feature_dim):
    """Validate and omit the four training-only heads in historical adapters.

    Those heads were never used by inference. This does not remove their past
    training influence from the backbone/LoRA weights or alter the source files.
    Every generation parameter remains subject to the strict loader below.
    """
    found = {name for name in state if name.startswith("correspondence.")}
    declared = float(source.get("corr_loss_weight", 0.0)) > 0
    expected = {
        f"correspondence.{site}.{view}_projection.weight"
        for site in ("exchange", "final") for view in ("pers", "pano")
    } if declared else set()
    if found != expected:
        raise ValueError("Historical auxiliary-head checkpoint mismatch")
    shape = (int(source.get("corr_proj_dim", 128)), int(feature_dim))
    for name in found:
        if tuple(state[name].shape) != shape:
            raise ValueError(f"Historical auxiliary-head shape mismatch: {name}")
    if found:
        warnings.warn(
            "Ignoring four validated training-only correspondence projection heads "
            "from a historical checkpoint; generation weights are loaded unchanged.",
            UserWarning,
            stacklevel=2,
        )
    return {name: value for name, value in state.items() if name not in found}, sorted(found)


def load_adapter(model, path, *, allow_new_pov_ffn=False, allow_new_pano_ffn=False):
    """Strict restore, or explicit warm start adding only enabled fresh FFN LoRA."""
    from safetensors.torch import load_file
    path = Path(path)
    metadata = json.loads((path/"metadata.json").read_text())
    source = metadata["config"]
    if source.get("exchange_type") != VERSION:
        raise ValueError("Legacy exchange weights cannot be resumed as point-cloud exchange")
    for key in ("lora_rank", "lora_alpha"):
        if key in source and key in model.config and source[key] != model.config[key]:
            raise ValueError(f"Adapter {key} mismatch")
    expanding = set()
    for prefix, allowed in (("pov", allow_new_pov_ffn), ("pano", allow_new_pano_ffn)):
        source_rank = int(source.get(f"{prefix}_ffn_lora_rank", 0))
        target_rank = int(model.config.get(f"{prefix}_ffn_lora_rank", 0))
        source_alpha = float(source.get(f"{prefix}_ffn_lora_alpha", source_rank))
        target_alpha = float(model.config.get(f"{prefix}_ffn_lora_alpha", target_rank))
        if allowed and source_rank == 0 and target_rank > 0:
            expanding.add(prefix)
        elif source_rank != target_rank or (source_rank and source_alpha != target_alpha):
            raise ValueError(f"{prefix} FFN LoRA configuration mismatch")
    state = load_file(str(path/"adapters.safetensors"))
    expected = adapter_parameter_names(model)
    fresh = {n for n in expected if any(n.startswith(f"{prefix}.blocks.") for prefix in expanding) and ".ffn." in n}
    state, ignored_auxiliary = _drop_legacy_auxiliary_heads(state, source, model.pov.dim)
    if set(state) != expected - fresh or any(not any(n.startswith(prefix + ".") for n in fresh) for prefix in expanding):
        raise ValueError("Complete adapter architecture mismatch; only new FFN LoRA may be absent in an explicit warm start")
    parameters = dict(model.named_parameters())
    for name, value in state.items():
        if value.shape != parameters[name].shape:
            raise ValueError(f"Adapter shape mismatch: {name}")
    # Preserve exact old behavior at the warm-start boundary; never silently reuse
    # previously trained FFN outputs while claiming they are fresh.
    for name in fresh:
        if name.endswith(".up.weight") and torch.count_nonzero(parameters[name]).item():
            raise ValueError(f"New FFN output is not zero initialized: {name}")
    model.load_state_dict(state, strict=False)
    return {"source": str(path.resolve()), "source_step": metadata.get("step"),
            "loaded_tensors": len(state),
            "fresh_pov_ffn_parameters": sorted(n for n in fresh if n.startswith("pov.")),
            "fresh_pano_ffn_parameters": sorted(n for n in fresh if n.startswith("pano.")),
            "ignored_legacy_auxiliary_tensors": ignored_auxiliary}


def to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k,v in batch.items()}
    return batch

def load_lora_only(model, path):
    """Explicit weights-only import; does not load the old exchange or optimizer."""
    from safetensors.torch import load_file
    state = load_file(str(Path(path)/"adapters.safetensors"))
    expected = adapter_parameter_names(model)
    names = {n for n in expected
             if not n.startswith(("exchange.", "correspondence."))}
    if not names.issubset(state):
        raise ValueError("Missing LoRA keys in source checkpoint")
    for n in names:
        if state[n].shape != model.state_dict()[n].shape:
            raise ValueError(f"LoRA shape mismatch: {n}")
    model.load_state_dict({n:state[n] for n in names}, strict=False)
    return {"loaded":sorted(names), "skipped":sorted(set(state)-names)}


def load_self_v3_only(model, path):
    """Import the independent V3 self-attention LoRA into a fresh exchange model."""
    from safetensors.torch import load_file

    path = Path(path).resolve()
    if not (path / "COMPLETE").is_file():
        raise ValueError("Self-attention V3 initialization requires a complete checkpoint")
    metadata = json.loads((path / "metadata.json").read_text())
    if (metadata.get("architecture") != "independent_self_attention_wan_v3"
            or metadata.get("interaction") != "none"):
        raise ValueError("--self-v3-init requires an independent self-attention V3 checkpoint")

    source_config = metadata.get("config", {})
    if (int(source_config.get("self_lora_rank", -1)) != int(model.config["lora_rank"])
            or float(source_config.get("self_lora_alpha", -1)) != float(model.config["lora_alpha"])):
        raise ValueError("V3 and point-cloud LoRA rank/alpha must match")

    state = load_file(str(path / "adapters.safetensors"))
    adapter_names = adapter_parameter_names(model)
    self_names = {name for name in adapter_names if ".self_attn." in name}
    other_lora_names = {
        name for name in adapter_names
        if not name.startswith(("exchange.", "correspondence.")) and name not in self_names
    }
    if set(state) != self_names:
        raise ValueError(
            "V3 self-attention adapter mismatch: "
            f"missing={sorted(self_names-set(state))[:8]}, "
            f"extra={sorted(set(state)-self_names)[:8]}"
        )
    current_state = model.state_dict()
    for name, value in state.items():
        if value.shape != current_state[name].shape:
            raise ValueError(f"V3 LoRA shape mismatch: {name}")
    model.load_state_dict(state, strict=False)
    return {
        "source": str(path),
        "source_step": metadata.get("step"),
        "loaded_self_lora": sorted(self_names),
        "fresh_frozen_other_lora": sorted(other_lora_names),
    }
