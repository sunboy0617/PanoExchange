# Isolated routing derived from the existing JointWan. Legacy source is untouched.
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from panoexchange.stage2.wan.geometry import STREAMS, rays, erp_control
from .exchange import PointCloudPanoExchange
from panoexchange.stage2.wan.fun_camera import build_ti2v_input, camera_tokens


def restore_backbone_dtypes(values, references):
    """Keep fp32 adapter math from promoting frozen Wan activations."""
    restored = tuple(value.to(dtype=reference.dtype)
                     for value, reference in zip(values, references))
    if len(restored) != len(references) or any(
            value.dtype != reference.dtype
            for value, reference in zip(restored, references)):
        raise RuntimeError("PanoExchange failed to restore backbone activation dtype")
    return restored


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        # LayerNorm/modulation may legally produce fp32 activations inside a
        # bf16 autocast region.  The frozen base projection still returns bf16,
        # so key the residual dtype to that learned projection output rather
        # than to x; otherwise a frozen, zero LoRA branch promotes q/k/v to
        # fp32 and makes FlashAttention fail.
        base = self.base(x)
        update = self.up(self.down(x.to(self.down.weight.dtype)))
        return base + update.to(dtype=base.dtype) * self.scale


def add_lora(dit, rank, alpha):
    names = []
    for name, layer in list(dit.named_modules()):
        if isinstance(layer, nn.Linear) and name.startswith("blocks.") and (
            ".self_attn." in name or ".cross_attn." in name
        ) and name.rsplit(".", 1)[-1] in ("q", "k", "v", "o"):
            parent_name, key = name.rsplit(".", 1)
            setattr(dit.get_submodule(parent_name), key, LoRALinear(layer, rank, alpha))
            names.append(name)
    if not names:
        raise ValueError("No Wan attention LoRA targets found")
    return names


def add_ffn_lora(dit, rank, alpha):
    """Adapt both FFN projections in every block of an explicitly enabled tower."""
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("FFN LoRA requires positive rank and finite positive alpha")
    names = []
    for index, block in enumerate(dit.blocks):
        for key in (0, 2):
            layer = block.ffn[key]
            if not isinstance(layer, nn.Linear):
                raise ValueError(f"Expected an unwrapped FFN linear at blocks.{index}.ffn.{key}")
            block.ffn[key] = LoRALinear(layer, rank, alpha)
            names.append(f"blocks.{index}.ffn.{key}")
    if not names:
        raise ValueError("No POV FFN LoRA targets found")
    return names


class PointCloudJointWan(nn.Module):
    """Two parameter-shared POVs and a distinct pretrained ERP tower.

    Explicit towers avoid mutable active-adapter state during checkpoint replay.
    This version retains TWO backbone copies; it is not a one-backbone-memory implementation.
    """
    def __init__(self, pov, pano, config):
        super().__init__()
        self.pov, self.pano, self.config = pov, pano, config
        if pov.dim != pano.dim or len(pov.blocks) != len(pano.blocks):
            raise ValueError("POV/ERP must use compatible Wan backbones")
        for dit in (pov, pano):
            if not dit.seperated_timestep or tuple(dit.patch_size) != (1, 2, 2):
                raise ValueError("This implementation targets Wan2.2-TI2V-5B (separated timestep, 1x2x2 patches)")
            dit.requires_grad_(False)
            add_lora(dit, config["lora_rank"], config["lora_alpha"])
        for prefix, dit in (("pov", pov), ("pano", pano)):
            ffn_rank = int(config.get(f"{prefix}_ffn_lora_rank", 0))
            if ffn_rank < 0:
                raise ValueError(f"{prefix}_ffn_lora_rank must be nonnegative")
            if ffn_rank:
                add_ffn_lora(dit, ffn_rank, float(config.get(f"{prefix}_ffn_lora_alpha", ffn_rank)))
        if pov.in_dim != 100 or pov.control_adapter is None:
            raise ValueError("POV tower must be Wan2.2-Fun-5B-Control-Camera with 100-channel TI2V input")
        if pano.in_dim != 48:
            raise ValueError("PanoWorld ERP tower must retain the 48-channel Wan2.2-TI2V input")
        self.exchange_layers = tuple(config["exchange_layers"])
        if (not self.exchange_layers or len(set(self.exchange_layers)) != len(self.exchange_layers)
                or min(self.exchange_layers) < 0 or max(self.exchange_layers) >= len(pov.blocks)):
            raise ValueError("Invalid exchange block indices")
        self.exchange_type = config.get("exchange_type")
        if self.exchange_type != "pointcloud_local_v2":
            raise ValueError("This entry point requires pointcloud_local_v2")
        self.exchange = nn.ModuleDict({str(i): PointCloudPanoExchange(pov.dim, config) for i in self.exchange_layers})
        self.exchange_enabled = config.get("exchange_enabled", True)

    def prepare(self, dit, x, timestep, context, camera, is_pov):
        from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d
        b, _, f, lh, lw = x.shape
        n = lh*lw//4
        ts = timestep.reshape(-1)
        if ts.numel() == 1:
            ts = ts.expand(b)
        ts = ts[:, None, None].expand(b, f, n).clone()
        ts[:, 0] = 0  # first frame is always the encoded conditioning image
        emb = sinusoidal_embedding_1d(dit.freq_dim, ts.reshape(-1)).reshape(b, f*n, -1).to(x.dtype)
        t = dit.time_embedding(emb)
        mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
        context = dit.text_embedding(context)
        model_input = build_ti2v_input(x) if is_pov else x
        x, grid = dit.patchify(model_input)
        f, h, w = grid
        if is_pov:
            control = camera_tokens(dit.control_adapter, camera, f, (h, w), x.dtype)
            x = x + control.flatten(2).transpose(1, 2)
        freqs = torch.cat([dit.freqs[0][:f].view(f,1,1,-1).expand(f,h,w,-1),
                           dit.freqs[1][:h].view(1,h,1,-1).expand(f,h,w,-1),
                           dit.freqs[2][:w].view(1,1,w,-1).expand(f,h,w,-1)], -1).reshape(f*h*w,1,-1).to(x.device)
        return x, t, mod, context, freqs, grid

    def forward(self, latents, timestep, context, cameras, pointcloud_geometry,
                return_diagnostics=False):
        if isinstance(context, dict):
            if set(context) != set(STREAMS):
                raise ValueError(f"Stream contexts must have keys {STREAMS}, got {tuple(context)}")
            contexts = context
        else:
            # Backwards compatibility for all existing shared-prompt caches.
            contexts = {key: context for key in STREAMS}
        states, geometry, grids = {}, {}, {}
        for key in STREAMS:
            dit = self.pano if key == "pano" else self.pov
            states[key] = self.prepare(
                dit, latents[key], timestep, contexts[key], cameras[key], key != "pano"
            )
            f, h, w = states[key][-1]
            cam = cameras[key]
            if cam["c2w"].shape[1] != f:
                raise ValueError("Camera poses must be explicitly sampled to latent timestamps [0,4,8,...]")
            if "frame_indices" in cam:
                expected = torch.arange(f,device=cam["c2w"].device)*4
                if not torch.equal(cam["frame_indices"].long(),expected.expand_as(cam["frame_indices"])):
                    raise ValueError("Expected synchronized Wan latent frame indices [0,4,8,...]")
            with torch.autocast(device_type=cam["c2w"].device.type,enabled=False):
                geometry[key] = rays(cam["c2w"], (h,w), key, cam.get("K"), cam.get("image_hw"))
            grids[key] = (h,w)
        if len({v[0].shape[1] // (grids[k][0]*grids[k][1]) for k,v in states.items()}) != 1:
            raise ValueError("Three streams must have equal latent time length")
        ctrl = erp_control(cameras["pano"]["c2w"], grids["pano"])
        xs = {k: states[k][0] for k in STREAMS}
        diagnostics = []
        # Separate switches let large-memory GPUs spend recomputation only where
        # it pays off. Legacy configs retain their previous all-on/all-off behavior.
        legacy_ckpt = self.config.get("gradient_checkpointing", True)
        wan_use_ckpt = self.training and self.config.get(
            "wan_gradient_checkpointing", legacy_ckpt)
        exchange_use_ckpt = self.training and self.config.get(
            "exchange_gradient_checkpointing", legacy_ckpt)
        for i in range(len(self.pov.blocks)):
            for key in STREAMS:
                dit = self.pano if key == "pano" else self.pov
                _, t, mod, ctx, freqs, grid = states[key]
                control = ctrl if key == "pano" else None
                # Bind each block/condition now: checkpoint replays after the loop.
                def run(x, block=dit.blocks[i], c=control, ctx=ctx, m=mod, fr=freqs):
                    return block(x, cam_emb=c, context=ctx, t_mod=m, freqs=fr)
                value = checkpoint(run, xs[key], use_reentrant=False) if wan_use_ckpt else run(xs[key])
                # Frozen Wan blocks are bf16, while norms, camera geometry and
                # adapter math may use fp32 internally.  Re-establish the
                # backbone activation contract after every residual block.
                xs[key] = restore_backbone_dtypes((value,), (states[key][0],))[0]
            if i in self.exchange_layers:
                if self.exchange_enabled:
                    def exchange(*values_in, module=self.exchange[str(i)]):
                        shaped = {k: x.reshape(x.shape[0], geometry[k].shape[1], -1, x.shape[-1])
                                  for k, x in zip(STREAMS, values_in)}
                        result, stats = module(shaped, pointcloud_geometry, grids, timestep)
                        return tuple(result[k].flatten(1,2) for k in STREAMS) + (stats,)
                    inputs = tuple(xs[k] for k in STREAMS)
                    values = checkpoint(exchange, *inputs, use_reentrant=False) if exchange_use_ckpt else exchange(*inputs)
                    # Exchange adapters are intentionally kept in fp32 for stable
                    # optimization/checkpointing.  Never let that precision leak
                    # into the frozen Wan backbone: its FlashAttention kernels
                    # accept only fp16/bf16 activations.
                    restored = restore_backbone_dtypes(values[:len(STREAMS)], inputs)
                    xs = dict(zip(STREAMS, restored))
                    diagnostics.append(values[len(STREAMS)])
        result = {k: (self.pano if k == "pano" else self.pov).unpatchify(
            (self.pano if k == "pano" else self.pov).head(xs[k], states[k][1]), states[k][-1]) for k in STREAMS}
        if return_diagnostics:
            metrics = {}
            if diagnostics:
                mean = torch.stack(diagnostics).mean(0).detach()
                names = ("write_null", "write_gate", "write_valid", "read_null", "read_gate", "read_valid")
                if self.config.get("read_mode", "legacy_null") != "legacy_null":
                    names = ("write_no_candidate", "write_alpha", "write_valid",
                             "read_no_candidate", "read_alpha", "read_valid")
                if self.config.get("read_mode") == "candidate_only":
                    names = ("write_no_candidate", "write_covered", "write_valid",
                             "read_no_candidate", "read_covered", "read_valid")
                metrics = {f"exchange/{n}":v for n,v in zip(names,mean)}
            return result, metrics
        return result
