from pathlib import Path

import torch
from panoexchange.stage2.wan.geometry import STREAMS
from panoexchange.stage2.wan.losses import joint_flow_loss


class StatelessFlowMatchInferenceScheduler:
    """Official Wan FlowMatchEuler grid with stateless multi-stream updates.

    Diffusers' scheduler advances an internal step index on every ``step``
    call. Joint generation updates A, B and Pano separately at one common
    timestep, so using that stateful method directly would advance the three
    streams through different sigmas. Keep its official timestep/sigma grid,
    but select the interval from the explicit timestep for every stream.
    """

    def __init__(self, steps, shift, device=None):
        from diffusers import FlowMatchEulerDiscreteScheduler

        reference = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=float(shift),
            use_dynamic_shifting=False,
        )
        reference.set_timesteps(int(steps), device=device)
        self.timesteps = reference.timesteps
        self.sigmas = reference.sigmas
        self.training = False

    def step(self, model_output, timestep, sample):
        query = timestep.detach().reshape(-1)[0].to(
            device=self.timesteps.device, dtype=self.timesteps.dtype
        )
        index = int(torch.argmin((self.timesteps - query).abs()).item())
        sigma = self.sigmas[index].to(device=sample.device, dtype=torch.float32)
        sigma_next = self.sigmas[index + 1].to(device=sample.device, dtype=torch.float32)
        # Match FlowMatchEulerDiscreteScheduler's default fp32 Euler update,
        # then restore the latent dtype used by the Wan backbone.
        updated = sample.float() + model_output.float() * (sigma_next - sigma)
        return updated.to(dtype=sample.dtype)


def context_reference(context):
    if isinstance(context, dict):
        if set(context) != set(STREAMS):
            raise ValueError(f"Stream contexts must have keys {STREAMS}, got {tuple(context)}")
        return context[STREAMS[0]]
    return context


def apply_text_dropout(context, negative_context, drop):
    if isinstance(context, dict):
        if not isinstance(negative_context, dict) or set(negative_context) != set(STREAMS):
            raise ValueError("Positive and negative stream contexts must use the same keys")
        return {key: torch.where(drop, negative_context[key], context[key]) for key in STREAMS}
    return torch.where(drop, negative_context, context)


def guidance_by_stream(guidance):
    if isinstance(guidance, dict):
        if set(guidance) != set(STREAMS):
            raise ValueError(f"Stream guidance must have keys {STREAMS}, got {tuple(guidance)}")
        result = {key: float(guidance[key]) for key in STREAMS}
    else:
        result = {key: float(guidance) for key in STREAMS}
    if any(not torch.isfinite(torch.tensor(value)) or value < 0 for value in result.values()):
        raise ValueError(f"CFG scales must be finite and non-negative, got {result}")
    return result


def scheduler(steps, shift, training=False, device=None):
    if not training:
        return StatelessFlowMatchInferenceScheduler(steps, shift, device=device)
    from diffsynth.schedulers.flow_match import FlowMatchScheduler
    s = FlowMatchScheduler(shift=shift, sigma_min=0.0, extra_one_step=True)
    s.set_timesteps(steps, training=training)
    return s


def training_loss(model, batch, schedule, pano_weight=1.0, text_dropout=0.1):
    """Weighted diffusion/flow-matching objective; no auxiliary feature loss."""
    reference = context_reference(batch["context"])
    device = reference.device
    batch_size = reference.shape[0]
    if not getattr(schedule, "training", False):
        raise ValueError("training_loss requires a scheduler initialized with training=True")
    # Estimate the same expected diffusion objective with one independent
    # timestep per sample. A single timestep for the whole distributed batch
    # made one scheduler weight dominate each optimizer step.
    idx = torch.randint(len(schedule.timesteps), (batch_size,), device=device)
    timesteps = schedule.timesteps.to(device=device, dtype=torch.float32)
    sigmas = schedule.sigmas.to(device=device, dtype=torch.float32)
    timestep_weights = schedule.linear_timesteps_weights.to(device=device, dtype=torch.float32)
    t = timesteps.index_select(0, idx)
    sigma = sigmas.index_select(0, idx).reshape(batch_size, 1, 1, 1, 1)
    weight = timestep_weights.index_select(0, idx)
    noise, noisy = {}, {}
    for k in STREAMS:
        target = batch["target"][k]
        noise[k] = torch.randn_like(target)  # independent stream noise
        latent_sigma = sigma.to(dtype=target.dtype)
        noisy[k] = (1.0 - latent_sigma) * target + latent_sigma * noise[k]
        noisy[k][:, :, :1] = batch["initial"][k]
    drop = torch.rand(batch_size, 1, 1, device=device) < text_dropout
    context = apply_text_dropout(batch["context"], batch["negative_context"], drop)
    pred, diagnostics = model(
        noisy, t, context, batch["cameras"], batch["pointcloud_geometry"],
        return_diagnostics=True)
    targets = {k: noise[k] - batch["target"][k] for k in STREAMS}
    total, losses = joint_flow_loss(pred, targets, weight, pano_weight)
    return total, {**losses, **diagnostics}


@torch.no_grad()
def generate(model, batch, shapes, steps=30, shift=5.0, guidance=5.0, seed=42,
             diagnostics_path=None, diagnostic_indices=None):
    model.eval()
    if diagnostics_path is not None and model.exchange_type != "pointcloud_local_v2":
        raise ValueError("Point-cloud diagnostics require pointcloud_local_v2")
    device = context_reference(batch["context"]).device
    stream_guidance = guidance_by_stream(guidance)
    rng = torch.Generator(device=device).manual_seed(seed)
    s = scheduler(steps, shift, device=device)
    x = {k: torch.randn((1,*shapes[k]), generator=rng, device=device, dtype=torch.bfloat16) for k in STREAMS}
    for k in STREAMS:
        x[k][:,:,:1] = batch["initial"][k]
    if diagnostics_path is None:
        capture_indices=set()
    elif diagnostic_indices is None:
        capture_indices={len(s.timesteps)-1}
    else:
        capture_indices={int(value) for value in diagnostic_indices}
        if not capture_indices or min(capture_indices)<0 or max(capture_indices)>=len(s.timesteps):
            raise ValueError(f"diagnostic indices must be in 0..{len(s.timesteps)-1}")
        Path(diagnostics_path).mkdir(parents=True,exist_ok=False)
    for i,t in enumerate(s.timesteps):
        capture = i in capture_indices
        for module in model.exchange.values():
            if hasattr(module,"capture_diagnostics"):
                module.capture_diagnostics = capture
        pos = model(x, t.reshape(1).to(device), batch["context"], batch["cameras"], batch["pointcloud_geometry"])
        if capture:
            payload={"schema":"pointcloud_attention_v1","pass":"conditional","timestep":float(t),
                "denoise_index":i,"denoise_steps":len(s.timesteps),
                "coordinate_system":"source_normalized_image_grid",
                "grids":{k:[v[-2]//2,v[-1]//2] for k,v in shapes.items()},
                "layers":{key:module.last_matches for key,module in model.exchange.items()}}
            destination=(Path(diagnostics_path)/f"attention_step_{i:03d}.pt"
                         if diagnostic_indices is not None else diagnostics_path)
            torch.save(payload,destination)
            for module in model.exchange.values():
                module.capture_diagnostics = False
        if any(value != 1.0 for value in stream_guidance.values()):
            # Text-only CFG: retain identical camera conditions on both passes.
            neg = model(x, t.reshape(1).to(device), batch["negative_context"], batch["cameras"], batch["pointcloud_geometry"])
            pos = {
                key: neg[key] + stream_guidance[key] * (pos[key] - neg[key])
                for key in STREAMS
            }
        for k in STREAMS:
            x[k] = s.step(pos[k], t, x[k])
            x[k][:,:,:1] = batch["initial"][k]
        print(f"Denoise {i+1}/{steps}", flush=True)
    return x
