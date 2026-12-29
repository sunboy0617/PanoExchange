"""No-depth objective: native denoising supervision, never invented match labels."""
import math
import torch
from .geometry import STREAMS


def joint_flow_loss(prediction, targets, timestep_weight, pano_weight=1.0):
    """Normalize each stream separately; do not compare independent noise targets.

    Candidate attention/gates receive gradients through prediction. We do NOT
    impose ray intersections as surface labels, minimize candidate entropy,
    force non-null reads, or equate raw POV/ERP pixels/features.
    """
    if not math.isfinite(pano_weight) or pano_weight <= 0:
        raise ValueError("pano_weight must be finite and positive")
    losses, per_sample = {}, {}
    for key in STREAMS:
        p,y = prediction[key],targets[key]
        if p.shape != y.shape or p.ndim != 5 or p.shape[2] < 2:
            raise ValueError(f"{key}: incompatible flow tensors or no future frame")
        per_sample[key] = (p[:,:,1:].float()-y[:,:,1:].float()).square().flatten(1).mean(1)
        losses[key] = per_sample[key].mean()
    unweighted = (per_sample["a"]+per_sample["b"])*.5 + pano_weight*per_sample["pano"]
    weight = torch.as_tensor(timestep_weight,device=unweighted.device,dtype=torch.float32).reshape(-1)
    if weight.numel() == 1:
        weight = weight.expand_as(unweighted)
    if weight.shape != unweighted.shape or not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("timestep_weight must be one finite nonnegative value per sample")
    total = (unweighted*weight).mean()
    return total,{**losses,"generation_unweighted":unweighted.mean().detach(),
                  "timestep_weight":weight.mean().detach()}
