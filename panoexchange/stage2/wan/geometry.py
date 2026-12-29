import torch
import torch.nn.functional as F

STREAMS = ("a", "b", "pano")


def validate_poses(poses):
    if poses.ndim != 4 or poses.shape[-2:] != (4, 4):
        raise ValueError("c2w must be [B,T,4,4]")
    if not torch.isfinite(poses).all():
        raise ValueError("Non-finite camera poses")
    r = poses[..., :3, :3].float()
    eye = torch.eye(3, device=r.device)
    if not torch.allclose(r.transpose(-1, -2) @ r, eye.expand_as(r), atol=2e-3):
        raise ValueError("Camera rotation is not orthonormal")
    if not torch.allclose(torch.linalg.det(r), torch.ones_like(r[..., 0, 0]), atol=2e-3):
        raise ValueError("Expected right-handed camera rotations")
    expected = poses.new_tensor([0, 0, 0, 1]).expand_as(poses[..., 3, :])
    if not torch.allclose(poses[..., 3, :], expected, atol=1e-5):
        raise ValueError("Invalid homogeneous camera transform")


def rays(poses, grid, kind, K=None, image_hw=None):
    """[B,F,H*W,6], common-frame origin + unit direction, pixel-centred.

    POV poses: optical RDF axes. ERP poses: PanoWorld native axes
    (-X forward, -Y right, +Z down). All translations share one scale.
    """
    h, w = grid
    device = poses.device
    if kind == "pano":
        lon = (torch.arange(w, device=device) + .5) / w * (2 * torch.pi) - torch.pi
        lat = torch.pi / 2 - (torch.arange(h, device=device) + .5) / h * torch.pi
        lat, lon = torch.meshgrid(lat, lon, indexing="ij")
        d = torch.stack((-lat.cos()*lon.cos(), -lat.cos()*lon.sin(), -lat.sin()), -1)
        d = d.expand(*poses.shape[:2], h, w, 3)
    else:
        if K is None or image_hw is None:
            raise ValueError("POV requires intrinsics and image dimensions")
        ih, iw = image_hw
        yy, xx = torch.meshgrid((torch.arange(h, device=device)+.5)*ih/h,
                               (torch.arange(w, device=device)+.5)*iw/w, indexing="ij")
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
        if K.ndim == 3:
            K = K[:, None].expand(-1, poses.shape[1], -1, -1)
        d = torch.einsum("btij,hwj->bthwi", torch.linalg.inv(K.float()), pixels)
    d = F.normalize(torch.einsum("btij,bthwj->bthwi", poses[..., :3, :3].float(), d.float()), dim=-1)
    o = poses[..., :3, 3][:, :, None, None].expand_as(d)
    return torch.cat((o, d), -1).flatten(2, 3)


def erp_control(poses, grid):
    from diffsynth.action_control.control_model import viewmats_panorama
    # Same convention as Action-Model/build_pose_from_traj: viewmats only.
    return {"viewmats": viewmats_panorama(poses, *grid, poses.device, torch.float32)}
