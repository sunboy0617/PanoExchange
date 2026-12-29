import torch, warnings, glob, os, types
import numpy as np
from PIL import Image
from einops import repeat, reduce
from typing import Optional, Union, Tuple, List
from dataclasses import dataclass
from modelscope import snapshot_download
from einops import rearrange
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Optional
from typing_extensions import Literal

from ..utils import BasePipeline, ModelConfig, PipelineUnit, PipelineUnitRunner
from ..models import ModelManager, load_state_dict
from ..models.wan_video_dit import WanModel, RMSNorm, sinusoidal_embedding_1d
from ..models.wan_video_dit_s2v import rope_precompute
from ..models.wan_video_text_encoder import WanTextEncoder, T5RelativeEmbedding, T5LayerNorm
from ..models.wan_video_vae import WanVideoVAE, RMS_norm, CausalConv3d, Upsample
from ..models.wan_video_image_encoder import WanImageEncoder
from ..models.wan_video_vace import VaceWanModel
from ..models.wan_video_motion_controller import WanMotionControllerModel
from ..models.wan_video_animate_adapter import WanAnimateAdapter
from ..models.wan_video_mot import MotWanModel
from ..models.longcat_video_dit import LongCatVideoTransformer3DModel
from ..schedulers.flow_match import FlowMatchScheduler
from ..prompters import WanPrompter
from ..vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear, WanAutoCastLayerNorm
from ..lora import GeneralLoRALoader
import math
import cv2
import random
from ..action_control.utils import process_traj_file
from ..action_control import control_model as ucpe

import torch.nn as nn
import torch.nn.functional as F
from ..models.wan_video_dit import MLP, RMSNorm
import warnings

def get_phi_range(orig_H, crop_H, start_row):
    """
    Compute the latitude (phi) range corresponding to a cropped equirectangular region.

    Args:
        orig_H (int): Original equirectangular image height.
        crop_H (int): Cropped image height.
        start_row (int): Starting row index of the cropped region.

    Returns:
        tuple: (phi_min, phi_max) in radians.
    """
    phi_min = np.pi / 2 - np.pi * (start_row + crop_H) / orig_H
    phi_max = np.pi / 2 - np.pi * start_row / orig_H
    return phi_min, phi_max


def equirectangular_rotate_yaw(tensor, yaw_deg):
    """
    Rotate a cropped equirectangular image along the yaw (horizontal) axis.

    Args:
        tensor (torch.Tensor): Cropped equirectangular image of shape (B, C, H, W).
        yaw_deg (float): Rotation angle in degrees.

    Returns:
        torch.Tensor: Rotated equirectangular image of shape (B, C, H, W).
    """
    B, C, H, W = tensor.shape
    device = tensor.device
    dtype = tensor.dtype

    # Infer original equirectangular height and crop starting row
    orig_H = W // 2
    crop_H = H
    start_row = (orig_H - crop_H) // 2

    # Compute phi (latitude) range for the cropped region
    phi_min, phi_max = get_phi_range(orig_H, crop_H, start_row)

    # Build spherical sampling grid
    v = torch.linspace(0, H - 1, H, device=device)
    u = torch.linspace(0, W - 1, W, device=device)
    grid_v, grid_u = torch.meshgrid(v, u, indexing='ij')  # (H, W)

    # Convert pixel indices to spherical coordinates
    phi = phi_min + (phi_max - phi_min) * (grid_v / (H - 1))  # (H, W)
    theta = -np.pi + 2 * np.pi * (grid_u / (W - 1))           # (H, W)

    # Convert spherical coordinates to 3D Cartesian coordinates
    x = torch.cos(phi) * torch.sin(theta)
    y = torch.sin(phi)
    z = torch.cos(phi) * torch.cos(theta)
    xyz = torch.stack([x, y, z], dim=-1).to(device=device, dtype=dtype)  # (H, W, 3)

    # Construct rotation matrix (yaw rotation around the Y-axis)
    yaw = np.deg2rad(yaw_deg)
    rot = torch.tensor([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ]).to(device=device, dtype=dtype)  # (3, 3)

    # Apply rotation
    xyz_rot = torch.matmul(xyz, rot.T)  # (H, W, 3)

    # Convert rotated Cartesian coordinates back to spherical coordinates
    x_r, y_r, z_r = xyz_rot[..., 0], xyz_rot[..., 1], xyz_rot[..., 2]
    phi_r = torch.asin(torch.clamp(y_r, -1, 1))
    theta_r = torch.atan2(x_r, z_r)

    # Map spherical coordinates back to image coordinates
    v_r = (phi_r - phi_min) / (phi_max - phi_min) * (H - 1)
    u_r = (theta_r + np.pi) / (2 * np.pi) * (W - 1)

    # Normalize coordinates to [-1, 1] for grid_sample
    grid_u_norm = u_r / (W - 1) * 2 - 1
    grid_v_norm = v_r / (H - 1) * 2 - 1
    grid = torch.stack([grid_u_norm, grid_v_norm], dim=-1)  # (H, W, 2)
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)  # (B, H, W, 2)

    # Sample using bilinear interpolation
    out = torch.nn.functional.grid_sample(
        tensor, grid, mode='bilinear', padding_mode='border', align_corners=True)
    return out

def get_phi_range(orig_H, crop_H, start_row):
    """
    Compute the latitude (phi) range for a cropped equirectangular region.

    Args:
        orig_H (int): Original equirectangular image height.
        crop_H (int): Cropped image height.
        start_row (int): Starting row index of the cropped region.

    Returns:
        tuple: (phi_min, phi_max) in radians.
    """
    phi_min = np.pi / 2 - np.pi * (start_row + crop_H) / orig_H
    phi_max = np.pi / 2 - np.pi * start_row / orig_H
    return phi_min, phi_max


def get_cube_map_grid(face_size, face, device=None, dtype=None):
    """
    Generate a 3D direction grid for a specific cubemap face.

    Args:
        face_size (int): Resolution (height/width) of each cube face.
        face (int): Face index, in {0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z}.
        device (torch.device, optional): Device for the output tensor.
        dtype (torch.dtype, optional): Data type for the output tensor.

    Returns:
        torch.Tensor: Normalized direction vectors of shape (face_size, face_size, 3).
    """
    # Define sampling range in [-1, 1]
    rng = torch.linspace(-1, 1, face_size, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(rng, -rng, indexing='ij')
    ones = torch.ones_like(xx)

    # Define direction vectors for each cube face
    if face == 0:      # +X
        xyz = torch.stack([ones, yy, xx], dim=-1)
    elif face == 1:    # -X
        xyz = torch.stack([-ones, yy, -xx], dim=-1)
    elif face == 2:    # +Y
        xyz = torch.stack([xx, ones, yy], dim=-1)
    elif face == 3:    # -Y
        xyz = torch.stack([xx, -ones, -yy], dim=-1)
    elif face == 4:    # +Z
        xyz = torch.stack([xx, yy, ones], dim=-1)
    elif face == 5:    # -Z
        xyz = torch.stack([-xx, yy, -ones], dim=-1)

    # Normalize direction vectors
    return xyz / torch.norm(xyz, dim=-1, keepdim=True)


def cube_map_from_equirectangular(equi):
    """
    Convert a cropped equirectangular image to cubemap faces.

    Args:
        equi (torch.Tensor): Cropped equirectangular image tensor of shape (B, C, crop_H, W).

    Returns:
        torch.Tensor: Cubemap tensor of shape (B, 6, C, face_size, face_size).
    """
    B, C, crop_H, W = equi.shape
    face_size = crop_H // 2

    # Infer the original equirectangular height and crop starting row
    orig_H = W // 2
    start_row = (orig_H - crop_H) // 2
    phi_min, phi_max = get_phi_range(orig_H, crop_H, start_row)

    device = equi.device
    dtype = equi.dtype
    faces = []

    for face in range(6):
        # Generate 3D direction grid for this face
        xyz = get_cube_map_grid(face_size, face, device=device, dtype=dtype)  # (face_size, face_size, 3)
        x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]

        # Convert 3D coordinates to spherical angles
        theta = torch.atan2(x, z)  # [-pi, pi]
        phi = torch.asin(y)        # [-pi/2, pi/2]

        # Map spherical coordinates to equirectangular coordinates
        v = (phi - phi_min) / (phi_max - phi_min) * (crop_H - 1)
        u = (theta + np.pi) / (2 * np.pi) * (W - 1)

        # Normalize coordinates to [-1, 1] for grid_sample
        grid_u = u / (W - 1) * 2 - 1
        grid_v = v / (crop_H - 1) * 2 - 1
        grid = torch.stack([grid_u, grid_v], dim=-1)
        grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)  # (B, face_size, face_size, 2)

        # Sample from the equirectangular image
        face_img = torch.nn.functional.grid_sample(
            equi, grid, mode='bilinear', padding_mode='border', align_corners=True
        )  # (B, C, face_size, face_size)

        # Rotate 90° counterclockwise
        face_img = torch.rot90(face_img, k=1, dims=(-2, -1))
        faces.append(face_img)

    # Reorder and stack all faces
    indices = [0, 1, 2, 3, 4, 5]
    faces = [faces[i] for i in indices]
    faces = torch.stack(faces, dim=1)  # (B, 6, C, face_size, face_size)
    return faces

class WanVideoPipeline(BasePipeline):

    def __init__(self, device="cuda", torch_dtype=torch.bfloat16, tokenizer_path=None):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16, time_division_factor=4, time_division_remainder=1
        )
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.prompter = WanPrompter(tokenizer_path=tokenizer_path)
        self.text_encoder: WanTextEncoder = None
        self.image_encoder: WanImageEncoder = None
        self.dit: WanModel = None
        self.dit2: WanModel = None
        self.vae: WanVideoVAE = None
        self.motion_controller: WanMotionControllerModel = None
        self.vace: VaceWanModel = None
        self.vace2: VaceWanModel = None
        self.vap: MotWanModel = None
        self.animate_adapter: WanAnimateAdapter = None
        self.in_iteration_models = ("dit", "motion_controller", "vace", "animate_adapter", "vap")
        self.in_iteration_models_2 = ("dit2", "motion_controller", "vace2", "animate_adapter", "vap")
        self.unit_runner = PipelineUnitRunner()
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_PromptEmbedder(),
            WanVideoUnit_S2V(),
            WanVideoUnit_InputVideoEmbedder(),
            # WanVideoUnit_ImageEmbedderVAE(),
            WanVideoUnit_ImageEmbedderCLIP(),
            WanVideoUnit_ImageEmbedderFused(),
            #Action_Extract(),
            #WanVideoUnit_Mask_Video(),
            WanVideoUnit_UCPECameraControl(),

        ]
        self.post_units = [
            WanVideoPostUnit_S2V(),
        ]
        self.model_fn = model_fn_wan_video
        #? -------------------------- 新增：验证相关配置 --------------------------
        self.validation_config = {
            "val_prompts": [  # 固定验证提示词（可根据任务调整）
                "a beautiful sunset over the ocean, 4k, realistic",
                "a cat running in the grass, smooth motion, high detail"
            ],
            "val_input_image_path": None,  # 图生视频的固定输入图路径（可选，None 则为文生视频）
            "val_num_frames": 16,  # 验证生成的帧数（少于训练的49帧，节省时间）
            "val_height": 640,     # 验证生成的高度（可缩小，加快速度）
            "val_width": 1280,     # 验证生成的宽度
            "val_num_inference_steps": 30,  # 推理步数（默认30，少于训练的50步）
            "val_cfg_scale": 5.0,  # CFG系数（控制提示词相关性）
            "val_seed": 42,        # 固定种子，确保可复现
            "val_save_dir": "./validation_results",  # 验证结果保存目录
            "val_fps": 8,          # 保存视频的帧率
        }

    def warm_start_extra_concate(self, model):
        # 检查两个模块是否都存在
        has_orig = hasattr(model, 'patch_embedding')
        has_extra = hasattr(model, 'patch_embedding_extra_concate')
        
        if has_orig and has_extra:
            print("正在执行权重热启动：patch_embedding -> patch_embedding_extra_concate")
            with torch.no_grad():
                orig_w = model.patch_embedding.weight # [dim, in_dim, t, h, w]
                extra_w = model.patch_embedding_extra_concate.weight # [dim, in_dim+4, t, h, w]
                
                # 1. 拷贝原始视觉通道权重 (前 in_dim 个通道)
                in_dim = model.in_dim_patchify
                extra_w.data[:, :in_dim].copy_(orig_w.data)
                
                # 2. 将新增的 4 个通道置零
                # 这样初始状态下，额外的输入不会干扰预训练特征
                extra_w.data[:, in_dim:].zero_()
                
                # 3. 拷贝 Bias
                if model.patch_embedding.bias is not None:
                    model.patch_embedding_extra_concate.bias.data.copy_(model.patch_embedding.bias.data)
            print("✅ 权重热启动完成。")
        else:
            print("⚠️ 未找到匹配的模块，跳过初始化。")

    def load_selective_checkpoint(self, model, ckpt_path, state_dict=None, alpha=1.0, hotload=False):
        # 1. 获取原始 payload (保持原样)
        if state_dict is None:
            print(f"[Checkpoint] 正在从文件加载: {ckpt_path}")
            if ckpt_path.endswith(".safetensors"):
                from safetensors.torch import safe_open
                try:
                    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
                        payload = {k: f.get_tensor(k) for k in f.keys()}
                except Exception as e:
                    print(f"❌ 读取 safetensors 失败: {e}"); return
            else:
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if "state_dict" in payload: payload = payload["state_dict"]
                elif "model_state_dict" in payload: payload = payload["model_state_dict"]
            
            # 清洗 DDP 和 model. 前缀
            payload = {k.replace("module.", "").replace("model.", ""): v for k, v in payload.items()}
        else:
            payload = state_dict


        with torch.no_grad():
            patch_embedding_ori = model.patch_embedding

            patch_embedding_new = nn.Conv3d(100, 3072, kernel_size=(1, 2, 2), stride=(1, 2, 2))
           
            model.patch_embedding = patch_embedding_new #? 为了不让模型从零开始学习如何“看”图像

        dim = model.blocks[0].self_attn.q.weight.shape[0]
        model.img_emb = MLP(1280, dim)
        for block in model.blocks:  # add for I2V
            block.cross_attn.k_img = nn.Linear(dim, dim)
            block.cross_attn.v_img = nn.Linear(dim, dim)
            block.cross_attn.norm_k_img = RMSNorm(dim, eps=1e-6)
        # 2. 修改参数分类逻辑：增加 i2v_layers 和 norm_layers 的过滤
        lora_payload = {}
        other_payload = {}
        
        # 定义需要被提取到 model.load_state_dict 中加载的关键字
        # 这里的逻辑对应优化器中的 i2v_layers, patch_embed 和 norm_layers
        selective_keys = ["img_emb", "k_img", "v_img", "patch_embedding", "norm"]

        for k, v in payload.items():
            k_lower = k.lower()
            # 排除 action 相关的权重（通常是特定任务的 head）
            if "action" in k_lower:
                continue
                
            # 核心判断逻辑
            if "lora_" in k_lower:
                lora_payload[k] = v
            elif any(x in k_lower for x in selective_keys):
                other_payload[k] = v

        # 3. 处理非 LoRA 权重加载 (i2v_layers, patch_embedding, norm_layers)
        if other_payload:
            print(f"📦 正在加载特定层权重 (i2v/patch/norm)...")
            # strict=False 很重要，因为 payload 可能不包含模型的所有参数
            missing, unexpected = model.load_state_dict(other_payload, strict=False)
            print(f"✅ 已加载基础参数数量: {len(other_payload)}")
            if unexpected:
                print(f"⚠️ 意外的参数 (忽略): {unexpected[:3]}...")

        # 4. 核心逻辑：加载 LoRA 权重 (保持原样)
        if lora_payload:
            if hotload:
                print("🚀 正在以 hotload 模式注入 LoRA...")
                count = 0
                for name, module in model.named_modules():
                    if isinstance(module, AutoWrappedLinear):
                        lora_a_name = f'{name}.lora_A.default.weight'
                        lora_b_name = f'{name}.lora_B.default.weight'
                        
                        if lora_a_name in lora_payload and lora_b_name in lora_payload:
                            module.lora_A_weights.append(lora_payload[lora_a_name].to(self.device) * alpha)
                            module.lora_B_weights.append(lora_payload[lora_b_name].to(self.device))
                            count += 1
                print(f"✅ 成功 Hotload 注入 {count} 个 LoRA 模块")
            else:
                print("📦 正在使用 GeneralLoRALoader 加载...")
                loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
                loader.load(model, lora_payload, alpha=alpha)
                print(f"✅ LoRA 加载完成 (Alpha={alpha})")
        print(f"====================================")
    def load_lora(
        self,
        module: torch.nn.Module,
        lora_config: Union[ModelConfig, str] = None,
        alpha=1,
        hotload=False,
        state_dict=None,
    ):
        if state_dict is None:
            if isinstance(lora_config, str):
                lora = load_state_dict(lora_config, torch_dtype=self.torch_dtype, device=self.device)
            else:
                lora_config.download_if_necessary()
                lora = load_state_dict(lora_config.path, torch_dtype=self.torch_dtype, device=self.device)
        else:
            lora = state_dict
        if hotload:
            for name, module in module.named_modules():
                if isinstance(module, AutoWrappedLinear):
                    lora_a_name = f'{name}.lora_A.default.weight'
                    lora_b_name = f'{name}.lora_B.default.weight'
                    if lora_a_name in lora and lora_b_name in lora:
                        module.lora_A_weights.append(lora[lora_a_name] * alpha)
                        module.lora_B_weights.append(lora[lora_b_name])
        else:
            loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
            loader.load(module, lora, alpha=alpha)


    # def load_action_ckpt(
    #         self,
    #         pipe_dit: torch.nn.Module,
    #         ckpt_path: str,
    #         state_dict: Optional[dict] = None,
    #         strict: bool = False,
    #         load_action_ckpt_keywords: Optional[List[str]] = None,
    #         verbose: bool = True,
    #     ) -> Tuple[int, int]:
    #     """
    #     加载 DiT 模型中所有 blocks 的 action 相关权重（cam_encoder + projector + self_attn）。
    #     适配 ActionControl_Module 结构（兼容 CamEncoderMLP 嵌套模块），支持 Float32/BFloat16，支持 DDP 权重。

    #     Args:
    #         pipe_dit: DiT 模型实例（pipe.dit）
    #         ckpt_path: 权重文件路径（.safetensors/.ckpt/.bin/.pth）
    #         state_dict: 直接传入的权重字典（优先级高于 ckpt_path）
    #         strict: 是否严格匹配权重键名（False 则允许部分缺失）
    #         load_action_ckpt_keywords: 仅加载包含这些关键字的模块，如 ["cam_encoder", "self_attn"]；None 表示加载全部
    #         verbose: 是否打印详细调试日志

    #     Returns:
    #         total_missing: 缺失的参数总数
    #         total_unexpected: 多余的参数总数
    #             """
    #     def _load_ckpt(path, device="cpu"):
    #         # 第一步：物理加载（永远先到 CPU，规避 Rust 接口解析错误）
    #         if path.endswith(".safetensors"):
    #             from safetensors.torch import load_file
    #             ckpt = load_file(path, device="cpu") 
    #         else:
    #             ckpt = torch.load(path, map_location="cpu", weights_only=True)
            
    #         payload = ckpt.get("state_dict", ckpt)
            
    #         # 第二步：整体搬运到目标设备 (如 cuda:0)
    #         # 这样做可以确保后续所有 v.abs().sum() 等操作都在 GPU 上快完成
    #         if device != "cpu":
    #             payload = {k: v.to(device) for k, v in payload.items()}
    #         return payload

    #     def _fix_ckpt_keys(ckpt):
    #         fixed_ckpt = {}
    #         for k, v in ckpt.items():
    #             if k.startswith("blocks.") and not k.startswith("pipe.dit."):
    #                 fixed_ckpt[f"pipe.dit.{k}"] = v
    #                 fixed_ckpt[k] = v
    #             else:
    #                 fixed_ckpt[k] = v
    #         return fixed_ckpt

    #     target_device = next(pipe_dit.parameters()).device
    #     target_device = self.device
    #     print(f"DEBUG: pipe_dit device: {next(pipe_dit.parameters()).device}")
    #     print(f"DEBUG: target_device set to: {target_device}")
    #     # 只加载一次 checkpoint，避免重复读盘
    #     if state_dict is None:
    #         raw = _load_ckpt(ckpt_path,device=target_device)
    #         raw = {k.replace("module.", "").replace("action.", ""): v for k, v in raw.items()}
    #         payload = _fix_ckpt_keys(raw)
    #     else:
    #         payload = {k.replace("module.", ""): v for k, v in state_dict.items()}
    #         payload = _fix_ckpt_keys(payload)

    #     if verbose:
    #         cam_encoder_keys = [k for k in payload if "cam_self_attn" in k]
    #         self_attn_keys = [k for k in payload if "cam_self_attn" in k and "weight" in k]
    #         print(f"\n===== [权重预检] 总参数: {len(payload)} | cam_encoder: {len(cam_encoder_keys)} | self_attn(含weight): {len(self_attn_keys)} =====")
    #         if cam_encoder_keys:
    #             s = payload[cam_encoder_keys[0]].abs().sum().item()
    #             print(f"cam_encoder 样例绝对值和: {s:.6f}" + (" ⚠️ 接近零" if s < 1e-7 else " ✅"))
    #         if self_attn_keys:
    #             s = payload[self_attn_keys[0]].abs().sum().item()
    #             print(f"self_attn 样例绝对值和: {s:.6f}" + (" ⚠️ 与初始值接近" if abs(s - 165888.0) < 1.0 else " ✅"))

    #     all_candidate_modules = ["cam_self_attn", ]
    #     if load_action_ckpt_keywords:
    #         target_modules = [m for m in all_candidate_modules if any(kw in m for kw in load_action_ckpt_keywords)]
    #         if not target_modules:
    #             target_modules = all_candidate_modules
    #     else:
    #         target_modules = all_candidate_modules
    #     debug_modules = target_modules
    #     sample_block_idx = 0
    #     original_params = {}

    #     for mod_name in debug_modules:
    #         if hasattr(pipe_dit.blocks[sample_block_idx], mod_name):
    #             module = getattr(pipe_dit.blocks[sample_block_idx], mod_name)
    #             with torch.no_grad():
    #                 param = next(module.parameters())
    #                 original_params[mod_name] = {
    #                     "sum": param.abs().sum().item(),
    #                     "dtype": param.dtype,
    #                     "shape": param.shape,
    #                 }
    #             if verbose:
    #                 print(f"[初始化状态] Block {sample_block_idx}.{mod_name} | dtype={param.dtype} | 绝对值和={original_params[mod_name]['sum']:.6f}")
    #         else:
    #             original_params[mod_name] = None

    #     total_missing = 0
    #     total_unexpected = 0
    #     block_prefixes_base = ["blocks.{}.", "pipe.dit.blocks.{}."]

    #     for block_idx, block in enumerate(pipe_dit.blocks):
    #         current_modules = {m: getattr(block, m) for m in target_modules if hasattr(block, m)}
    #         if not current_modules:
    #             if verbose and block_idx % 10 == 0:
    #                 print(f"[Action CKPT] Block {block_idx}: 无目标模块，跳过。")
    #             continue

    #         prefixes = [p.format(block_idx) for p in block_prefixes_base]
    #         block_payload = {}
    #         for key, value in payload.items():
    #             prefix = next((p for p in prefixes if key.startswith(p)), None)
    #             if prefix is not None:
    #                 block_payload[key[len(prefix):]] = value

    #         if not block_payload and verbose:
    #             print(f"[Action CKPT] 警告：Block {block_idx} 未找到任何匹配的权重。")
    #             continue

    #         for mod_name, module in current_modules.items():
    #             mod_weights = {k: v for k, v in block_payload.items() if k.startswith(f"{mod_name}.")}
    #             if not mod_weights:
    #                 if verbose:
    #                     print(f"[Action CKPT] Block {block_idx}.{mod_name}: 无匹配权重，跳过。")
    #                 continue

    #             target_dtype = next(module.parameters()).dtype
    #             mod_weights_aligned = {}
    #             for k, v in mod_weights.items():
    #                 # 确保每个权重都转换到目标的设备和精度
    #                 if v.dtype != target_dtype or v.device != target_device:
    #                     try:
    #                         mod_weights_aligned[k] = v.to(device=target_device, dtype=target_dtype, non_blocking=True)
    #                     except Exception as e:
    #                         if verbose: print(f"[警告] 转换失败: {e}")
    #                         mod_weights_aligned[k] = v
    #                 else:
    #                     mod_weights_aligned[k] = v

    #             clean_weights = {k[len(f"{mod_name}."):]: v for k, v in mod_weights_aligned.items()}
    #             try:
    #                 missing_keys, unexpected_keys = module.load_state_dict(clean_weights, strict=strict)
    #             except RuntimeError as e:
    #                 if verbose:
    #                     print(f"[警告] Block {block_idx}.{mod_name} 加载失败: {str(e)[:200]}，尝试宽松加载")
    #                 missing_keys, unexpected_keys = module.load_state_dict(clean_weights, strict=False)

    #             total_missing += len(missing_keys)
    #             total_unexpected += len(unexpected_keys)
    #             if verbose and (missing_keys or unexpected_keys or mod_name == "projector"):
    #                 print(f"[Action CKPT] Block {block_idx}.{mod_name} | 缺失: {len(missing_keys)} | 多余: {len(unexpected_keys)}" + (f" 缺失键样例: {missing_keys[:2]}" if missing_keys else ""))

    #         if verbose and (block_idx % 10 == 0 or block_idx == len(pipe_dit.blocks) - 1):
    #             print(f"[进度] Block {block_idx}/{len(pipe_dit.blocks)-1} | 累计缺失: {total_missing} | 多余: {total_unexpected}")

    #     if verbose:
    #         print("\n" + "=" * 60)
    #         print(f"[加载完成] 总计缺失: {total_missing} | 总计多余: {total_unexpected}")
    #         print("=" * 60)
    #         for mod_name in debug_modules:
    #             if original_params.get(mod_name) is None:
    #                 continue
    #             module = getattr(pipe_dit.blocks[sample_block_idx], mod_name)
    #             with torch.no_grad():
    #                 new_sum = next(module.parameters()).abs().sum().item()
    #             orig_sum = original_params[mod_name]["sum"]
    #             status = "✅ 已更新" if abs(orig_sum - new_sum) > 1e-6 else "❌ 无变化"
    #             print(f"📊 {mod_name} (Block {sample_block_idx}): 加载前 {orig_sum:.6f} -> 加载后 {new_sum:.6f} {status}")
    #             if abs(orig_sum - new_sum) <= 1e-6:
    #                 warnings.warn(f"{mod_name} 权重数值无变化，请检查权重文件或键名匹配。")

    #     with torch.no_grad():
    #         for block_idx, block in enumerate(pipe_dit.blocks):
    #             for mod_name in target_modules:
    #                 if hasattr(block, mod_name):
    #                     m = getattr(block, mod_name)
    #                     # 1. 移动模块本身（处理标准的 nn.Module 结构）
    #                     m.to(device=target_device, dtype=torch.bfloat16) # 强制转 bf16 适配 Wan
                        
    #                     # 2. 针对可能存在的嵌套属性（针对 Wan 这种自定义结构）
    #                     for sub_name, sub_m in m.named_modules():
    #                         sub_m.to(device=target_device, dtype=torch.bfloat16)
                        
    #                     # 3. 终极补丁：如果内部有独立参数没挂在 named_modules 下
    #                     for param in m.parameters():
    #                         param.data = param.data.to(target_device)
    #                         if param.grad is not None:
    #                             param.grad.data = param.grad.data.to(target_device)

    #     if verbose:
    #         # 验证最终状态
    #         sample_mod = getattr(pipe_dit.blocks[0], target_modules[0])
    #         print(f"✅ 设备同步完成: {target_modules[0]} 最终设备: {next(sample_mod.parameters()).device}")
    #     return total_missing, total_unexpected
    def load_action_ckpt(
            self,
            pipe_dit: torch.nn.Module,
            ckpt_path: str,
            state_dict: Optional[dict] = None,
            strict: bool = False,
            verbose: bool = True,
        ) -> Tuple[int, int]:
        """
        加载 DiT 模型中所有 blocks 的 action 相关权重（cam_encoder + projector + self_attn）。
        适配 ActionControl_Module 结构（兼容CamEncoderMLP嵌套模块），支持 Float32/BFloat16 精度，支持 DDP 权重。
        
        核心修复：
        1. 新增键名前缀自动补全（blocks. → pipe.dit.blocks.），解决键名不匹配导致的加载失败。
        2. 修复了 Projector 权重因过滤逻辑和精度对齐导致的加载失败问题。
        3. 新增逐模块调试日志，精准定位权重匹配情况。
        4. 支持对 cam_encoder/projector/self_attn 全模块的数值验证。
        5. 优化精度对齐逻辑，兼容 BFloat16/Float32 混合精度场景。
        
        Args:
            pipe_dit: DiT 模型实例（pipe.dit）
            ckpt_path: 权重文件路径（.safetensors/.ckpt/.bin/.pth）
            state_dict: 直接传入的权重字典（优先级高于ckpt_path）
            strict: 是否严格匹配权重键名（False则允许部分缺失）
        
        Returns:
            total_missing: 缺失的参数总数
            total_unexpected: 多余的参数总数
        """
        # --------------------------
        # 1️⃣ 加载/处理 State Dict（主逻辑）
        # --------------------------
        ACTION_KEY_MARKERS = ("cam_encoder", "cam_self_attn")

        def _load_ckpt(path):
            """仅加载 action 相关权重，避免将完整 24GB checkpoint 全部读入内存。"""
            if path.endswith(".safetensors"):
                from safetensors import safe_open
                sd = {}
                with safe_open(path, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if any(marker in k for marker in ACTION_KEY_MARKERS):
                            sd[k] = f.get_tensor(k)
                if sd:
                    return sd
                from safetensors.torch import load_file
                return load_file(path, device="cpu")
            else:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                full_sd = ckpt.get("state_dict", ckpt)
                return {
                    k: v for k, v in full_sd.items()
                    if any(marker in k for marker in ACTION_KEY_MARKERS)
                } or full_sd

        raw_ckpt = _load_ckpt(ckpt_path) if ckpt_path else (state_dict or {})
        raw_ckpt = {k.replace("module.", ""): v for k, v in raw_ckpt.items()}

        # 🔴 核心修复1：自动补全键名前缀（blocks. → pipe.dit.blocks.）
        def _fix_ckpt_keys(ckpt):
            """修复键名前缀不匹配问题"""
            fixed_ckpt = {}
            for k, v in ckpt.items():
                # 情况1：权重文件是 blocks.0.xxx，模型是 pipe.dit.blocks.0.xxx
                if k.startswith("blocks.") and not k.startswith("pipe.dit."):
                    fixed_k = f"pipe.dit.{k}"
                    fixed_ckpt[fixed_k] = v
                    # 保留原键名（兼容旧逻辑）
                    fixed_ckpt[k] = v
                else:
                    fixed_ckpt[k] = v
            return fixed_ckpt
        
        # 应用键名修复
        raw_ckpt = _fix_ckpt_keys(raw_ckpt)

        if verbose:
            cam_encoder_keys = [k for k in raw_ckpt.keys() if "cam_encoder" in k]
            print(f"\n===== [权重预检] cam_encoder 参数数量: {len(cam_encoder_keys)} =====")
            if cam_encoder_keys:
                sample_key = cam_encoder_keys[0]
                param_sum = raw_ckpt[sample_key].abs().sum().item()
                param_max = raw_ckpt[sample_key].abs().max().item()
                print(f"参数 {sample_key} | 绝对值和: {param_sum:.6f} | 最大值: {param_max:.6f}")
                if param_sum < 1e-7:
                    print("⚠️ 警告：cam_encoder 权重接近全零，可能是未训练的初始化权重！")
                else:
                    print("✅ cam_encoder 权重非零，状态正常。")
            else:
                print("❌ 错误：权重文件中未找到 cam_encoder 相关参数！")

            self_attn_keys = [k for k in raw_ckpt.keys() if "self_attn" in k and "weight" in k]
            if self_attn_keys:
                sample_key = self_attn_keys[0]
                init_sum = 165888.0
                param_sum = raw_ckpt[sample_key].abs().sum().item()
                param_max = raw_ckpt[sample_key].abs().max().item()
                print(f"参数 {sample_key} | 绝对值和: {param_sum:.6f} (初始值: {init_sum:.6f}) | 最大值: {param_max:.6f}")
                if abs(param_sum - init_sum) < 1e-7:
                    print("⚠️ 警告：self_attn 权重无变化，是初始值！")
                    print(f"📌 权重文件中前5个self_attn键: {self_attn_keys[:5]}")
                else:
                    print("✅ self_attn 权重已训练，数值有变化。")
            else:
                print("❌ 错误：权重文件中未找到 self_attn 相关参数！")

        if state_dict is None:
            payload = {
                k.replace("module.", "").replace("action.", ""): v
                for k, v in raw_ckpt.items()
            }
        else:
            payload = state_dict.copy()
            payload = {k.replace("module.", ""): v for k, v in payload.items()}

        payload = _fix_ckpt_keys(payload)

        if verbose:
            print(f"[Action CKPT] 最终载入的总参数数: {len(payload)}")

        # --------------------------
        # 2️⃣ 初始化统计与采样验证（全模块）
        # --------------------------
        total_missing = 0
        total_unexpected = 0
        target_modules = ["cam_self_attn"]
        debug_modules = ["cam_self_attn"]
        
        # target_modules = ["cam_encoder", "projector", "self_attn","cam_scale_layer","cam_shift_layer"]
        # debug_modules = ["cam_encoder", "projector", "self_attn","cam_scale_layer","cam_shift_layer"]
        # target_modules = ["cam_encoder","cam_scale_layer","cam_shift_layer"]
        # debug_modules = ["cam_encoder","cam_scale_layer","cam_shift_layer"]
        sample_block_idx = 0  # 固定使用第一个 Block 做对比验证
        original_params = {}

        # 遍历所有调试模块，记录加载前的数值状态
        for mod_name in debug_modules:
            if hasattr(pipe_dit.blocks[sample_block_idx], mod_name):
                module = getattr(pipe_dit.blocks[sample_block_idx], mod_name)
                with torch.no_grad():
                    param = next(module.parameters())
                    original_params[mod_name] = {
                        "sum": param.abs().sum().item(),
                        "max": param.abs().max().item(),
                        "dtype": param.dtype,
                        "shape": param.shape
                    }
                print(f"[初始化状态] Block {sample_block_idx}.{mod_name} | 精度: {param.dtype} | 形状: {param.shape} | 绝对值和: {original_params[mod_name]['sum']:.6f}")
            else:
                original_params[mod_name] = None
                print(f"[初始化状态] Block {sample_block_idx} 不存在 {mod_name} 模块，跳过验证。")

        # --------------------------
        # 3️⃣ 遍历 Blocks 加载权重（核心修复区）
        # --------------------------
        for block_idx, block in enumerate(pipe_dit.blocks):
            # 获取当前 Block 下的目标模块
            current_modules = {}
            for mod_name in target_modules:
                if hasattr(block, mod_name):
                    current_modules[mod_name] = getattr(block, mod_name)
            
            if not current_modules:
                if block_idx % 10 == 0:  # 只打印部分日志，避免刷屏
                    print(f"[Action CKPT] Block {block_idx}: 无目标模块，跳过。")
                continue

            # 🔴 优化：支持双前缀匹配（blocks.0 和 pipe.dit.blocks.0）
            block_prefixes = [
                f"blocks.{block_idx}.",
                f"pipe.dit.blocks.{block_idx}."
            ]
            block_payload = {}
            for key, value in payload.items():
                if any(key.startswith(prefix) for prefix in block_prefixes):
                    # 移除前缀，得到模块内的相对路径
                    for prefix in block_prefixes:
                        if key.startswith(prefix):
                            internal_key = key[len(prefix):]
                            break
                    block_payload[internal_key] = value

            if not block_payload:
                print(f"[Action CKPT] 警告：Block {block_idx} 未找到任何匹配的权重。")
                continue

            # --------------------------
            # 3.2 分模块加载（独立精度对齐）
            # --------------------------
            for mod_name, module in current_modules.items():
                # 筛选当前模块的权重
                mod_weights = {k: v for k, v in block_payload.items() if k.startswith(f"{mod_name}.")}
                
                # 🔴 新增调试：强制打印 Projector 的匹配情况
                if mod_name == "projector":
                    print(f"\n[Debug Projector] Block {block_idx} 匹配到 {len(mod_weights)} 个权重键: {list(mod_weights.keys())}")
                    if mod_weights:
                        # 检查权重是否为单位矩阵（诊断是否为旧权重）
                        weight_tensor = mod_weights.get(f"{mod_name}.weight", None)
                        if weight_tensor is not None:
                            eye_sum = torch.eye(weight_tensor.shape[0], dtype=weight_tensor.dtype).abs().sum().item()
                            ckpt_sum = weight_tensor.abs().sum().item()
                            print(f"[Debug Projector] 权重绝对值和: {ckpt_sum:.6f} | 单位矩阵和: {eye_sum:.6f}")
                            if abs(ckpt_sum - eye_sum) < 1e-5:
                                print(f"[Debug Projector] ⚠️ 该权重仍是单位矩阵，训练未更新！")
                            else:
                                print(f"[Debug Projector] ✅ 权重已偏离单位矩阵，训练有效！")
                # 🔴 新增调试：强制打印 self_attn 的匹配与数值状态
                if mod_name == "self_attn":
                    print(f"\n[Debug SelfAttn] Block {block_idx} 匹配到 {len(mod_weights)} 个权重键: {list(mod_weights.keys())[:5]}...")
                    
                    if mod_weights:
                        # 选取一个子模块（如 k.weight）进行深度检查
                        test_key = f"{mod_name}.k.weight"
                        if test_key in mod_weights:
                            ckpt_val = mod_weights[test_key].abs().sum().item()
                            
                            # 获取模型当前（加载前）的实时数值
                            with torch.no_grad():
                                current_val = module.k.weight.abs().sum().item()
                            
                            print(f"[Debug SelfAttn] CKPT权重和: {ckpt_val:.6f} | 模型当前权重和: {current_val:.6f}")
                            
                            # 判定逻辑
                            diff = abs(ckpt_val - current_val)
                            if diff < 1e-6:
                                # 如果两者相等，说明要么是加载了相同的值，要么是模型本身就没变
                                # 165888.0 是 Wan 模型典型的初始化常数和
                                if abs(ckpt_val - 165888.0) < 1.0: 
                                    print(f"[Debug SelfAttn] ⚠️ 匹配到的权重数值与初始化常数(165888)一致，可能加载了未训练的权重！")
                                else:
                                    print(f"[Debug SelfAttn] ℹ️ CKPT与当前模型数值一致（Diff: {diff:.8f}），若非首次加载，这通常正常。")
                            else:
                                print(f"[Debug SelfAttn] ✅ 检测到数值差异 ({diff:.6f})，权重即将/已经更新。")
                        else:
                            print(f"[Debug SelfAttn] ❌ 警告：未在 mod_weights 中找到关键键 {test_key}，检查前缀过滤逻辑！")
                            
                if not mod_weights:
                    print(f"[Action CKPT] Block {block_idx}.{mod_name}: 无匹配权重，跳过。")
                    continue

                # 🔴 优化精度对齐：处理 tensor 已是目标 dtype 的情况，避免冗余转换
                target_dtype = next(module.parameters()).dtype
                mod_weights_aligned = {}
                for k, v in mod_weights.items():
                    if v.dtype != target_dtype:
                        # 安全转换：避免运行时错误
                        try:
                            mod_weights_aligned[k] = v.to(dtype=target_dtype, non_blocking=True)
                        except Exception as e:
                            print(f"[警告] Block {block_idx}.{mod_name} 权重 {k} 精度转换失败: {e}，使用原精度")
                            mod_weights_aligned[k] = v
                    else:
                        mod_weights_aligned[k] = v

                # 清理键名前缀（如 'projector.weight' -> 'weight'）
                clean_weights = {k[len(f"{mod_name}."):]: v for k, v in mod_weights_aligned.items()}

                # 执行加载
                try:
                    missing_keys, unexpected_keys = module.load_state_dict(clean_weights, strict=strict)
                except RuntimeError as e:
                    print(f"[警告] Block {block_idx}.{mod_name} 加载失败: {str(e)[:200]}，尝试宽松加载")
                    missing_keys, unexpected_keys = module.load_state_dict(clean_weights, strict=False)
                
                # 更新统计
                total_missing += len(missing_keys)
                total_unexpected += len(unexpected_keys)

                # 日志输出
                if missing_keys or unexpected_keys or mod_name == "projector":
                    print(f"[Action CKPT] Block {block_idx}.{mod_name} | 缺失: {len(missing_keys)} | 多余: {len(unexpected_keys)}")
                    if missing_keys:
                        print(f"  - 缺失: {missing_keys[:3]}")  # 只打印前3个

            # 进度条
            if block_idx % 10 == 0 or block_idx == len(pipe_dit.blocks) - 1:
                print(f"\n[进度] 已处理 Block {block_idx}/{len(pipe_dit.blocks)-1} | 累计缺失: {total_missing} | 累计多余: {total_unexpected}")

        # --------------------------
        # 4️⃣ 最终验证与结果汇总
        # --------------------------
        print("\n" + "="*80)
        print(f"[加载完成] 总计缺失参数: {total_missing} | 总计多余参数: {total_unexpected}")
        print("="*80)

        # 逐模块验证数值变化
        for mod_name in debug_modules:
            if original_params[mod_name] is None:
                continue
            
            module = getattr(pipe_dit.blocks[sample_block_idx], mod_name)
            with torch.no_grad():
                param = next(module.parameters())
                new_sum = param.abs().sum().item()
                new_max = param.abs().max().item()
                new_dtype = param.dtype

            orig_sum = original_params[mod_name]["sum"]
            orig_dtype = original_params[mod_name]["dtype"]
            print(f"\n📊 {mod_name} 权重数值对比 (Block {sample_block_idx}):")
            print(f"   - 加载前: 绝对值和 = {orig_sum:.6f} | 精度 = {orig_dtype}")
            print(f"   - 加载后: 绝对值和 = {new_sum:.6f} | 精度 = {new_dtype}")

            if abs(orig_sum - new_sum) > 1e-6:
                print(f"   ✅ {mod_name} 权重已成功更新！")
            else:
                warnings.warn(f"\n❌ {mod_name} 权重数值无变化！"
                            f"\n   原因排查: 1. 权重文件是单位矩阵(未训练) 2. 键名匹配但未加载 3. Strict=False 导致静默失败。")

        return total_missing, total_unexpected
    def training_loss(self, **inputs):
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * self.scheduler.num_train_timesteps)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * self.scheduler.num_train_timesteps)
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)
        
        # 需要保存第一帧，并在添加噪声和计算loss时排除第一帧
        fuse_vae_embedding = inputs.get("fuse_vae_embedding_in_latents", False)
        first_frame_latents = None
        if fuse_vae_embedding and "first_frame_latents" in inputs:
            first_frame_latents = inputs["first_frame_latents"]
        
        by_myself=True
        #by_myself=False
        if by_myself:
            
            # 添加噪声
            inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
            # 对于I2V任务，第一帧不应该添加噪声，保持原始值
            if fuse_vae_embedding and first_frame_latents is not None:
                inputs["latents"][:, :, 0:1] = first_frame_latents
            training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)
            noise_pred = self.model_fn(**inputs, timestep=timestep)

            # 计算loss时，排除第一帧（第一帧是条件，不需要预测）
            if fuse_vae_embedding and first_frame_latents is not None:
                # 只对第一帧之后的帧计算loss
                loss = torch.nn.functional.mse_loss(
                    noise_pred[:, :, 1:].float(), 
                    training_target[:, :, 1:].float()
                )
            else:
                # 正常计算所有帧的loss
                loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
            # loss = loss * self.scheduler.training_weight(timestep)
        else:
            inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
            training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)
            noise_pred = self.model_fn(**inputs, timestep=timestep)
            loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())

        loss_mode="360DVD"
        loss_mode="default"
        weight_matrix=None
        if loss_mode == "360DVD":
            #? followd 360 DVD Latitude-aware loss
            h = noise_pred.shape[-2]
            w = noise_pred.shape[-1]
            weight_matrix = torch.zeros((h, w))
            for i in range(h):
                for j in range(w):
                    weight_matrix[i, j] = abs(
                        torch.cos(
                            ((2 * i - h + 1) / (2 * h)) * torch.tensor(math.pi)
                        )
                    )
            weight_matrix = weight_matrix.to(noise_pred.device)
            if fuse_vae_embedding and first_frame_latents is not None:
                loss = torch.mean(
                            # weight_matrix * (noise_pred.float() - training_target.float()) ** 2
                            weight_matrix * (noise_pred[:, :, 1:].float() - training_target[:, :, 1:].float()) ** 2 #过滤第一帧
                        )
            else:
                loss = torch.mean(
                            # weight_matrix * (noise_pred.float() - training_target.float()) ** 2
                            weight_matrix * (noise_pred.float() - training_target.float()) ** 2 #过滤第一帧
                        )
            
        
        loss_refine = ["yaw_loss"]  # ["yaw_loss"] / ["cube_loss"] / []
        loss_refine = []
        for loss_type in loss_refine:
            if loss_type == "yaw_loss":
                if fuse_vae_embedding and first_frame_latents is not None:
                    yaw_loss = self.yaw_loss(
                                            inputs["input_latents"][:, :, 1:], 
                                            noise_pred[:, :, 1:], 
                                            inputs["noise"][:, :, 1:],
                                            self.scheduler.training_weight(timestep)
                                            #weight_matrix
                                            )
                else:
                    yaw_loss = self.yaw_loss(
                                            inputs["input_latents"], 
                                            noise_pred, 
                                            inputs["noise"],
                                            self.scheduler.training_weight(timestep)
                                            #weight_matrix
                                            )
                if yaw_loss is not None:
                    loss = loss + 0.1*yaw_loss
            elif loss_type == "cube_loss":
                if fuse_vae_embedding and first_frame_latents is not None:
                    cube_loss = 0.1*self.cube_loss(inputs["input_latents"][:, :, 1:],
                                            noise_pred[:, :, 1:],
                                            inputs["noise"][:, :, 1:],
                                            self.scheduler.training_weight(timestep)
                                            #weight_matrix
                                            )
                else:
                    cube_loss = 0.1*self.cube_loss(inputs["input_latents"],
                                            noise_pred,
                                            inputs["noise"],
                                            self.scheduler.training_weight(timestep)
                                            #weight_matrix
                                            )
                if cube_loss is not None:
                    loss = loss + cube_loss


        loss = loss * self.scheduler.training_weight(timestep)
        return loss

    def yaw_loss(self, pixel_latents=None,model_pred=None, noise=None, weighting=None):
        """
        根据DIT360 增加yaw loss
        """
        if pixel_latents == None:
            return None
        if pixel_latents.ndim == 5:
            B, C, F, H, W = pixel_latents.shape
            pixel_latents = pixel_latents.reshape(B*F, C, H, W)
            model_pred = model_pred.reshape(B*F, C, H, W)
            noise = noise.reshape(B*F, C, H, W)
        # angles = [60, 180, 300]
        angles = [60, 120, 180, 240, 300]
        a = random.choice(angles)
        target_yaw = equirectangular_rotate_yaw(
            noise.clone(), a) - equirectangular_rotate_yaw(pixel_latents.clone(), a)
        model_pred_yaw = equirectangular_rotate_yaw(model_pred.clone(), a)
        if weighting.ndim == 0:  # scalar
            weighting = torch.ones((target_yaw.shape[0], 1, target_yaw.shape[2], target_yaw.shape[3]), device=target_yaw.device)
        elif weighting.ndim == 1:  # [B*F]
            weighting = weighting.view(-1, 1, 1, 1).expand(-1, target_yaw.shape[1], target_yaw.shape[2], target_yaw.shape[3])

        loss_yaw = torch.mean(
            (weighting.float() * (model_pred_yaw.float() - target_yaw.float())
             ** 2).reshape(target_yaw.shape[0], -1), 1,
        )
        loss_yaw = loss_yaw.mean()
        return loss_yaw
    def cube_loss(self, pixel_latents=None, model_pred=None, noise=None, weighting=None):
        """
        根据DIT360 增加cube上的loss
        """
        if pixel_latents is None:
            return None
        if pixel_latents.ndim == 5:
            B, C, F, H, W = pixel_latents.shape
            pixel_latents = pixel_latents.reshape(B*F, C, H, W)
            model_pred = model_pred.reshape(B*F, C, H, W)
            noise = noise.reshape(B*F, C, H, W)
        target_cube = cube_map_from_equirectangular(
            noise.clone()) - cube_map_from_equirectangular(pixel_latents.clone())
        model_pred_cube = cube_map_from_equirectangular(model_pred.clone())
        if weighting is None:
            weighting = torch.ones((target_cube.shape[0], 1, 1, 1, 1), device=target_cube.device)
        elif weighting.ndim == 0:  # scalar
            weighting = weighting * torch.ones((target_cube.shape[0], 1, 1, 1, 1), device=target_cube.device)
        elif weighting.ndim == 1:  # [B*F]
            weighting = weighting.view(-1, 1, 1, 1, 1).expand(-1, target_cube.shape[1], target_cube.shape[2], target_cube.shape[3], target_cube.shape[4])
        else:
                # 已经是 [B*F, 6, C, Hf, Wf]
            assert weighting.shape == target_cube.shape, f"weighting shape {weighting.shape} != target_cube shape {target_cube.shape}"

        loss_cube = torch.mean(
            (weighting.float() * (model_pred_cube.float() -
             target_cube.float()) ** 2).reshape(target_cube.shape[0], -1), 1,
        )
        loss_cube = loss_cube.mean()
        return loss_cube


    def enable_vram_management(self, num_persistent_param_in_dit=None, vram_limit=None, vram_buffer=0.5):
        self.vram_management_enabled = True
        if num_persistent_param_in_dit is not None:
            vram_limit = None
        else:
            if vram_limit is None:
                vram_limit = self.get_vram()
            vram_limit = vram_limit - vram_buffer
        if self.text_encoder is not None:
            dtype = next(iter(self.text_encoder.parameters())).dtype
            enable_vram_management(
                self.text_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Embedding: AutoWrappedModule,
                    T5RelativeEmbedding: AutoWrappedModule,
                    T5LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit is not None:
            from ..models.longcat_video_dit import LayerNorm_FP32, RMSNorm_FP32
            dtype = next(iter(self.dit.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.Conv1d: AutoWrappedModule,
                    torch.nn.Embedding: AutoWrappedModule,
                    LayerNorm_FP32: AutoWrappedModule,
                    RMSNorm_FP32: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit2 is not None:
            dtype = next(iter(self.dit2.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit2,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.vae is not None:
            dtype = next(iter(self.vae.parameters())).dtype
            enable_vram_management(
                self.vae,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    RMS_norm: AutoWrappedModule,
                    CausalConv3d: AutoWrappedModule,
                    Upsample: AutoWrappedModule,
                    torch.nn.SiLU: AutoWrappedModule,
                    torch.nn.Dropout: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=self.device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
        if self.image_encoder is not None:
            dtype = next(iter(self.image_encoder.parameters())).dtype
            enable_vram_management(
                self.image_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.motion_controller is not None:
            dtype = next(iter(self.motion_controller.parameters())).dtype
            enable_vram_management(
                self.motion_controller,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.vace is not None:
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.vace,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                    RMSNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.audio_encoder is not None:
            # TODO: need check
            dtype = next(iter(self.audio_encoder.parameters())).dtype
            enable_vram_management(
                self.audio_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.LayerNorm: AutoWrappedModule,
                    torch.nn.Conv1d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
            
            
    def initialize_usp(self):
        import torch.distributed as dist
        from xfuser.core.distributed import initialize_model_parallel, init_distributed_environment
        dist.init_process_group(backend="nccl", init_method="env://")
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=1,
            ulysses_degree=dist.get_world_size(),
        )
        torch.cuda.set_device(dist.get_rank())
            
            
    def enable_usp(self):
        from xfuser.core.distributed import get_sequence_parallel_world_size
        from ..distributed.xdit_context_parallel import usp_attn_forward, usp_dit_forward

        for block in self.dit.blocks:
            block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
        self.dit.forward = types.MethodType(usp_dit_forward, self.dit)
        if self.dit2 is not None:
            for block in self.dit2.blocks:
                block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
            self.dit2.forward = types.MethodType(usp_dit_forward, self.dit2)
        self.sp_size = get_sequence_parallel_world_size()
        self.use_unified_sequence_parallel = True


    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cuda",
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/*"),
        audio_processor_config: ModelConfig = None,
        redirect_common_files: bool = True,
        use_usp=False,
    ):
        # Redirect model path
        if redirect_common_files:
            redirect_dict = {
                "models_t5_umt5-xxl-enc-bf16.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "Wan2.1_VAE.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": "Wan-AI/Wan2.1-I2V-14B-480P",
            }
            for model_config in model_configs:
                if model_config.origin_file_pattern is None or model_config.model_id is None:
                    continue
                if model_config.origin_file_pattern in redirect_dict and model_config.model_id != redirect_dict[model_config.origin_file_pattern]:
                    print(f"To avoid repeatedly downloading model files, ({model_config.model_id}, {model_config.origin_file_pattern}) is redirected to ({redirect_dict[model_config.origin_file_pattern]}, {model_config.origin_file_pattern}). You can use `redirect_common_files=False` to disable file redirection.")
                    model_config.model_id = redirect_dict[model_config.origin_file_pattern]
        
        # Initialize pipeline
        pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype)
        if use_usp: pipe.initialize_usp()
        
        # Download and load models
        model_manager = ModelManager()
        for model_config in model_configs:
            model_config.download_if_necessary(use_usp=use_usp)
            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or device,
                torch_dtype=model_config.offload_dtype or torch_dtype
            )
        
        # Load models
        pipe.text_encoder = model_manager.fetch_model("wan_video_text_encoder")
        dit = model_manager.fetch_model("wan_video_dit", index=2)
        if isinstance(dit, list):
            pipe.dit, pipe.dit2 = dit
        else:
            pipe.dit = dit
        pipe.vae = model_manager.fetch_model("wan_video_vae")
        pipe.image_encoder = model_manager.fetch_model("wan_video_image_encoder")
        pipe.motion_controller = model_manager.fetch_model("wan_video_motion_controller")
        vace = model_manager.fetch_model("wan_video_vace", index=2)
        pipe.vap = model_manager.fetch_model("wan_video_vap")
        if isinstance(vace, list):
            pipe.vace, pipe.vace2 = vace
        else:
            pipe.vace = vace
        pipe.audio_encoder = model_manager.fetch_model("wans2v_audio_encoder")
        pipe.animate_adapter = model_manager.fetch_model("wan_video_animate_adapter")

        # Size division factor
        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        # Initialize tokenizer
        tokenizer_config.download_if_necessary(use_usp=use_usp)
        pipe.prompter.fetch_models(pipe.text_encoder)
        pipe.prompter.fetch_tokenizer(tokenizer_config.path)

        if audio_processor_config is not None:
            audio_processor_config.download_if_necessary(use_usp=use_usp)
            from transformers import Wav2Vec2Processor
            pipe.audio_processor = Wav2Vec2Processor.from_pretrained(audio_processor_config.path)
        # Unified Sequence Parallel
        if use_usp: pipe.enable_usp()
        return pipe


    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        motion_prompt: Optional[str] = None,
        negative_motion_prompt: Optional[str] = "",
        motion_scale: float = 1.0,
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        input_mask: Optional[Image.Image] = None,
        # First-last-frame-to-video
        end_image: Optional[Image.Image] = None,
        # Video-to-video
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # Speech-to-video
        input_audio: Optional[np.array] = None,
        audio_embeds: Optional[torch.Tensor] = None,
        audio_sample_rate: Optional[int] = 16000,
        s2v_pose_video: Optional[list[Image.Image]] = None,
        s2v_pose_latents: Optional[torch.Tensor] = None,
        motion_video: Optional[list[Image.Image]] = None,
        # ControlNet
        control_video: Optional[list[Image.Image]] = None,
        reference_image: Optional[Image.Image] = None,
        # Camera control
        camera_control_direction: Optional[Literal["Left", "Right", "Up", "Down", "LeftUp", "LeftDown", "RightUp", "RightDown"]] = None,
        camera_control_speed: Optional[float] = 1/54,
        camera_control_origin: Optional[tuple] = (0, 0.532139961, 0.946026558, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
        # VACE
        vace_video: Optional[list[Image.Image]] = None,
        vace_video_mask: Optional[Image.Image] = None,
        vace_reference_image: Optional[Image.Image] = None,
        vace_scale: Optional[float] = 1.0,
        # Animate
        animate_pose_video: Optional[list[Image.Image]] = None,
        animate_face_video: Optional[list[Image.Image]] = None,
        animate_inpaint_video: Optional[list[Image.Image]] = None,
        animate_mask_video: Optional[list[Image.Image]] = None,
        # VAP
        vap_video: Optional[list[Image.Image]] = None,
        vap_prompt: Optional[str] = " ",
        negative_vap_prompt: Optional[str] = " ",
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        # Boundary
        switch_DiT_boundary: Optional[float] = 0.875,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Speed control
        motion_bucket_id: Optional[int] = None,
        # LongCat-Video
        longcat_video: Optional[list[Image.Image]] = None,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # Sliding window
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # progress_bar
        progress_bar_cmd=tqdm,
        cam_emb=None,
        cam_emb_neg=None,
        control_camera_dit_input=None,
        control_camera_dit_input_neg=None,
        pose_path = None,
    ):
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)
        
        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "motion_prompt": motion_prompt,
            "vap_prompt": vap_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "negative_motion_prompt": negative_motion_prompt,
            "negative_vap_prompt": negative_vap_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_shared = {#后续condition unit和每一步DiT都能访问它们
            "input_image": input_image,
            "input_mask": input_mask,
            "end_image": end_image,
            "input_video": input_video, "denoising_strength": denoising_strength,
            "control_video": control_video, "reference_image": reference_image,
            "camera_control_direction": camera_control_direction, "camera_control_speed": camera_control_speed, "camera_control_origin": camera_control_origin,
            "vace_video": vace_video, "vace_video_mask": vace_video_mask, "vace_reference_image": vace_reference_image, "vace_scale": vace_scale,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "motion_scale": motion_scale,
            "sigma_shift": sigma_shift,
            "motion_bucket_id": motion_bucket_id,
            "longcat_video": longcat_video,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size, "sliding_window_stride": sliding_window_stride,
            "input_audio": input_audio, "audio_sample_rate": audio_sample_rate, "s2v_pose_video": s2v_pose_video, "audio_embeds": audio_embeds, "s2v_pose_latents": s2v_pose_latents, "motion_video": motion_video,
            "animate_pose_video": animate_pose_video, "animate_face_video": animate_face_video, "animate_inpaint_video": animate_inpaint_video, "animate_mask_video": animate_mask_video,
            "vap_video": vap_video, 
            "i2v_type": "origin"

        }
        if cam_emb is not None:
            inputs_posi["cam_emb"] = cam_emb
        if cam_emb_neg is not None:
            inputs_nega["cam_emb"] = cam_emb_neg
        if control_camera_dit_input is not None:
            inputs_posi["control_camera_dit_input"] = control_camera_dit_input
        if control_camera_dit_input_neg is not None:
            inputs_nega["control_camera_dit_input"] = control_camera_dit_input_neg
        if pose_path is not None:
            inputs_shared["traj_txt"] = pose_path

        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            # Switch DiT if necessary
            if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2
                models["vace"] = self.vace2
              
                
            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            
            # Inference
            noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi

            # Scheduler
            inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])
            if "first_frame_latents" in inputs_shared:
                first_frame_mask = inputs_shared.get("first_frame_latent_mask")
                if first_frame_mask is None:
                    inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]
                else:
                    current = inputs_shared["latents"][:, :, 0:1]
                    inputs_shared["latents"][:, :, 0:1] = (
                        current * (1.0 - first_frame_mask)
                        + inputs_shared["first_frame_latents"] * first_frame_mask
                    )
        
        # VACE (TODO: remove it)
        if vace_reference_image is not None or (animate_pose_video is not None and animate_face_video is not None):
            if vace_reference_image is not None and isinstance(vace_reference_image, list):
                f = len(vace_reference_image)
            else:
                f = 1
            inputs_shared["latents"] = inputs_shared["latents"][:, :, f:]
        # post-denoising, pre-decoding processing logic
        for unit in self.post_units:
            inputs_shared, _, _ = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        # Decode
        self.load_models_to_device(['vae'])
        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])

        return video
    #? -------------------------- 新增：验证核心方法 --------------------------
    @torch.no_grad()
    def validate(
        self,
        epoch: int,  # 当前训练轮数
        step: int = 0,  # 当前训练步数（可选）
        val_dataloader: Optional[torch.utils.data.DataLoader] = None,  # 验证集数据加载器（可选）
        swanlab_runner=None  # SwanLab 实例（可选，用于日志记录）
    ):
        """
        训练时模型验证方法
        Args:
            epoch: 当前训练轮数
            step: 当前训练步数
            val_dataloader: 验证集数据加载器（若提供，计算验证损失）
            swanlab_runner: SwanLab 实例（用于记录验证指标和生成视频）
        """
        # 1. 初始化验证结果保存目录
        val_save_dir = os.path.join(self.validation_config["val_save_dir"], f"epoch_{epoch}_step_{step}")
        os.makedirs(val_save_dir, exist_ok=True)
        
        # 2. 生成固定验证样本（文生视频/图生视频）
        self._generate_validation_samples(val_save_dir, swanlab_runner)
        
        
        # 4. 记录日志（本地文件 + SwanLab）
        self._log_validation_metrics(val_metrics, epoch, step, val_save_dir)
        if swanlab_runner is not None:
            swanlab_runner.log(val_metrics)
        
        return val_metrics

    def _generate_validation_samples(self, save_dir: str, swanlab_runner=None):
        """生成固定验证样本并保存"""
        cfg = self.validation_config
        torch.manual_seed(cfg["val_seed"])  # 固定种子，确保可复现
        
        # 加载固定输入图（图生视频）
        val_input_image = None
        if cfg["val_input_image_path"] and os.path.exists(cfg["val_input_image_path"]):
            val_input_image = Image.open(cfg["val_input_image_path"]).convert("RGB")
            val_input_image = val_input_image.resize((cfg["val_width"], cfg["val_height"]))
        
        # 对每个验证提示词生成视频
        for idx, prompt in enumerate(cfg["val_prompts"]):
            print(f"[Validation] Generating video for prompt: {prompt}")
            # 调用 pipeline 生成视频（复用 __call__ 方法）
            video = self(
                prompt=prompt,
                negative_prompt="low quality, blurry, distorted",
                input_image=val_input_image,
                height=cfg["val_height"],
                width=cfg["val_width"],
                num_frames=cfg["val_num_frames"],
                num_inference_steps=cfg["val_num_inference_steps"],
                cfg_scale=cfg["val_cfg_scale"],
                seed=cfg["val_seed"] + idx,  # 每个提示词用不同种子
                progress_bar_cmd=lambda x: x  # 禁用验证时的进度条
            )
            
            # 保存视频（假设 video 是 [frames, H, W, 3] 的 numpy 数组）
            video_path = os.path.join(save_dir, f"val_video_{idx}_{prompt[:20].replace(' ', '_')}.mp4")
            self._save_video(video, video_path, fps=8)  # 8 FPS 保存
            print(f"[Validation] Video saved to: {video_path}")
    
            
    def _save_video(self, video: np.ndarray, save_path: str, fps: int = 8):
            """保存视频（video: [frames, H, W, 3] 的 numpy 数组，值在 [0,255]）"""
            import cv2
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            height, width = video.shape[1], video.shape[2]
            out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
            
            for frame in video:
                # 转换 RGB → BGR（cv2 默认格式）
                frame_bgr = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR)
                out.write(frame_bgr)
            
            out.release()

    def denoising_model(self):
        return self.dit
class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}



class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames", "seed", "rand_device", "vace_reference_image"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device, vace_reference_image):
        length = (num_frames - 1) // 4 + 1
        if vace_reference_image is not None:
            f = len(vace_reference_image) if isinstance(vace_reference_image, list) else 1
            length += f
        shape = (1, pipe.vae.model.z_dim, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        if vace_reference_image is not None:
            noise = torch.concat((noise[:, :, -f:], noise[:, :, :-f]), dim=2)
        return {"noise": noise}
    


class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_video", "noise", "tiled", "tile_size", "tile_stride", "vace_reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_video, noise, tiled, tile_size, tile_stride, vace_reference_image):
        if input_video is None:
            return {"latents": noise}
        pipe.load_models_to_device(["vae"])
        #?torch.Size([1, 3, 81, 480, 960])->torch.Size([1, 48, 21, 30, 60])
        input_video = pipe.preprocess_video(input_video)
        input_latents = pipe.vae.encode(input_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        if vace_reference_image is not None:
            if not isinstance(vace_reference_image, list):
                vace_reference_image = [vace_reference_image]
            vace_reference_image = pipe.preprocess_video(vace_reference_image)
            vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
            input_latents = torch.concat([vace_reference_latents, input_latents], dim=2)
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents}



class WanVideoUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={
                "prompt": "prompt",
                "motion_prompt": "motion_prompt",
                "positive": "positive",
            },
            input_params_nega={
                "prompt": "negative_prompt",
                "motion_prompt": "negative_motion_prompt",
                "positive": "positive",
            },
            onload_model_names=("text_encoder",)
        )

    def process(
        self,
        pipe: WanVideoPipeline,
        prompt,
        positive,
        motion_prompt=None,
    ) -> dict:
        pipe.load_models_to_device(self.onload_model_names)
        prompt_emb = pipe.prompter.encode_prompt(prompt, positive=positive, device=pipe.device)
        output = {"context": prompt_emb}
        if motion_prompt is not None:
            output["motion_context"] = pipe.prompter.encode_prompt(
                motion_prompt,
                positive=positive,
                device=pipe.device,
            )
        return output



class WanVideoUnit_Mask_Video(PipelineUnit):
    """
    将第一帧作为mask，适配于T2V模型变成I2V。整个首帧已知
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride","i2v_type"),
            onload_model_names=("image_encoder", "vae")
        )

    def process(self, pipe: WanVideoPipeline, input_image, num_frames, height, width, tiled, tile_size, tile_stride, i2v_type):
        if input_image is None and i2v_type !="origin":
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        # clip_context = pipe.image_encoder.encode_image([image])
        msk = torch.ones(1, num_frames, height//16, width//16, device=pipe.device)
        msk[:, 1:] = 0

        vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//16, width//16)
        msk = msk.transpose(1, 2)[0]
        
        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        # clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        # return {"clip_feature": clip_context, "y": y}
        return {"y": y}

class WanVideoUnit_ImageEmbedder(PipelineUnit):
    """
    Deprecated
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("image_encoder", "vae")
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or pipe.image_encoder is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        clip_context = pipe.image_encoder.encode_image([image])
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            if pipe.dit.has_image_pos_emb:
                clip_context = torch.concat([clip_context, pipe.image_encoder.encode_image([end_image])], dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]
        
        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context, "y": y}



class WanVideoUnit_ImageEmbedderCLIP(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "height", "width"),
            onload_model_names=("image_encoder",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, height, width):
        pipe.dit.require_clip_embedding = True
        if input_image is None or pipe.image_encoder is None or not pipe.dit.require_clip_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        clip_context = pipe.image_encoder.encode_image([image])
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            if pipe.dit.has_image_pos_emb:
                clip_context = torch.concat([clip_context, pipe.image_encoder.encode_image([end_image])], dim=1)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context}
    


class WanVideoUnit_ImageEmbedderVAE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.require_vae_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]
        
        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"y": y}



class WanVideoUnit_ImageEmbedderFused(PipelineUnit):
    """
    Encode input image to latents using VAE. This unit is for Wan-AI/Wan2.2-TI2V-5B.
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "input_mask", "latents", "height", "width", "tiled", "tile_size", "tile_stride", "i2v_type"),
            onload_model_names=("vae",)
        )
    #把：partial ERP图像、visible mask、初始噪声latent组合成Wan能够接受的第0帧条件
    def process(self, pipe: WanVideoPipeline, input_image, input_mask, latents, height, width, tiled, tile_size, tile_stride, i2v_type):
        if input_image is None or not pipe.dit.fuse_vae_embedding_in_latents:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).transpose(0, 1)
        z = pipe.vae.encode([image], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if input_mask is not None:
            mask = np.asarray(
                input_mask.convert("L").resize((width, height), Image.NEAREST),
                dtype=np.float32,
            ) / 255.0
            mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device=pipe.device)#增加batch和channel维
            #缩放到VAE latent空间
            mask = F.interpolate(mask, size=z.shape[-2:], mode="nearest")
            patch_size = tuple(pipe.dit.patch_size[-2:])#DiT不是单独处理每个latent位置，而是每 2×2 latent组成一个token
            patch_coverage = F.avg_pool2d(
                mask,
                kernel_size=patch_size,
                stride=patch_size,
            )
            mask = F.interpolate(
                (patch_coverage >= (1.0 - 1e-6)).float(),
                size=z.shape[-2:],
                mode="nearest",
            ).unsqueeze(2).to(dtype=latents.dtype)
            latents[:, :, 0:1] = latents[:, :, 0:1] * (1.0 - mask) + z * mask#已知区域是图片 latent | 未知区域是噪声
            return {
                "latents": latents,
                "fuse_vae_embedding_in_latents": True,
                "first_frame_latents": z,
                "first_frame_latent_mask": mask,
            }
        if i2v_type == "origin":
            latents[:, :, 0: 1] = z
            return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z}
        else:
            #latents[:, :, 0: 1] = z
            return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z}



class WanVideoUnit_FunControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("control_video", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride", "clip_feature", "y", "latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, control_video, num_frames, height, width, tiled, tile_size, tile_stride, clip_feature, y, latents):
        if control_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        control_video = pipe.preprocess_video(control_video)
        control_latents = pipe.vae.encode(control_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        control_latents = control_latents.to(dtype=pipe.torch_dtype, device=pipe.device)
        y_dim = pipe.dit.in_dim-control_latents.shape[1]-latents.shape[1]
        if clip_feature is None or y is None:
            clip_feature = torch.zeros((1, 257, 1280), dtype=pipe.torch_dtype, device=pipe.device)
            y = torch.zeros((1, y_dim, (num_frames - 1) // 4 + 1, height//8, width//8), dtype=pipe.torch_dtype, device=pipe.device)
        else:
            y = y[:, -y_dim:]
        y = torch.concat([control_latents, y], dim=1)
        return {"clip_feature": clip_feature, "y": y}
    


class WanVideoUnit_FunReference(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("reference_image", "height", "width", "reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, reference_image, height, width):
        if reference_image is None:
            return {}
        pipe.load_models_to_device(["vae"])
        reference_image = reference_image.resize((width, height))
        reference_latents = pipe.preprocess_video([reference_image])
        reference_latents = pipe.vae.encode(reference_latents, device=pipe.device)
        if pipe.image_encoder is None:
            return {"reference_latents": reference_latents}
        clip_feature = pipe.preprocess_image(reference_image)
        clip_feature = pipe.image_encoder.encode_image([clip_feature])
        return {"reference_latents": reference_latents, "clip_feature": clip_feature}


def angle2sin_cos(rad):
    # x: [B,L,2] 角度
    # rad = x * torch.pi / 180
    sin = torch.sin(rad)
    cos = torch.cos(rad)
    return torch.cat([sin, cos], dim=-1)  # [B,L,4]

class WanVideoUnit_UCPECameraControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "traj_txt",),
        )

    def process(self, pipe: WanVideoPipeline, height, width, traj_txt):
        if traj_txt is None:
            return {}

        result = process_traj_file(traj_txt)
        if result is None:
            return {}

        pose = result["pose"]  # [1, T, 3, 4]
        c2w = torch.eye(4, device=pose.device, dtype=pose.dtype)
        c2w = repeat(c2w, "... -> B T ...", B=pose.shape[0], T=pose.shape[1]).clone()
        c2w[..., :3, :4] = pose

        attn = pipe.dit.blocks[0].cam_self_attn
        viewmats = ucpe.viewmats_panorama(
            pose=c2w,
            height=attn.patches_y,
            width=attn.patches_x,
            device=pipe.device,
            dtype=pose.dtype,
        )
        return {"control_camera_dit_input": {"viewmats": viewmats}}


class Action_Extract(PipelineUnit):
    """
    将输入的keyboard信号编码
    """
    def __init__(self):
        super().__init__(
            input_params=("traj_txt","num_frames","height", "width"),
            onload_model_names=("vae",)
        )
    def process(self, pipe, traj_txt,num_frames, height, width):
        if traj_txt is None:
            return {}
        action = process_traj_file(traj_txt)
        # key_board = action["keyboard"][:num_frames] #[81, 6]
        # mouse = action["mouse"][:num_frames] #[81, 2]
        
        # mouse = angle2sin_cos(mouse) #[81, 4]
        # mouse_grouped =  sliding_window_grouping(mouse)#[21, wr, 4]
        # # key_board_grouped = sliding_window_grouping(key_board)#[21, WR, 6]
        # mouse_input = mouse_grouped.flatten(1)#21 cwr
        # mouse_input = mouse_input[:,None,None,:]#21,1,1,cwr
        # shape = (mouse_input.shape[0], height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor, mouse_input.shape[3])
        # mouse_input = mouse_input.expand(shape)
        # mouse_input = mouse_input.unsqueeze(0)#[1,21,30,60,32]
        # mouse_input = mouse_input.permute(0,1,4,2,3)#[1,21,32,30,60]
        # # key_board = key_board_grouped.unsqueeze(0)#[1,21,8,6]
        
        # return {"key_board": key_board, "mouse": mouse_input}
        cam_emb = action["cam_emb"]  # (20, 3)
        z_val = action["z"]          # 标量

        # 扩展z的维度以匹配cam_emb
        if cam_emb.dim() == 2:  # (20, 3)
            # 将标量扩展为 (20, 1)
            z_expanded = z_val.view(1, 1).expand(cam_emb.shape[0], -1)  # (20, 1)
            
            # 在最后一维拼接
            cam_emb_with_z = torch.cat([cam_emb, z_expanded], dim=1)  # (20, 4)
        #return {"cam_emb": cam_emb_with_z}
        return {"cam_emb": cam_emb_with_z}
        

    # def process(self, pipe: WanVideoPipeline, height, width, num_frames, keyboard_control, camera_control_speed, camera_control_origin, latents, input_image, tiled, tile_size, tile_stride):
    #     if camera_control_direction is None:
    #         return {}
    #     pipe.load_models_to_device(self.onload_model_names)
    #     #加入camera control信号
    #     camera_control_plucker_embedding = pipe.dit.control_adapter.process_camera_coordinates(
    #         camera_control_direction, num_frames, height, width, camera_control_speed, camera_control_origin)
        
    #     control_camera_video = camera_control_plucker_embedding[:num_frames].permute([3, 0, 1, 2]).unsqueeze(0)
    #     control_camera_latents = torch.concat(
    #         [
    #             torch.repeat_interleave(control_camera_video[:, :, 0:1], repeats=4, dim=2),
    #             control_camera_video[:, :, 1:]
    #         ], dim=2
    #     ).transpose(1, 2)
    #     b, f, c, h, w = control_camera_latents.shape
    #     control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, 4, c, h, w).transpose(2, 3)
    #     control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, c * 4, h, w).transpose(1, 2)
    #     control_camera_latents_input = control_camera_latents.to(device=pipe.device, dtype=pipe.torch_dtype)
        
    #     input_image = input_image.resize((width, height))
    #     input_latents = pipe.preprocess_video([input_image])
    #     input_latents = pipe.vae.encode(input_latents, device=pipe.device)

    #     return {"keyboard_control": control_camera_latents_input}

class WanVideoUnit_FunCameraControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames", "camera_control_direction", "camera_control_speed", "camera_control_origin", "latents", "input_image", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )


    def process(self, pipe: WanVideoPipeline, height, width, num_frames, camera_control_direction, camera_control_speed, camera_control_origin, latents, input_image, tiled, tile_size, tile_stride):
        if camera_control_direction is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        #加入camera control信号
        camera_control_plucker_embedding = pipe.dit.control_adapter.process_camera_coordinates(
            camera_control_direction, num_frames, height, width, camera_control_speed, camera_control_origin)
        
        control_camera_video = camera_control_plucker_embedding[:num_frames].permute([3, 0, 1, 2]).unsqueeze(0)
        control_camera_latents = torch.concat(
            [
                torch.repeat_interleave(control_camera_video[:, :, 0:1], repeats=4, dim=2),
                control_camera_video[:, :, 1:]
            ], dim=2
        ).transpose(1, 2)
        b, f, c, h, w = control_camera_latents.shape
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, 4, c, h, w).transpose(2, 3)
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, c * 4, h, w).transpose(1, 2)
        control_camera_latents_input = control_camera_latents.to(device=pipe.device, dtype=pipe.torch_dtype)
        
        input_image = input_image.resize((width, height))
        input_latents = pipe.preprocess_video([input_image])
        input_latents = pipe.vae.encode(input_latents, device=pipe.device)
        y = torch.zeros_like(latents).to(pipe.device)
        y[:, :, :1] = input_latents
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)

        if y.shape[1] != pipe.dit.in_dim - latents.shape[1]:
            image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)
            y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
            msk[:, 1:] = 0
            msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
            msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
            msk = msk.transpose(1, 2)[0]
            y = torch.cat([msk,y])
            y = y.unsqueeze(0)
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"control_camera_latents_input": control_camera_latents_input, "y": y}



class WanVideoUnit_SpeedControl(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("motion_bucket_id",))

    def process(self, pipe: WanVideoPipeline, motion_bucket_id):
        if motion_bucket_id is None:
            return {}
        motion_bucket_id = torch.Tensor((motion_bucket_id,)).to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"motion_bucket_id": motion_bucket_id}



class WanVideoUnit_VACE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("vace_video", "vace_video_mask", "vace_reference_image", "vace_scale", "height", "width", "num_frames", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(
        self,
        pipe: WanVideoPipeline,
        vace_video, vace_video_mask, vace_reference_image, vace_scale,
        height, width, num_frames,
        tiled, tile_size, tile_stride
    ):
        if vace_video is not None or vace_video_mask is not None or vace_reference_image is not None:
            pipe.load_models_to_device(["vae"])
            if vace_video is None:
                vace_video = torch.zeros((1, 3, num_frames, height, width), dtype=pipe.torch_dtype, device=pipe.device)
            else:
                vace_video = pipe.preprocess_video(vace_video)
            
            if vace_video_mask is None:
                vace_video_mask = torch.ones_like(vace_video)
            else:
                vace_video_mask = pipe.preprocess_video(vace_video_mask, min_value=0, max_value=1)
            
            inactive = vace_video * (1 - vace_video_mask) + 0 * vace_video_mask
            reactive = vace_video * vace_video_mask + 0 * (1 - vace_video_mask)
            inactive = pipe.vae.encode(inactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            reactive = pipe.vae.encode(reactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            vace_video_latents = torch.concat((inactive, reactive), dim=1)
            
            vace_mask_latents = rearrange(vace_video_mask[0,0], "T (H P) (W Q) -> 1 (P Q) T H W", P=8, Q=8)
            vace_mask_latents = torch.nn.functional.interpolate(vace_mask_latents, size=((vace_mask_latents.shape[2] + 3) // 4, vace_mask_latents.shape[3], vace_mask_latents.shape[4]), mode='nearest-exact')
            
            if vace_reference_image is None:
                pass
            else:
                if not isinstance(vace_reference_image,list):
                    vace_reference_image = [vace_reference_image]

                vace_reference_image = pipe.preprocess_video(vace_reference_image)

                bs, c, f, h, w = vace_reference_image.shape
                new_vace_ref_images = []
                for j in range(f):
                    new_vace_ref_images.append(vace_reference_image[0, :, j:j+1])
                vace_reference_image = new_vace_ref_images
                
                vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
                vace_reference_latents = torch.concat((vace_reference_latents, torch.zeros_like(vace_reference_latents)), dim=1)
                vace_reference_latents = [u.unsqueeze(0) for u in vace_reference_latents]

                vace_video_latents = torch.concat((*vace_reference_latents, vace_video_latents), dim=2)
                vace_mask_latents = torch.concat((torch.zeros_like(vace_mask_latents[:, :, :f]), vace_mask_latents), dim=2)
            
            vace_context = torch.concat((vace_video_latents, vace_mask_latents), dim=1)
            return {"vace_context": vace_context, "vace_scale": vace_scale}
        else:
            return {"vace_context": None, "vace_scale": vace_scale}

class WanVideoUnit_VAP(PipelineUnit):
    def __init__(self):
        super().__init__(
            take_over=True,
            onload_model_names=("text_encoder", "vae", "image_encoder")
        )

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("vap_video") is None:
            return inputs_shared, inputs_posi, inputs_nega
        else:
            # 1. encode vap prompt
            pipe.load_models_to_device(["text_encoder"])
            vap_prompt, negative_vap_prompt = inputs_posi.get("vap_prompt", ""), inputs_nega.get("negative_vap_prompt", "")
            vap_prompt_emb = pipe.prompter.encode_prompt(vap_prompt, positive=inputs_posi.get('positive',None), device=pipe.device)
            negative_vap_prompt_emb = pipe.prompter.encode_prompt(negative_vap_prompt, positive=inputs_nega.get('positive',None), device=pipe.device)
            inputs_posi.update({"context_vap":vap_prompt_emb})
            inputs_nega.update({"context_vap":negative_vap_prompt_emb})
            # 2. prepare vap image clip embedding
            pipe.load_models_to_device(["vae", "image_encoder"])
            vap_video, end_image = inputs_shared.get("vap_video"), inputs_shared.get("end_image")

            num_frames, height, width, mot_num = inputs_shared.get("num_frames"),inputs_shared.get("height"), inputs_shared.get("width"), inputs_shared.get("mot_num",1)
            
            image_vap = pipe.preprocess_image(vap_video[0].resize((width, height))).to(pipe.device)

            vap_clip_context = pipe.image_encoder.encode_image([image_vap])
            if end_image is not None:
                vap_end_image = pipe.preprocess_image(vap_video[-1].resize((width, height))).to(pipe.device)
                if pipe.dit.has_image_pos_emb:
                    vap_clip_context = torch.concat([vap_clip_context, pipe.image_encoder.encode_image([vap_end_image])], dim=1)
            vap_clip_context = vap_clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
            inputs_shared.update({"vap_clip_feature":vap_clip_context})

            # 3. prepare vap latents            
            msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
            msk[:, 1:] = 0
            if end_image is not None:
                msk[:, -1:] = 1
                last_image_vap = pipe.preprocess_image(vap_video[-1].resize((width, height))).to(pipe.device)
                vae_input = torch.concat([image_vap.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image_vap.device), last_image_vap.transpose(0,1)],dim=1)
            else:
                vae_input = torch.concat([image_vap.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image_vap.device)], dim=1)
            
            msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
            msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
            msk = msk.transpose(1, 2)[0]

            tiled,tile_size,tile_stride = inputs_shared.get("tiled"), inputs_shared.get("tile_size"), inputs_shared.get("tile_stride")

            y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            y = torch.concat([msk, y])
            y = y.unsqueeze(0)
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)

            vap_video = pipe.preprocess_video(vap_video)
            vap_latent = pipe.vae.encode(vap_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)

            vap_latent = torch.concat([vap_latent,y], dim=1).to(dtype=pipe.torch_dtype, device=pipe.device)
            inputs_shared.update({"vap_hidden_state":vap_latent})
            pipe.load_models_to_device([])

            return inputs_shared, inputs_posi, inputs_nega



class WanVideoUnit_UnifiedSequenceParallel(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=())

    def process(self, pipe: WanVideoPipeline):
        if hasattr(pipe, "use_unified_sequence_parallel"):
            if pipe.use_unified_sequence_parallel:
                return {"use_unified_sequence_parallel": True}
        return {}



class WanVideoUnit_TeaCache(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
            input_params_nega={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
        )

    def process(self, pipe: WanVideoPipeline, num_inference_steps, tea_cache_l1_thresh, tea_cache_model_id):
        if tea_cache_l1_thresh is None:
            return {}
        return {"tea_cache": TeaCache(num_inference_steps, rel_l1_thresh=tea_cache_l1_thresh, model_id=tea_cache_model_id)}



class WanVideoUnit_CfgMerger(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)
        # Original list retained conceptually; motion_context is an independent
        # CFG tensor and must never be concatenated with static context tokens.
        self.concat_tensor_names = [
            "context",
            "motion_context",
            "clip_feature",
            "y",
            "reference_latents",
        ]

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if not inputs_shared["cfg_merge"]:
            return inputs_shared, inputs_posi, inputs_nega
        for name in self.concat_tensor_names:
            tensor_posi = inputs_posi.get(name)
            tensor_nega = inputs_nega.get(name)
            tensor_shared = inputs_shared.get(name)
            if tensor_posi is not None and tensor_nega is not None:
                inputs_shared[name] = torch.concat((tensor_posi, tensor_nega), dim=0)
            elif tensor_shared is not None:
                inputs_shared[name] = torch.concat((tensor_shared, tensor_shared), dim=0)
        inputs_posi.clear()
        inputs_nega.clear()
        return inputs_shared, inputs_posi, inputs_nega


class WanVideoUnit_S2V(PipelineUnit):
    def __init__(self):
        super().__init__(
            take_over=True,
            onload_model_names=("audio_encoder", "vae",)
        )

    def process_audio(self, pipe: WanVideoPipeline, input_audio, audio_sample_rate, num_frames, fps=16, audio_embeds=None, return_all=False):
        if audio_embeds is not None:
            return {"audio_embeds": audio_embeds}
        pipe.load_models_to_device(["audio_encoder"])
        audio_embeds = pipe.audio_encoder.get_audio_feats_per_inference(input_audio, audio_sample_rate, pipe.audio_processor, fps=fps, batch_frames=num_frames-1, dtype=pipe.torch_dtype, device=pipe.device)
        if return_all:
            return audio_embeds
        else:
            return {"audio_embeds": audio_embeds[0]}

    def process_motion_latents(self, pipe: WanVideoPipeline, height, width, tiled, tile_size, tile_stride, motion_video=None):
        pipe.load_models_to_device(["vae"])
        motion_frames = 73
        kwargs = {}
        if motion_video is not None and len(motion_video) > 0:
            assert len(motion_video) == motion_frames, f"motion video must have {motion_frames} frames, but got {len(motion_video)}"
            motion_latents = pipe.preprocess_video(motion_video)
            kwargs["drop_motion_frames"] = False
        else:
            motion_latents = torch.zeros([1, 3, motion_frames, height, width], dtype=pipe.torch_dtype, device=pipe.device)
            kwargs["drop_motion_frames"] = True
        motion_latents = pipe.vae.encode(motion_latents, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        kwargs.update({"motion_latents": motion_latents})
        return kwargs

    def process_pose_cond(self, pipe: WanVideoPipeline, s2v_pose_video, num_frames, height, width, tiled, tile_size, tile_stride, s2v_pose_latents=None, num_repeats=1, return_all=False):
        if s2v_pose_latents is not None:
            return {"s2v_pose_latents": s2v_pose_latents}
        if s2v_pose_video is None:
            return {"s2v_pose_latents": None}
        pipe.load_models_to_device(["vae"])
        infer_frames = num_frames - 1
        input_video = pipe.preprocess_video(s2v_pose_video)[:, :, :infer_frames * num_repeats]
        # pad if not enough frames
        padding_frames = infer_frames * num_repeats - input_video.shape[2]
        input_video = torch.cat([input_video, -torch.ones(1, 3, padding_frames, height, width, device=input_video.device, dtype=input_video.dtype)], dim=2)
        input_videos = input_video.chunk(num_repeats, dim=2)
        pose_conds = []
        for r in range(num_repeats):
            cond = input_videos[r]
            cond = torch.cat([cond[:, :, 0:1].repeat(1, 1, 1, 1, 1), cond], dim=2)
            cond_latents = pipe.vae.encode(cond, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            pose_conds.append(cond_latents[:,:,1:])
        if return_all:
            return pose_conds
        else:
            return {"s2v_pose_latents": pose_conds[0]}

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if (inputs_shared.get("input_audio") is None and inputs_shared.get("audio_embeds") is None) or pipe.audio_encoder is None or pipe.audio_processor is None:
            return inputs_shared, inputs_posi, inputs_nega
        num_frames, height, width, tiled, tile_size, tile_stride = inputs_shared.get("num_frames"), inputs_shared.get("height"), inputs_shared.get("width"), inputs_shared.get("tiled"), inputs_shared.get("tile_size"), inputs_shared.get("tile_stride")
        input_audio, audio_embeds, audio_sample_rate = inputs_shared.pop("input_audio", None), inputs_shared.pop("audio_embeds", None), inputs_shared.get("audio_sample_rate", 16000)
        s2v_pose_video, s2v_pose_latents, motion_video = inputs_shared.pop("s2v_pose_video", None), inputs_shared.pop("s2v_pose_latents", None), inputs_shared.pop("motion_video", None)

        audio_input_positive = self.process_audio(pipe, input_audio, audio_sample_rate, num_frames, audio_embeds=audio_embeds)
        inputs_posi.update(audio_input_positive)
        inputs_nega.update({"audio_embeds": 0.0 * audio_input_positive["audio_embeds"]})

        inputs_shared.update(self.process_motion_latents(pipe, height, width, tiled, tile_size, tile_stride, motion_video))
        inputs_shared.update(self.process_pose_cond(pipe, s2v_pose_video, num_frames, height, width, tiled, tile_size, tile_stride, s2v_pose_latents=s2v_pose_latents))
        return inputs_shared, inputs_posi, inputs_nega

    @staticmethod
    def pre_calculate_audio_pose(pipe: WanVideoPipeline, input_audio=None, audio_sample_rate=16000, s2v_pose_video=None, num_frames=81, height=448, width=832, fps=16, tiled=True, tile_size=(30, 52), tile_stride=(15, 26)):
        assert pipe.audio_encoder is not None and pipe.audio_processor is not None, "Please load audio encoder and audio processor first."
        shapes = WanVideoUnit_ShapeChecker().process(pipe, height, width, num_frames)
        height, width, num_frames = shapes["height"], shapes["width"], shapes["num_frames"]
        unit = WanVideoUnit_S2V()
        audio_embeds = unit.process_audio(pipe, input_audio, audio_sample_rate, num_frames, fps, return_all=True)
        pose_latents = unit.process_pose_cond(pipe, s2v_pose_video, num_frames, height, width, num_repeats=len(audio_embeds), return_all=True, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        pose_latents = None if s2v_pose_video is None else pose_latents
        return audio_embeds, pose_latents, len(audio_embeds)


class WanVideoPostUnit_S2V(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("latents", "motion_latents", "drop_motion_frames"))

    def process(self, pipe: WanVideoPipeline, latents, motion_latents, drop_motion_frames):
        if pipe.audio_encoder is None or motion_latents is None or drop_motion_frames:
            return {}
        latents = torch.cat([motion_latents, latents[:,:,1:]], dim=2)
        return {"latents": latents}


class WanVideoPostUnit_AnimateVideoSplit(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("input_video", "animate_pose_video", "animate_face_video", "animate_inpaint_video", "animate_mask_video"))

    def process(self, pipe: WanVideoPipeline, input_video, animate_pose_video, animate_face_video, animate_inpaint_video, animate_mask_video):
        if input_video is None:
            return {}
        if animate_pose_video is not None:
            animate_pose_video = animate_pose_video[:len(input_video) - 4]
        if animate_face_video is not None:
            animate_face_video = animate_face_video[:len(input_video) - 4]
        if animate_inpaint_video is not None:
            animate_inpaint_video = animate_inpaint_video[:len(input_video) - 4]
        if animate_mask_video is not None:
            animate_mask_video = animate_mask_video[:len(input_video) - 4]
        return {"animate_pose_video": animate_pose_video, "animate_face_video": animate_face_video, "animate_inpaint_video": animate_inpaint_video, "animate_mask_video": animate_mask_video}


class WanVideoPostUnit_AnimatePoseLatents(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("animate_pose_video", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, animate_pose_video, tiled, tile_size, tile_stride):
        if animate_pose_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        animate_pose_video = pipe.preprocess_video(animate_pose_video)
        pose_latents = pipe.vae.encode(animate_pose_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"pose_latents": pose_latents}


class WanVideoPostUnit_AnimateFacePixelValues(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("animate_face_video", None) is None:
            return inputs_shared, inputs_posi, inputs_nega
        inputs_posi["face_pixel_values"] = pipe.preprocess_video(inputs_shared["animate_face_video"])
        inputs_nega["face_pixel_values"] = torch.zeros_like(inputs_posi["face_pixel_values"]) - 1
        return inputs_shared, inputs_posi, inputs_nega


class WanVideoPostUnit_AnimateInpaint(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("animate_inpaint_video", "animate_mask_video", "input_image", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )
        
    def get_i2v_mask(self, lat_t, lat_h, lat_w, mask_len=1, mask_pixel_values=None, device="cuda"):
        if mask_pixel_values is None:
            msk = torch.zeros(1, (lat_t-1) * 4 + 1, lat_h, lat_w, device=device)
        else:
            msk = mask_pixel_values.clone()
        msk[:, :mask_len] = 1
        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]
        return msk

    def process(self, pipe: WanVideoPipeline, animate_inpaint_video, animate_mask_video, input_image, tiled, tile_size, tile_stride):
        if animate_inpaint_video is None or animate_mask_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)

        bg_pixel_values = pipe.preprocess_video(animate_inpaint_video)
        y_reft = pipe.vae.encode(bg_pixel_values, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0].to(dtype=pipe.torch_dtype, device=pipe.device)
        _, lat_t, lat_h, lat_w = y_reft.shape
        
        ref_pixel_values = pipe.preprocess_video([input_image])
        ref_latents = pipe.vae.encode(ref_pixel_values, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        mask_ref = self.get_i2v_mask(1, lat_h, lat_w, 1, device=pipe.device)
        y_ref = torch.concat([mask_ref, ref_latents[0]]).to(dtype=torch.bfloat16, device=pipe.device)
        
        mask_pixel_values = 1 - pipe.preprocess_video(animate_mask_video, max_value=1, min_value=0)
        mask_pixel_values = rearrange(mask_pixel_values, "b c t h w -> (b t) c h w")
        mask_pixel_values = torch.nn.functional.interpolate(mask_pixel_values, size=(lat_h, lat_w), mode='nearest')
        mask_pixel_values = rearrange(mask_pixel_values, "(b t) c h w -> b t c h w", b=1)[:,:,0]
        msk_reft = self.get_i2v_mask(lat_t, lat_h, lat_w, 0, mask_pixel_values=mask_pixel_values, device=pipe.device)
        
        y_reft = torch.concat([msk_reft, y_reft]).to(dtype=torch.bfloat16, device=pipe.device)
        y = torch.concat([y_ref, y_reft], dim=1).unsqueeze(0)
        return {"y": y}


class WanVideoUnit_LongCatVideo(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("longcat_video",),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, longcat_video):
        if longcat_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        longcat_video = pipe.preprocess_video(longcat_video)
        longcat_latents = pipe.vae.encode(longcat_video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"longcat_latents": longcat_latents}


class TeaCache:
    def __init__(self, num_inference_steps, rel_l1_thresh, model_id):
        self.num_inference_steps = num_inference_steps
        self.step = 0
        self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = None
        self.rel_l1_thresh = rel_l1_thresh
        self.previous_residual = None
        self.previous_hidden_states = None
        
        self.coefficients_dict = {
            "Wan2.1-T2V-1.3B": [-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02],
            "Wan2.1-T2V-14B": [-3.03318725e+05, 4.90537029e+04, -2.65530556e+03, 5.87365115e+01, -3.15583525e-01],
            "Wan2.1-I2V-14B-480P": [2.57151496e+05, -3.54229917e+04,  1.40286849e+03, -1.35890334e+01, 1.32517977e-01],
            "Wan2.1-I2V-14B-720P": [ 8.10705460e+03,  2.13393892e+03, -3.72934672e+02,  1.66203073e+01, -4.17769401e-02],
        }
        if model_id not in self.coefficients_dict:
            supported_model_ids = ", ".join([i for i in self.coefficients_dict])
            raise ValueError(f"{model_id} is not a supported TeaCache model id. Please choose a valid model id in ({supported_model_ids}).")
        self.coefficients = self.coefficients_dict[model_id]

    def check(self, dit: WanModel, x, t_mod):
        modulated_inp = t_mod.clone()
        if self.step == 0 or self.step == self.num_inference_steps - 1:
            should_calc = True
            self.accumulated_rel_l1_distance = 0
        else:
            coefficients = self.coefficients
            rescale_func = np.poly1d(coefficients)
            self.accumulated_rel_l1_distance += rescale_func(((modulated_inp-self.previous_modulated_input).abs().mean() / self.previous_modulated_input.abs().mean()).cpu().item())
            if self.accumulated_rel_l1_distance < self.rel_l1_thresh:
                should_calc = False
            else:
                should_calc = True
                self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = modulated_inp
        self.step += 1
        if self.step == self.num_inference_steps:
            self.step = 0
        if should_calc:
            self.previous_hidden_states = x.clone()
        return not should_calc

    def store(self, hidden_states):
        self.previous_residual = hidden_states - self.previous_hidden_states
        self.previous_hidden_states = None

    def update(self, hidden_states):
        hidden_states = hidden_states + self.previous_residual
        return hidden_states



class TemporalTiler_BCTHW:
    def __init__(self):
        pass

    def build_1d_mask(self, length, left_bound, right_bound, border_width):
        x = torch.ones((length,))
        if border_width == 0:
            return x
        
        shift = 0.5
        if not left_bound:
            x[:border_width] = (torch.arange(border_width) + shift) / border_width
        if not right_bound:
            x[-border_width:] = torch.flip((torch.arange(border_width) + shift) / border_width, dims=(0,))
        return x

    def build_mask(self, data, is_bound, border_width):
        _, _, T, _, _ = data.shape
        t = self.build_1d_mask(T, is_bound[0], is_bound[1], border_width[0])
        mask = repeat(t, "T -> 1 1 T 1 1")
        return mask
    
    def run(self, model_fn, sliding_window_size, sliding_window_stride, computation_device, computation_dtype, model_kwargs, tensor_names, batch_size=None):
        tensor_names = [tensor_name for tensor_name in tensor_names if model_kwargs.get(tensor_name) is not None]
        tensor_dict = {tensor_name: model_kwargs[tensor_name] for tensor_name in tensor_names}
        B, C, T, H, W = tensor_dict[tensor_names[0]].shape
        if batch_size is not None:
            B *= batch_size
        data_device, data_dtype = tensor_dict[tensor_names[0]].device, tensor_dict[tensor_names[0]].dtype
        value = torch.zeros((B, C, T, H, W), device=data_device, dtype=data_dtype)
        weight = torch.zeros((1, 1, T, 1, 1), device=data_device, dtype=data_dtype)
        for t in range(0, T, sliding_window_stride):
            if t - sliding_window_stride >= 0 and t - sliding_window_stride + sliding_window_size >= T:
                continue
            t_ = min(t + sliding_window_size, T)
            model_kwargs.update({
                tensor_name: tensor_dict[tensor_name][:, :, t: t_:, :].to(device=computation_device, dtype=computation_dtype) \
                    for tensor_name in tensor_names
            })
            model_output = model_fn(**model_kwargs).to(device=data_device, dtype=data_dtype)
            mask = self.build_mask(
                model_output,
                is_bound=(t == 0, t_ == T),
                border_width=(sliding_window_size - sliding_window_stride,)
            ).to(device=data_device, dtype=data_dtype)
            value[:, :, t: t_, :, :] += model_output * mask
            weight[:, :, t: t_, :, :] += mask
        value /= weight
        model_kwargs.update(tensor_dict)
        return value



def model_fn_wan_video(
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None,
    vace: VaceWanModel = None,
    vap: MotWanModel = None,
    animate_adapter: WanAnimateAdapter = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    motion_context: Optional[torch.Tensor] = None,
    motion_scale: float = 1.0,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    reference_latents = None,
    vace_context = None,
    vace_scale = 1.0,
    audio_embeds: Optional[torch.Tensor] = None,
    motion_latents: Optional[torch.Tensor] = None,
    s2v_pose_latents: Optional[torch.Tensor] = None,
    vap_hidden_state = None,
    vap_clip_feature = None,
    context_vap = None,
    drop_motion_frames: bool = True,
    tea_cache: TeaCache = None,
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None,
    pose_latents=None,
    face_pixel_values=None,
    longcat_latents=None,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None,
    mouse_latents_input = None,#?鼠标点击输入
    keyboard_latents_input = None,#?键盘点击输入
    fuse_vae_embedding_in_latents: bool = False,
    first_frame_latent_mask: Optional[torch.Tensor] = None,
    **kwargs,
):
    if sliding_window_size is not None and sliding_window_stride is not None:
        model_kwargs = dict(
            dit=dit,
            motion_controller=motion_controller,
            vace=vace,
            latents=latents,
            timestep=timestep,
            context=context,
            motion_context=motion_context,
            motion_scale=motion_scale,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            vace_context=vace_context,
            vace_scale=vace_scale,
            tea_cache=tea_cache,
            use_unified_sequence_parallel=use_unified_sequence_parallel,
            motion_bucket_id=motion_bucket_id,
        )
        return TemporalTiler_BCTHW().run(
            model_fn_wan_video,
            sliding_window_size, sliding_window_stride,
            latents.device, latents.dtype,
            model_kwargs=model_kwargs,
            tensor_names=["latents", "y"],
            batch_size=2 if cfg_merge else 1
        )

    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)

    # Timestep
    #fuse_vae_embedding_in_latents = False
    if dit.seperated_timestep and fuse_vae_embedding_in_latents: #?wan 2.2 TIV 5B的差异
        tokens_per_frame = latents.shape[3] * latents.shape[4] // 4
        if first_frame_latent_mask is None:
            first_frame_timestep = torch.zeros(
                tokens_per_frame,
                dtype=latents.dtype,
                device=latents.device,
            )
        else:
            patch_mask = F.avg_pool2d(
                first_frame_latent_mask[0, :, 0].float(),
                kernel_size=dit.patch_size[1:],
                stride=dit.patch_size[1:],
            )
            patch_mask = (patch_mask >= 0.5).to(dtype=latents.dtype).flatten()
            first_frame_timestep = (1.0 - patch_mask) * timestep.reshape(-1)[0]
        later_timesteps = torch.ones(
            (latents.shape[2] - 1) * tokens_per_frame,
            dtype=latents.dtype,
            device=latents.device,
        ) * timestep.reshape(-1)[0]
        timestep = torch.cat([first_frame_timestep, later_timesteps])
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in t_chunks]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    
   
    context = dit.text_embedding(context)
    # Keep motion_context in the frozen UMT5 feature space.  Motion OMM owns a
    # separate, fully trainable text/temporal encoder and must not reuse Wan's
    # frozen static-text projection.

    x = latents #?特征维度为([1, 48, 21, 30, 60])
    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    # Image Embedding
    y=None
    if y is not None and dit.require_vae_embedding:
        x = torch.cat([x, y], dim=1)
    if clip_feature is not None and dit.require_clip_embedding:
        clip_embdding = dit.img_emb(clip_feature)
        context = torch.cat([clip_embdding, context], dim=1)
    
    #?添加action
    mouse=None
    key_board = None
    cam_emb = None
    if "mouse" in kwargs and kwargs["mouse"]!={}:
        mouse = kwargs["mouse"]
    if "key_board" in kwargs and kwargs["key_board"]!={}:
        key_board = kwargs["key_board"]
    if "control_camera_dit_input" in kwargs and kwargs["control_camera_dit_input"]!={}:
        cam_emb = kwargs["control_camera_dit_input"]
        
        
    # Camera control + patchify. WanModel.patchify returns flattened visual
    # tokens together with the latent patch grid.
    x, (f, h, w) = dit.patchify(x, control_camera_latents_input)

    motion_tokens = None
    motion_context_mask = None
    motion_omm_active = (
        motion_context is not None
        and hasattr(dit, "motion_condition_encoder")
        and float(motion_scale) != 0.0
    )
    if motion_omm_active:
        if motion_context.shape[0] != x.shape[0]:
            if x.shape[0] % motion_context.shape[0] != 0:
                raise ValueError(
                    "Motion-context batch does not divide the visual batch: "
                    f"{motion_context.shape[0]} vs {x.shape[0]}."
                )
            motion_context = torch.cat(
                [motion_context] * (x.shape[0] // motion_context.shape[0]),
                dim=0,
            )
        motion_tokens, motion_context_mask = dit.motion_condition_encoder(
            motion_context,
            num_latent_frames=f,
        )
     
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device) #?频率位置编码

    
    
    # blocks
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in chunks]
            x = chunks[get_sequence_parallel_rank()]
    tea_cache_update=False
    if tea_cache_update:
        x = tea_cache.update(x)
    else:
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward
        
        def create_custom_forward_vap(block, vap):
            def custom_forward(*inputs):
                return vap(block, *inputs)
            return custom_forward

        def create_custom_forward_omm(module, num_latent_frames):
            def custom_forward(hidden_states, control_tokens, control_mask):
                return module(
                    hidden_states,
                    control_tokens,
                    control_mask,
                    num_latent_frames,
                )
            return custom_forward
        
        for block_id, block in enumerate(dit.blocks):
            # Block
            if vap is not None and block_id in vap.mot_layers_mapping:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x, x_vap = torch.utils.checkpoint.checkpoint(
                            create_custom_forward_vap(block, vap),
                            x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id,
                            use_reentrant=False,
                        )
                elif use_gradient_checkpointing:
                    x, x_vap = torch.utils.checkpoint.checkpoint(
                        create_custom_forward_vap(block, vap),
                        x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id,
                        use_reentrant=False,
                    )
                else:
                    x, x_vap = vap(block, x, context, t_mod, freqs, x_vap, context_vap, t_mod_vap, freqs_vap, block_id)
            else:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x, cam_emb, context, t_mod, freqs,
                            use_reentrant=False,
                        )
                elif use_gradient_checkpointing:
                    x = torch.utils.checkpoint.checkpoint( #?实现对文本的融合
                        create_custom_forward(block),
                        x, cam_emb, context, t_mod, freqs,
                        use_reentrant=False,
                    )


                else:
                    #x = block(x, context, t_mod, freqs,mouse,key_board)
                     x = block(
                         x, cam_emb, context, t_mod, freqs,
                     )

            # SymphoMotion-style OMM is a new residual layer after the entire
            # frozen DiT block. motion_scale=0 bypasses both its encoder and
            # residual, which is also the frozen-teacher path during training.
            if (
                motion_omm_active
                and hasattr(block, "motion_perceiver_cross_attn")
            ):
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        motion_out = torch.utils.checkpoint.checkpoint(
                            create_custom_forward_omm(
                                block.motion_perceiver_cross_attn,
                                f,
                            ),
                            x,
                            motion_tokens,
                            motion_context_mask,
                            use_reentrant=False,
                        )
                elif use_gradient_checkpointing:
                    motion_out = torch.utils.checkpoint.checkpoint(
                        create_custom_forward_omm(
                            block.motion_perceiver_cross_attn,
                            f,
                        ),
                        x,
                        motion_tokens,
                        motion_context_mask,
                        use_reentrant=False,
                    )
                else:
                    motion_out = block.motion_perceiver_cross_attn(
                        x,
                        motion_tokens,
                        motion_context_mask,
                        f,
                    )
                x = x + float(motion_scale) * motion_out
            
            # VACE
            if vace_context is not None and block_id in vace.vace_layers_mapping:
                current_vace_hint = vace_hints[vace.vace_layers_mapping[block_id]]
                if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
                    current_vace_hint = torch.chunk(current_vace_hint, get_sequence_parallel_world_size(), dim=1)[get_sequence_parallel_rank()]
                    current_vace_hint = torch.nn.functional.pad(current_vace_hint, (0, 0, 0, chunks[0].shape[1] - current_vace_hint.shape[1]), value=0)
                x = x + current_vace_hint * vace_scale
            
            # Animate
            if pose_latents is not None and face_pixel_values is not None:
                x = animate_adapter.after_transformer_block(block_id, x, motion_vec)
        if tea_cache is not None:
            tea_cache.store(x)
            
    x = dit.head(x, t)
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
            x = x[:, :-pad_shape] if pad_shape > 0 else x
    # Remove reference latents
    if reference_latents is not None:
        x = x[:, reference_latents.shape[1]:]
        f -= 1
    x = dit.unpatchify(x, (f, h, w))
    return x


def model_fn_longcat_video(
    dit: LongCatVideoTransformer3DModel,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    longcat_latents: torch.Tensor = None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
):
    if longcat_latents is not None:
        latents[:, :, :longcat_latents.shape[2]] = longcat_latents
        num_cond_latents = longcat_latents.shape[2]
    else:
        num_cond_latents = 0
    context = context.unsqueeze(0)
    encoder_attention_mask = torch.any(context != 0, dim=-1)[:, 0].to(torch.int64)
    output = dit(
        latents,
        timestep,
        context,
        encoder_attention_mask,
        num_cond_latents=num_cond_latents,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
    )
    output = -output
    output = output.to(latents.dtype)
    return output


def model_fn_wans2v(
    dit,
    latents,
    timestep,
    context,
    audio_embeds,
    motion_latents,
    s2v_pose_latents,
    drop_motion_frames=True,
    use_gradient_checkpointing_offload=False,
    use_gradient_checkpointing=False,
    use_unified_sequence_parallel=False,
):
    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)
    origin_ref_latents = latents[:, :, 0:1]
    x = latents[:, :, 1:]

    # context embedding
    context = dit.text_embedding(context)

    # audio encode
    audio_emb_global, merged_audio_emb = dit.cal_audio_emb(audio_embeds)

    # x and s2v_pose_latents
    s2v_pose_latents = torch.zeros_like(x) if s2v_pose_latents is None else s2v_pose_latents
    x, (f, h, w) = dit.patchify(dit.patch_embedding(x) + dit.cond_encoder(s2v_pose_latents))
    seq_len_x = seq_len_x_global = x.shape[1] # global used for unified sequence parallel

    # reference image
    ref_latents, (rf, rh, rw) = dit.patchify(dit.patch_embedding(origin_ref_latents))
    grid_sizes = dit.get_grid_sizes((f, h, w), (rf, rh, rw))
    x = torch.cat([x, ref_latents], dim=1)
    # mask
    mask = torch.cat([torch.zeros([1, seq_len_x]), torch.ones([1, ref_latents.shape[1]])], dim=1).to(torch.long).to(x.device)
    # freqs
    pre_compute_freqs = rope_precompute(x.detach().view(1, x.size(1), dit.num_heads, dit.dim // dit.num_heads), grid_sizes, dit.freqs, start=None)
    # motion
    x, pre_compute_freqs, mask = dit.inject_motion(x, pre_compute_freqs, mask, motion_latents, drop_motion_frames=drop_motion_frames, add_last_motion=2)

    x = x + dit.trainable_cond_mask(mask).to(x.dtype)

    # tmod
    timestep = torch.cat([timestep, torch.zeros([1], dtype=timestep.dtype, device=timestep.device)])
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim)).unsqueeze(2).transpose(0, 2)

    if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
        world_size, sp_rank = get_sequence_parallel_world_size(), get_sequence_parallel_rank()
        assert x.shape[1] % world_size == 0, f"the dimension after chunk must be divisible by world size, but got {x.shape[1]} and {get_sequence_parallel_world_size()}"
        x = torch.chunk(x, world_size, dim=1)[sp_rank]
        seg_idxs = [0] + list(torch.cumsum(torch.tensor([x.shape[1]] * world_size), dim=0).cpu().numpy())
        seq_len_x_list = [min(max(0, seq_len_x - seg_idxs[i]), x.shape[1]) for i in range(len(seg_idxs)-1)]
        seq_len_x = seq_len_x_list[sp_rank]

    def create_custom_forward(module):
        def custom_forward(*inputs):
            return module(*inputs)
        return custom_forward

    for block_id, block in enumerate(dit.blocks):
        if use_gradient_checkpointing_offload:
            with torch.autograd.graph.save_on_cpu():
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, context, t_mod, seq_len_x, pre_compute_freqs[0],
                    use_reentrant=False,
                )
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(lambda x: dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb, seq_len_x)),
                    x,
                    use_reentrant=False,
                )
        elif use_gradient_checkpointing:
            x = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                x, context, t_mod, seq_len_x, pre_compute_freqs[0],
                use_reentrant=False,
            )
            x = torch.utils.checkpoint.checkpoint(
                create_custom_forward(lambda x: dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb, seq_len_x)),
                x,
                use_reentrant=False,
            )
        else:
            x = block(x, context, t_mod, seq_len_x, pre_compute_freqs[0])
            x = dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb, seq_len_x_global, use_unified_sequence_parallel)

    if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
        x = get_sp_group().all_gather(x, dim=1)

    x = x[:, :seq_len_x_global]
    x = dit.head(x, t[:-1])
    x = dit.unpatchify(x, (f, h, w))
    # make compatible with wan video
    x = torch.cat([origin_ref_latents, x], dim=2)
    return x
