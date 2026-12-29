import imageio, os, torch, warnings, torchvision, argparse, json, re
from ..utils import ModelConfig
from ..models.utils import load_state_dict
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image
import pandas as pd
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed as accelerate_set_seed
try:
    import swanlab
except ImportError:
    swanlab = None
from typing import Optional, Dict, Any
import subprocess
import sys
import datetime
from accelerate.state import PartialState
import torch.nn as nn
from ..models.wan_video_dit import MLP, RMSNorm
from ..action_control.control_model import patch_dit
from pathlib import Path
import datetime
import gc


def _release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_CHECKPOINT_STEP_RE = re.compile(r"step-(\d+)")


def _checkpoint_step(path: Path) -> int:
    match = _CHECKPOINT_STEP_RE.search(path.name)
    return int(match.group(1)) if match else -1


def _broadcast_action_params(accelerator, raw_model):
    """仅广播 action 相关参数，避免 8 卡各自从磁盘加载 checkpoint。"""
    if not torch.distributed.is_initialized():
        return
    dit = raw_model.pipe.dit
    for name, param in dit.named_parameters():
        if "cam_encoder" in name or "cam_self_attn" in name:
            torch.distributed.broadcast(param.data, src=0)
    _release_memory()


class ImageDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path=None, metadata_path=None,
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
        data_file_keys=("image",),
        image_file_extension=("jpg", "jpeg", "png", "webp"),
        repeat=1,
        args=None,
    ):
        if args is not None:
            base_path = args.dataset_base_path
            metadata_path = args.dataset_metadata_path
            height = args.height
            width = args.width
            max_pixels = args.max_pixels
            data_file_keys = args.data_file_keys.split(",")
            repeat = args.dataset_repeat
            
        self.base_path = base_path
        self.max_pixels = max_pixels
        self.height = height
        self.width = width
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor
        self.data_file_keys = data_file_keys
        self.image_file_extension = image_file_extension
        self.repeat = repeat

        if height is not None and width is not None:
            print("Height and width are fixed. Setting `dynamic_resolution` to False.")
            self.dynamic_resolution = False
        elif height is None and width is None:
            print("Height and width are none. Setting `dynamic_resolution` to True.")
            self.dynamic_resolution = True
            
        if metadata_path is None:
            print("No metadata. Trying to generate it.")
            metadata = self.generate_metadata(base_path)
            print(f"{len(metadata)} lines in metadata.")
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]
        elif metadata_path.endswith(".json"):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.data = metadata
        elif metadata_path.endswith(".jsonl"):
            metadata = []
            with open(metadata_path, 'r') as f:
                for line in tqdm(f):
                    metadata.append(json.loads(line.strip()))
            self.data = metadata
        else:
            metadata = pd.read_csv(metadata_path)
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]


    def generate_metadata(self, folder):
        image_list, prompt_list = [], []
        file_set = set(os.listdir(folder))
        for file_name in file_set:
            if "." not in file_name:
                continue
            file_ext_name = file_name.split(".")[-1].lower()
            file_base_name = file_name[:-len(file_ext_name)-1]
            if file_ext_name not in self.image_file_extension:
                continue
            prompt_file_name = file_base_name + ".txt"
            if prompt_file_name not in file_set:
                continue
            with open(os.path.join(folder, prompt_file_name), "r", encoding="utf-8") as f:
                prompt = f.read().strip()
            image_list.append(file_name)
            prompt_list.append(prompt)
        metadata = pd.DataFrame()
        metadata["image"] = image_list
        metadata["prompt"] = prompt_list
        return metadata
    
    
    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image
    
    
    def get_height_width(self, image):
        if self.dynamic_resolution:
            width, height = image.size
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width
    
    
    def load_image(self, file_path):
        image = Image.open(file_path).convert("RGB")
        image = self.crop_and_resize(image, *self.get_height_width(image))
        return image
    
    
    def load_data(self, file_path):
        return self.load_image(file_path)


    def __getitem__(self, data_id):
        data = self.data[data_id % len(self.data)].copy()
        for key in self.data_file_keys:
            if key in data:
                if isinstance(data[key], list):
                    path = [os.path.join(self.base_path, p) for p in data[key]]
                    data[key] = [self.load_data(p) for p in path]
                else:
                    path = os.path.join(self.base_path, data[key])
                    data[key] = self.load_data(path)
                if data[key] is None:
                    warnings.warn(f"cannot load file {data[key]}.")
                    return None
        return data
    

    def __len__(self):
        return len(self.data) * self.repeat



class VideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path=None, metadata_path=None,
        num_frames=81,
        time_division_factor=4, time_division_remainder=1,
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
        data_file_keys=("video",),
        image_file_extension=("jpg", "jpeg", "png", "webp"),
        video_file_extension=("mp4", "avi", "mov", "wmv", "mkv", "flv", "webm", "gif"),
        repeat=1,
        args=None,
    ):
        if args is not None:
            base_path = args.dataset_base_path
            metadata_path = args.dataset_metadata_path
            height = args.height
            width = args.width
            max_pixels = args.max_pixels
            num_frames = args.num_frames
            data_file_keys = args.data_file_keys.split(",")
            repeat = args.dataset_repeat
        
        self.base_path = base_path
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        self.max_pixels = max_pixels
        self.height = height
        self.width = width
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor
        self.data_file_keys = data_file_keys
        self.image_file_extension = image_file_extension
        self.video_file_extension = video_file_extension
        self.repeat = repeat
        
        if height is not None and width is not None:
            print("Height and width are fixed. Setting `dynamic_resolution` to False.")
            self.dynamic_resolution = False
        elif height is None and width is None:
            print("Height and width are none. Setting `dynamic_resolution` to True.")
            self.dynamic_resolution = True
            
        if metadata_path is None:
            print("No metadata. Trying to generate it.")
            metadata = self.generate_metadata(base_path)
            print(f"{len(metadata)} lines in metadata.")
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]
        elif metadata_path.endswith(".json"):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.data = metadata
        else:
            metadata = pd.read_csv(metadata_path)
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]
            
    
    def generate_metadata(self, folder):
        video_list, prompt_list = [], []
        file_set = set(os.listdir(folder))
        for file_name in file_set:
            if "." not in file_name:
                continue
            file_ext_name = file_name.split(".")[-1].lower()
            file_base_name = file_name[:-len(file_ext_name)-1]
            if file_ext_name not in self.image_file_extension and file_ext_name not in self.video_file_extension:
                continue
            prompt_file_name = file_base_name + ".txt"
            if prompt_file_name not in file_set:
                continue
            with open(os.path.join(folder, prompt_file_name), "r", encoding="utf-8") as f:
                prompt = f.read().strip()
            video_list.append(file_name)
            prompt_list.append(prompt)
        metadata = pd.DataFrame()
        metadata["video"] = video_list
        metadata["prompt"] = prompt_list
        return metadata
        
        
    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image
    
    
    def get_height_width(self, image):
        if self.dynamic_resolution:
            width, height = image.size
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width
    
    
    def get_num_frames(self, reader):
        num_frames = self.num_frames
        if int(reader.count_frames()) < num_frames:
            num_frames = int(reader.count_frames())
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames
    
    def _load_gif(self, file_path):
        gif_img = Image.open(file_path)
        frame_count = 0
        delays, frames = [], []
        while True:
            delay = gif_img.info.get('duration', 100) # ms
            delays.append(delay)
            rgb_frame = gif_img.convert("RGB")   
            croped_frame = self.crop_and_resize(rgb_frame, *self.get_height_width(rgb_frame))
            frames.append(croped_frame)             
            frame_count += 1
            try:
                gif_img.seek(frame_count)
            except:
                break
        # delays canbe used to calculate framerates
        # i guess it is better to sample images with stable interval,
        # and using minimal_interval as the interval, 
        # and framerate = 1000 / minimal_interval
        if any((delays[0] != i) for i in delays):
            minimal_interval = min([i for i in delays if i > 0])
            # make a ((start,end),frameid) struct
            start_end_idx_map = [((sum(delays[:i]), sum(delays[:i+1])), i) for i in range(len(delays))]
            _frames = []
            # according gemini-code-assist, make it more efficient to locate
            # where to sample the frame
            last_match = 0
            for i in range(sum(delays) // minimal_interval):
                current_time = minimal_interval * i
                for idx, ((start, end), frame_idx) in enumerate(start_end_idx_map[last_match:]):
                    if start <= current_time < end:
                        _frames.append(frames[frame_idx])
                        last_match = idx + last_match
                        break
            frames = _frames
        num_frames = len(frames)
        if num_frames > self.num_frames:
            num_frames = self.num_frames
        else:
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        frames = frames[:num_frames]
        return frames
    
    def load_video(self, file_path):
        if file_path.lower().endswith(".gif"):
            return self._load_gif(file_path)
        reader = imageio.get_reader(file_path)
        num_frames = self.get_num_frames(reader)
        frames = []
        for frame_id in range(num_frames):
            frame = reader.get_data(frame_id)
            frame = Image.fromarray(frame)
            frame = self.crop_and_resize(frame, *self.get_height_width(frame))
            frames.append(frame)
        reader.close()
        return frames
    
    
    def load_image(self, file_path):
        image = Image.open(file_path).convert("RGB")
        image = self.crop_and_resize(image, *self.get_height_width(image))
        frames = [image]
        return frames
    
    
    def is_image(self, file_path):
        file_ext_name = file_path.split(".")[-1]
        return file_ext_name.lower() in self.image_file_extension
    
    
    def is_video(self, file_path):
        file_ext_name = file_path.split(".")[-1]
        return file_ext_name.lower() in self.video_file_extension
    
    
    def load_data(self, file_path):
        if self.is_image(file_path):
            return self.load_image(file_path)
        elif self.is_video(file_path):
            return self.load_video(file_path)
        else:
            return None


    def __getitem__(self, data_id):
        data = self.data[data_id % len(self.data)].copy()
        for key in self.data_file_keys:
            if key in data:
                path = os.path.join(self.base_path, data[key])
                data[key] = self.load_data(path)
                if data[key] is None:
                    warnings.warn(f"cannot load file {data[key]}.")
                    return None
        return data
    

    def __len__(self):
        return len(self.data) * self.repeat



class DiffusionTrainingModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
        
    def to(self, *args, **kwargs):
        for name, model in self.named_children():
            model.to(*args, **kwargs)
        return self
        
        
    def trainable_modules(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.parameters())
        return trainable_modules
    
    
    def trainable_param_names(self):
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.named_parameters()))
        trainable_param_names = set([named_param[0] for named_param in trainable_param_names])
        return trainable_param_names
    
    
    def add_lora_to_model(self, model, target_modules, lora_rank, lora_alpha=None, upcast_dtype=None):
        if lora_alpha is None:
            lora_alpha = lora_rank
        lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=target_modules)
        model = inject_adapter_in_model(lora_config, model)
        if upcast_dtype is not None:
            for param in model.parameters():
                if param.requires_grad:
                    param.data = param.to(upcast_dtype)
        return model


    def mapping_lora_state_dict(self, state_dict):
        new_state_dict = {}
        for key, value in state_dict.items():
            if "lora_A.weight" in key or "lora_B.weight" in key:
                new_key = key.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight")
                new_state_dict[new_key] = value
            elif "lora_A.default.weight" in key or "lora_B.default.weight" in key:
                new_state_dict[key] = value
        return new_state_dict


    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        trainable_param_names = self.trainable_param_names()
        state_dict = {name: param for name, param in state_dict.items() if name in trainable_param_names}
        if remove_prefix is not None:
            state_dict_ = {}
            for name, param in state_dict.items():
                if name.startswith(remove_prefix):
                    name = name[len(remove_prefix):]
                state_dict_[name] = param
            state_dict = state_dict_
        return state_dict
    
    
    def transfer_data_to_device(self, data, device, torch_float_dtype=None):
        for key in data:
            if isinstance(data[key], torch.Tensor):
                data[key] = data[key].to(device)
                if torch_float_dtype is not None and data[key].dtype in [torch.float, torch.float16, torch.bfloat16]:
                    data[key] = data[key].to(torch_float_dtype)
        return data
    
    
    def parse_model_configs(self, model_paths, model_id_with_origin_paths, enable_fp8_training=False):
        offload_dtype = torch.float8_e4m3fn if enable_fp8_training else None
        model_configs = []
        if model_paths is not None:
            model_paths = json.loads(model_paths)
            model_configs += [ModelConfig(path=path, offload_dtype=offload_dtype) for path in model_paths]
        if model_id_with_origin_paths is not None:
            model_id_with_origin_paths = model_id_with_origin_paths.split(",")
            model_configs += [ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1], offload_dtype=offload_dtype) for i in model_id_with_origin_paths]
        return model_configs
    
    def print_trainable_params(self, model, verbose=True):
        total = 0
        trainable = 0
        for name, p in model.named_parameters():
            num = p.numel()
            total += num
            if p.requires_grad:
                trainable += num
                if verbose:
                    print(f"[TRAIN] {name}: {tuple(p.shape)}")
        print(f"\nTrainable params: {trainable:,} / {total:,} "
            f"({100 * trainable / total:.4f}%)")
    def switch_pipe_to_training_mode(
        self,
        pipe,
        trainable_models,
        lora_base_model, lora_target_modules, lora_rank, lora_checkpoint=None,
        enable_fp8_training=False,
        train_only_action = False
    ):
        # Scheduler
        pipe.scheduler.set_timesteps(1000, training=True)
        

        # if PartialState().is_main_process:
        #     self.print_trainable_params(pipe)
                # Freeze untrainable models
        if train_only_action:
            pipe.freeze_except(['dit'], train_only_action=True)
        else:
            pipe.freeze_except([''] if trainable_models is None else trainable_models.split(","))

        if PartialState().is_main_process:
            self.print_trainable_params(pipe)

        if lora_checkpoint is not None:
            print("加载lora参数")
            pipe.load_lora(pipe.dit, lora_checkpoint, alpha=1)
        # if not train_only_action:
        #     print("LORA 初始化")
        #     # Add LoRA to the base models
        #     if lora_base_model is not None:
        #         model = self.add_lora_to_model(
        #             getattr(pipe, lora_base_model),
        #             target_modules=lora_target_modules.split(","),
        #             lora_rank=lora_rank,
        #             lora_alpha = lora_rank,
        #             upcast_dtype=pipe.torch_dtype,
        #         )
        #         if lora_checkpoint is not None:
        #             state_dict = load_state_dict(lora_checkpoint)
        #             state_dict = self.mapping_lora_state_dict(state_dict)
        #             load_result = model.load_state_dict(state_dict, strict=False)
        #             print(f"LoRA checkpoint loaded: {lora_checkpoint}, total {len(state_dict)} keys")
        #             if len(load_result[1]) > 0:
        #                 print(f"Warning, LoRA key mismatch! Unexpected keys in LoRA checkpoint: {load_result[1]}")
        #         if PartialState().is_main_process:
        #             self.print_trainable_params(pipe)
        #         setattr(pipe, lora_base_model, model)

        

        # with torch.no_grad():
        #     patch_embedding_ori = pipe.dit.patch_embedding

        #     patch_embedding_new = nn.Conv3d(100, 3072, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        #     new_weights = torch.cat([
        #             patch_embedding_ori.weight,          # 第一轮复制 (48个通道)
        #             patch_embedding_ori.weight,
        #             patch_embedding_ori.weight[:, :4]    # 第三轮复制前4个通道
        #     ], dim=1) # 沿着输入通道维度(dim=1)拼接
        #     # 这样修改就不会报错，因为它不会被记录在计算图中
        #     patch_embedding_new.weight.copy_(new_weights)
        #     patch_embedding_new.bias.copy_(patch_embedding_ori.bias)
        #     pipe.dit.patch_embedding = patch_embedding_new #? 为了不让模型从零开始学习如何“看”图像

        # dim = pipe.dit.blocks[0].self_attn.q.weight.shape[0]
        # pipe.dit.img_emb = MLP(1280, dim)
        # for block in self.pipe.dit.blocks:  # add for I2V
        #     block.cross_attn.k_img = nn.Linear(dim, dim)
        #     block.cross_attn.v_img = nn.Linear(dim, dim)
        #     block.cross_attn.norm_k_img = RMSNorm(dim, eps=1e-6)

        # def init_xavier(m):
        #     if isinstance(m, nn.Linear):
        #         nn.init.xavier_uniform_(m.weight)
        #         if m.bias is not None:
        #             nn.init.constant_(m.bias, 0)
        # # 1. 设置 img_emb 可训练
        # pipe.dit.img_emb.apply(init_xavier)
        # for param in pipe.dit.img_emb.parameters():
        #     param.requires_grad = True
       

        # # 2. 遍历所有 Block，打开新增的 I2V Cross-Attention 模块梯度
        # for block in pipe.dit.blocks:
        #     # 针对新增的 k_img, v_img, norm_k_img 开启梯度
        #     nn.init.constant_(block.cross_attn.k_img.weight, 0)
        #     nn.init.constant_(block.cross_attn.k_img.bias, 0)
        #     if hasattr(block.cross_attn, 'k_img'):
        #         for param in block.cross_attn.k_img.parameters():
        #             param.requires_grad = True

        #     if hasattr(block.cross_attn, 'v_img'):
        #         nn.init.constant_(block.cross_attn.v_img.weight, 0)
        #         nn.init.constant_(block.cross_attn.v_img.bias, 0)
        #         for param in block.cross_attn.v_img.parameters():
        #             param.requires_grad = True

        #     if hasattr(block.cross_attn, 'norm_k_img'):
        #         nn.init.constant_(block.cross_attn.norm_k_img.weight, 1.0)
        #         for param in block.cross_attn.norm_k_img.parameters():
        #             param.requires_grad = True
                
        # for param in pipe.dit.patch_embedding.parameters():
        #     param.requires_grad = True
        
        # pipe.dit.to(dtype=torch.bfloat16)

        # if PartialState().is_main_process:
        #     self.print_trainable_params(pipe)
        # # Enable FP8 if pipeline supports
        # if enable_fp8_training and hasattr(pipe, "_enable_fp8_lora_training"):
        #     pipe._enable_fp8_lora_training(torch.float8_e4m3fn)
        # print("梯度设置完成")


class ModelLogger:
    def __init__(
        self,
        output_path,
        remove_prefix_in_ckpt=None,
        state_dict_converter=lambda x: x,
        save_optimizer=True,
        checkpoint_keep_last=5,
    ):
        self.output_path = Path(output_path)
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.save_optimizer = save_optimizer
        self.checkpoint_keep_last = checkpoint_keep_last
        self.num_steps = 0
        self.current_epoch = 0
        self.best_metric = float('inf')
        self.swanlab_initialized = False  # 标记SwanLab是否已初始化
        self.train_config = None  # 存储超参数
        self.last_model_path = None
        
        self.checkpoint_dir = self.output_path / 'checkpoints'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        best_path = self.checkpoint_dir / "best_metric.json"
        if best_path.exists():
            try:
                with open(best_path, 'r') as f:
                    self.best_metric = json.load(f).get('best_metric', float('inf'))
            except (json.JSONDecodeError, OSError):
                pass

    def init_swanlab(
        self,
        is_main_process: bool,
        train_config: Dict[str, Any],
        swanlab_project: str = "diffusion-video-training",
        swanlab_experiment: Optional[str] = None,
    ):
        """延迟初始化SwanLab"""
        if swanlab is None:
            raise RuntimeError(
                "SwanLab logging was requested, but swanlab is not installed."
            )
        if is_main_process and not self.swanlab_initialized:
            self.train_config = train_config
            swanlab.login(api_key="6zMDF8yc76L7gYTMwMlep", save=True)
            swanlab.init(
                project=swanlab_project,
                experiment=swanlab_experiment,
                config=self.train_config,  # 传入所有超参数
            )
            self.swanlab_initialized = True

    def save_full_checkpoint(self, accelerator, model, optimizer, scheduler, 
                        epoch, step, metric=None, save_optimizer=True):
        """
        保存完整的训练状态
        """
        accelerator.wait_for_everyone()
        
        if accelerator.is_main_process:
            # 准备checkpoint名称
            if metric is not None:
                checkpoint_name = f"checkpoint-epoch-{epoch}-step-{step}-metric-{metric:.4f}"
            else:
                checkpoint_name = f"checkpoint-epoch-{epoch}-step-{step}"
            
            checkpoint_path = self.checkpoint_dir / checkpoint_name
            checkpoint_path.mkdir(parents=True, exist_ok=True)

            # 1. 仅保存可训练权重（action 模块），避免 24GB 全量 checkpoint
            unwrapped_model = accelerator.unwrap_model(model)
            if hasattr(unwrapped_model, "export_trainable_state_dict"):
                state_dict = accelerator.get_state_dict(model)
                model_state_dict = unwrapped_model.export_trainable_state_dict(
                    state_dict, remove_prefix=self.remove_prefix_in_ckpt
                )
            else:
                model_state_dict = unwrapped_model.state_dict()
                if self.remove_prefix_in_ckpt:
                    model_state_dict = self._remove_prefix(model_state_dict)
            model_state_dict = self.state_dict_converter(model_state_dict)
            
            model_path = checkpoint_path / "model.safetensors"
            accelerator.save(model_state_dict, model_path, safe_serialization=True)
            self.last_model_path = str(model_path)
            
            # 2. 保存优化器状态（使用传统格式，兼容性更好）
            if save_optimizer and optimizer is not None:
                optimizer_path = checkpoint_path / "optimizer.pt"
                # 使用 _use_new_zipfile_serialization=False 确保兼容性
                torch.save(optimizer.state_dict(), optimizer_path, _use_new_zipfile_serialization=False)
            
            # 3. 保存调度器状态
            if scheduler is not None:
                scheduler_path = checkpoint_path / "scheduler.pt"
                torch.save(scheduler.state_dict(), scheduler_path, _use_new_zipfile_serialization=False)
            
            # 4. 保存训练元数据
            metadata = {
                'epoch': epoch,
                'step': step,
                'global_step': self.num_steps,
                'world_size': accelerator.num_processes,
                'gradient_accumulation_steps': (
                    accelerator.gradient_accumulation_steps
                ),
                'best_metric': self.best_metric,
                'checkpoint_name': checkpoint_name,
                'timestamp': datetime.datetime.now().isoformat(),
            }
            if metric is not None:
                metadata['metric'] = metric
            
            metadata_path = checkpoint_path / "metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # 5. 保存随机状态
            random_state_path = checkpoint_path / "random_state.pt"
            random_state = {
                'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            torch.save(random_state, random_state_path, _use_new_zipfile_serialization=False)
            
            # 6. 更新最新checkpoint信息
            latest_info = {
                'latest_checkpoint': checkpoint_name,
                'latest_epoch': epoch,
                'latest_step': step,
                'global_step': self.num_steps,
                'best_metric': self.best_metric,
            }
            latest_path = self.checkpoint_dir / "latest.json"
            with open(latest_path, 'w') as f:
                json.dump(latest_info, f, indent=2)
            
            # 7. 更新最佳指标
            if metric is not None and metric < self.best_metric:
                self.best_metric = metric
                best_path = self.checkpoint_dir / "best_metric.json"
                with open(best_path, 'w') as f:
                    json.dump({'best_metric': metric, 'checkpoint': checkpoint_name}, f)

            # 8. 清理旧 checkpoint（保存完成后再清理，按 step 数值排序并保留 best）
            self._cleanup_old_checkpoints(keep_last=self.checkpoint_keep_last)
            
            print(f"✓ Full checkpoint saved: {checkpoint_path}")
            print(f"  - Epoch: {epoch}, Step: {step}, Global Step: {self.num_steps}")
            if metric is not None:
                print(f"  - Metric: {metric:.4f}")
            _release_memory()
        
    
    def load_full_checkpoint(self, accelerator, model, optimizer, scheduler, 
                            checkpoint_name=None, load_optimizer=True):
        """
        加载完整的训练状态（兼容 PyTorch 2.6+）
        
        Returns:
            metadata: 训练元数据，如果加载失败返回None
        """
        # 确定要加载的checkpoint
        if checkpoint_name is None:
            latest_path = self.checkpoint_dir / "latest.json"
            if not latest_path.exists():
                print("No checkpoint found, starting from scratch")
                return None
            
            with open(latest_path, 'r') as f:
                latest_info = json.load(f)
            checkpoint_name = latest_info['latest_checkpoint']
        
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        if not checkpoint_path.exists():
            print(f"Checkpoint {checkpoint_path} not found, starting from scratch")
            return None
        
        if accelerator.is_main_process:
            print(f"Loading checkpoint from: {checkpoint_path}")
        accelerator.wait_for_everyone()
        
        # 1. rank0 加载 action 权重，再广播到其他卡（避免 8 卡同时读 NFS）
        model_path = checkpoint_path / "model.safetensors"
        if model_path.exists():
            unwrapped_model = accelerator.unwrap_model(model)
            if accelerator.is_main_process:
                unwrapped_model.pipe.load_action_ckpt(
                    unwrapped_model.pipe.dit, str(model_path), verbose=True
                )
                gc.collect()
            accelerator.wait_for_everyone()
            _broadcast_action_params(accelerator, unwrapped_model)
            if accelerator.is_main_process:
                print(f"  ✓ Loaded model weights (rank0) and broadcast to all ranks")
            _release_memory()
        
        # 2. 优化器串行加载，避免 8 进程同时把 2.2GB 读入内存
        if load_optimizer and optimizer is not None:
            optimizer_path = checkpoint_path / "optimizer.pt"
            with accelerator.main_process_first():
                if optimizer_path.exists():
                    try:
                        optimizer.load_state_dict(
                            torch.load(optimizer_path, map_location='cpu', weights_only=False)
                        )
                    except TypeError:
                        optimizer.load_state_dict(torch.load(optimizer_path, map_location='cpu'))
                    if accelerator.is_main_process:
                        print(f"  ✓ Loaded optimizer state")
            _release_memory()
        
        # 3. 调度器串行加载
        if scheduler is not None:
            scheduler_path = checkpoint_path / "scheduler.pt"
            with accelerator.main_process_first():
                if scheduler_path.exists():
                    try:
                        scheduler.load_state_dict(
                            torch.load(scheduler_path, map_location='cpu', weights_only=False)
                        )
                    except TypeError:
                        scheduler.load_state_dict(torch.load(scheduler_path, map_location='cpu'))
                    if accelerator.is_main_process:
                        print(f"  ✓ Loaded scheduler state")
        
        # 4. 加载元数据（JSON格式，直接用 json.load）
        metadata_path = checkpoint_path / "metadata.json"
        metadata = None
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            self.num_steps = metadata.get('global_step', 0)
            self.current_epoch = metadata.get('epoch', 0)
            self.best_metric = metadata.get('best_metric', float('inf'))
            print(f"  ✓ Loaded metadata")
            print(f"    - Resuming from epoch {metadata['epoch']}, step {metadata['step']}")
            print(f"    - Global step: {self.num_steps}")
        
        # 5. 随机状态串行加载
        random_state_path = checkpoint_path / "random_state.pt"
        with accelerator.main_process_first():
            if random_state_path.exists():
                try:
                    random_state = torch.load(random_state_path, map_location='cpu', weights_only=False)
                except TypeError:
                    random_state = torch.load(random_state_path, map_location='cpu')
                if random_state.get('torch_rng_state') is not None:
                    torch.set_rng_state(random_state['torch_rng_state'])
                if random_state.get('cuda_rng_state') is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(random_state['cuda_rng_state'])
                if accelerator.is_main_process:
                    print(f"  ✓ Restored random state")
        
        accelerator.wait_for_everyone()
        return metadata
    
    
    def save_model(self, accelerator, model, file_name):
        """仅保存模型权重（轻量级保存）"""
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            unwrapped_model = accelerator.unwrap_model(model)
            if hasattr(unwrapped_model, 'export_trainable_state_dict'):
                state_dict = unwrapped_model.export_trainable_state_dict(
                    state_dict, remove_prefix=self.remove_prefix_in_ckpt
                )
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
            self.last_model_path = path
        accelerator.wait_for_everyone()
    
    
    def on_step_end(self, accelerator, model, optimizer, scheduler, 
                    save_steps=None, metric=None):
        """Step结束时保存checkpoint"""
        self.num_steps += 1
        
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_full_checkpoint(
                accelerator=accelerator,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=self.current_epoch,
                step=self.num_steps,
                metric=metric,
                save_optimizer=self.save_optimizer
            )
    
    
    def on_epoch_end(self, accelerator, model, optimizer, scheduler, 
                     epoch_id, metric=None, save_optimizer=True):
        """Epoch结束时保存checkpoint"""
        self.current_epoch = epoch_id
        
        self.save_full_checkpoint(
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch_id,
            step=self.num_steps,
            metric=metric,
            save_optimizer=save_optimizer
        )
      

    def on_training_end(self, accelerator, model, optimizer, scheduler, save_steps=None):
        """训练结束时保存最终checkpoint"""
        # 保存最终checkpoint
        self.save_full_checkpoint(
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=self.current_epoch,
            step=self.num_steps,
            metric=None,
            save_optimizer=self.save_optimizer
        )
        
        # 如果还有未保存的step
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
        
        # 关闭SwanLab
        if accelerator.is_main_process and self.swanlab_initialized:
            swanlab.finish()
    
    
    def log_loss(self, loss: torch.Tensor, learning_rate: float, global_step: int):
        """记录单步loss和学习率"""
        if self.swanlab_initialized and swanlab.get_run() is not None:
            try:
                loss_scalar = loss.detach().cpu().item()
                swanlab.log({
                    "train/step_loss": loss_scalar,
                    "train/learning_rate": learning_rate,
                }, step=global_step)
            except Exception as e:
                print(f"Warning: 记录step loss失败: {str(e)}")
    def log_epoch_avg_loss(self, avg_loss: float, global_step: int):
        """记录epoch平均loss"""
        if self.swanlab_initialized and swanlab.get_run() is not None:
            try:
                swanlab.log({"train/epoch_avg_loss": avg_loss}, step=global_step)
            except Exception as e:
                print(f"Warning: 记录epoch平均loss失败: {str(e)}")
                

            
    def validate_model(self, data, args,save_steps=None, epoch_id=0,global_step=0):
        #?验证结果
        pass
    
    def _remove_prefix(self, state_dict):
        """移除权重前缀"""
        if self.remove_prefix_in_ckpt is None:
            return state_dict
        
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith(self.remove_prefix_in_ckpt):
                new_key = key[len(self.remove_prefix_in_ckpt):]
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        return new_state_dict
    

    def _get_best_checkpoint_name(self) -> Optional[str]:
        best_path = self.checkpoint_dir / "best_metric.json"
        if not best_path.exists():
            return None
        try:
            with open(best_path, 'r') as f:
                return json.load(f).get('checkpoint')
        except (json.JSONDecodeError, OSError):
            return None

    def _cleanup_old_checkpoints(self, keep_last=5):
        """清理旧 checkpoint：按 step 数值排序，保留最近 keep_last 个，并永远保留 best。"""
        checkpoints = [p for p in self.checkpoint_dir.glob("checkpoint-*") if p.is_dir()]
        if not checkpoints:
            return

        checkpoints.sort(key=_checkpoint_step)
        best_name = self._get_best_checkpoint_name()

        keep_names = {p.name for p in checkpoints[-keep_last:]}
        if best_name:
            keep_names.add(best_name)

        import shutil
        for ckpt in checkpoints:
            if ckpt.name not in keep_names:
                shutil.rmtree(ckpt)
                print(f"Cleaned up old checkpoint: {ckpt.name}")

def simple_collate_fn(batch):
    return batch[0]
def trainable_module_names(model, leaf_only=True):
    """
    统计参与训练的参数
    """
    names = []
    for name, module in model.named_modules():
        if leaf_only and len(list(module.children())) > 0:
            continue
        if any(p.requires_grad for p in module.parameters(recurse=False)):
            names.append(name)
    return names
def warm_start_extra_concate(model):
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

def print_self_attn_current_value(block0_self_attn, step_name="当前"):
    """
    打印self_attn.k.weight的实时当前值（和你的梯度验证风格对齐）
    
    Args:
        block0_self_attn: Block 0的self_attn模块实例
        step_name: 步骤名称（如"训练前"/"训练1步后"/"训练100步后"）
    """
    with torch.no_grad():  # 禁用梯度计算，避免干扰
        # 核心：获取k.weight的当前值统计
        current_weight = block0_self_attn.k.weight
        current_sum = current_weight.abs().sum().item()
        current_max = current_weight.abs().max().item()
        current_mean = current_weight.abs().mean().item()
        
        # 输出格式和梯度验证完全一致
        print(f"\n📊 {step_name} - self_attn.k.weight 当前值：")
        print(f"   - 绝对值和: {current_sum:.12f} (科学计数法: {current_sum:.12e})")
        print(f"   - 绝对值最大值: {current_max:.12f} (科学计数法: {current_max:.12e})")
        print(f"   - 绝对值均值: {current_mean:.12f} (科学计数法: {current_mean:.12e})")
        
        # 对比初始值，显示变化量
        BASE_SUM = 165888.0  # 初始值
        change = abs(current_sum - BASE_SUM)
        if change > 1e-6:
            print(f"   ✅ 相对初始值变化量: {change:.6f} (已更新)")
        else:
            print(f"   ❌ 相对初始值变化量: {change:.6f} (未更新)")


def launch_standard_training_task(
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 0.0,
    num_workers: int = 0,
    save_steps: int = None,
    num_epochs: int = 1,
    max_steps: int = None,
    gradient_accumulation_steps: int = 1,
    find_unused_parameters: bool = False,
    validation_dataset: torch.utils.data.Dataset = None,
    validation_every: int = 0,
    seed: int = 42,
    resume_from: Path = None,
    metric_names: tuple[str, ...] = (
        "loss",
        "loss_completion",
        "loss_video",
    ),
):
    """Official-style DiffSynth launcher without PanoWorld action patching.

    PanoWorld's existing ``launch_training_task`` specializes the DiT for UCPE
    action training. This parallel entry keeps the original DiffSynth
    Accelerate/ModelLogger flow for ordinary LoRA tasks.
    """
    if save_steps is not None and save_steps < 1:
        raise ValueError("save_steps must be positive or None.")
    if validation_every < 0:
        raise ValueError("validation_every cannot be negative.")
    if not metric_names or metric_names[0] != "loss":
        raise ValueError("metric_names must start with the total 'loss'.")

    optimizer = torch.optim.AdamW(
        model.trainable_modules(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda samples: samples[0],
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        kwargs_handlers=[
            DistributedDataParallelKwargs(
                find_unused_parameters=find_unused_parameters
            )
        ],
    )

    metrics_path = model_logger.output_path / "metrics.jsonl"
    if metrics_path.exists() and resume_from is None:
        raise FileExistsError(
            f"{metrics_path} already exists. Use a new output directory."
        )

    if resume_from is not None:
        resume_from = Path(resume_from)
        metadata_path = resume_from / "metadata.json"
        optimizer_path = resume_from / "optimizer.pt"
        scheduler_path = resume_from / "scheduler.pt"
        for required_path in (metadata_path, optimizer_path, scheduler_path):
            if not required_path.is_file():
                raise FileNotFoundError(required_path)

        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        saved_world_size = int(
            metadata.get("world_size", accelerator.num_processes)
        )
        saved_accumulation = int(
            metadata.get(
                "gradient_accumulation_steps", gradient_accumulation_steps
            )
        )
        saved_global_batch = saved_world_size * saved_accumulation
        current_global_batch = (
            accelerator.num_processes * gradient_accumulation_steps
        )
        if saved_global_batch != current_global_batch:
            raise ValueError(
                "Resume requires the same effective global batch: "
                f"checkpoint={saved_world_size} processes x "
                f"{saved_accumulation} accumulation = {saved_global_batch}, "
                f"current={accelerator.num_processes} processes x "
                f"{gradient_accumulation_steps} accumulation = "
                f"{current_global_batch}."
            )
        if accelerator.is_main_process and (
            saved_world_size != accelerator.num_processes
            or saved_accumulation != gradient_accumulation_steps
        ):
            print(
                "Resuming with equivalent effective global batch: "
                f"{saved_world_size}x{saved_accumulation} -> "
                f"{accelerator.num_processes}x{gradient_accumulation_steps}."
            )
        try:
            optimizer_state = torch.load(
                optimizer_path,
                map_location="cpu",
                weights_only=False,
            )
            scheduler_state = torch.load(
                scheduler_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            optimizer_state = torch.load(optimizer_path, map_location="cpu")
            scheduler_state = torch.load(scheduler_path, map_location="cpu")
        optimizer.load_state_dict(optimizer_state)
        scheduler.load_state_dict(scheduler_state)
        del optimizer_state, scheduler_state

        model_logger.num_steps = int(metadata.get("global_step", 0))
        model_logger.current_epoch = int(metadata.get("epoch", 0))
        model_logger.best_metric = min(
            model_logger.best_metric,
            float(metadata.get("best_metric", model_logger.best_metric)),
        )

    accelerate_set_seed(
        seed + model_logger.num_steps,
        device_specific=True,
    )
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model,
        optimizer,
        dataloader,
        scheduler,
    )

    if accelerator.is_main_process:
        model_logger.output_path.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    def append_metrics(record):
        if accelerator.is_main_process:
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    def validate(step):
        if validation_dataset is None or validation_every <= 0:
            return
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            raw_model = accelerator.unwrap_model(model)
            validation = raw_model.validate_dataset(validation_dataset)
            append_metrics({"kind": "validation", "step": step, **validation})
            # Original completion-only formatting retained for reference:
            # print(
            #     f"validation step={step:06d} "
            #     f"loss={validation['val_loss']:.6f} "
            #     f"completion={validation['val_loss_completion']:.6f} "
            #     f"video={validation['val_loss_video']:.6f}"
            # )
            summary = " ".join(
                f"{name[4:] if name.startswith('val_') else name}={value:.6f}"
                for name, value in validation.items()
            )
            print(f"validation step={step:06d} {summary}")
        accelerator.wait_for_everyone()

    steps_per_epoch = max(
        1,
        (len(dataloader) + gradient_accumulation_steps - 1)
        // gradient_accumulation_steps,
    )
    start_epoch = model_logger.current_epoch
    completed_steps_in_epoch = max(
        0,
        model_logger.num_steps - start_epoch * steps_per_epoch,
    )
    if completed_steps_in_epoch >= steps_per_epoch:
        start_epoch += completed_steps_in_epoch // steps_per_epoch
        completed_steps_in_epoch %= steps_per_epoch

    if accelerator.is_main_process and resume_from is not None:
        print(
            f"Resumed from {resume_from}: "
            f"global_step={model_logger.num_steps}, "
            f"epoch={start_epoch}, "
            f"completed_steps_in_epoch={completed_steps_in_epoch}"
        )

    validate(step=model_logger.num_steps)
    stop_training = False
    if max_steps is not None and model_logger.num_steps >= max_steps:
        stop_training = True

    for epoch_id in range(start_epoch, num_epochs):
        if stop_training:
            break
        model_logger.current_epoch = epoch_id
        epoch_dataloader = dataloader
        if epoch_id == start_epoch and completed_steps_in_epoch > 0:
            epoch_dataloader = accelerator.skip_first_batches(
                dataloader,
                completed_steps_in_epoch * gradient_accumulation_steps,
            )
        progress_bar = tqdm(
            epoch_dataloader,
            desc=f"Epoch {epoch_id + 1}/{num_epochs}",
            disable=not accelerator.is_main_process,
        )
        for data in progress_bar:
            with accelerator.accumulate(model):
                loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if not accelerator.sync_gradients:
                continue

            raw_model = accelerator.unwrap_model(model)
            local_metrics = raw_model.last_metrics
            # Original fixed three-metric completion path retained for reference:
            # metric_tensor = torch.stack([
            #     local_metrics["loss"],
            #     local_metrics["loss_completion"],
            #     local_metrics["loss_video"],
            # ]).to(accelerator.device)
            # gathered = accelerator.gather(metric_tensor).reshape(-1, 3).mean(0)
            # averaged = {...}
            metric_tensor = torch.stack(
                [local_metrics[name] for name in metric_names]
            ).to(accelerator.device)
            gathered = accelerator.gather(metric_tensor).reshape(
                -1, len(metric_names)
            ).mean(0)
            averaged = {
                name: gathered[index].item()
                for index, name in enumerate(metric_names)
            }

            model_logger.on_step_end(
                accelerator=accelerator,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                save_steps=save_steps,
                metric=averaged["loss"],
            )
            global_step = model_logger.num_steps
            append_metrics({"kind": "train", "step": global_step, **averaged})
            if accelerator.is_main_process:
                progress_bar.set_postfix(
                    step=global_step,
                    **{
                        name.removeprefix("loss_"): f"{value:.5f}"
                        for name, value in averaged.items()
                    },
                )

            if validation_every > 0 and global_step % validation_every == 0:
                validate(step=global_step)
            if max_steps is not None and global_step >= max_steps:
                stop_training = True
                break

        if save_steps is None:
            model_logger.on_epoch_end(
                accelerator=accelerator,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch_id=epoch_id,
                metric=None,
                save_optimizer=model_logger.save_optimizer,
            )
        if stop_training:
            break

    if (
        validation_dataset is not None
        and validation_every > 0
        and model_logger.num_steps % validation_every != 0
    ):
        validate(step=model_logger.num_steps)
    final_step_is_saved = (
        save_steps is None
        or (
            save_steps > 0
            and model_logger.num_steps % save_steps == 0
        )
    )
    if not final_step_is_saved:
        model_logger.on_training_end(
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            save_steps=save_steps,
        )


def launch_training_task(
    dataset: torch.utils.data.Dataset,
    model: "WanTrainingModule",  # 适配你的模型类
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 8,
    save_steps: int = None,
    num_epochs: int = 1,
    gradient_accumulation_steps: int = 1,
    find_unused_parameters: bool = False,
    args = None,
    swanlab_project: str = "diffusion-video-training",
    swanlab_experiment: Optional[str] = None,
    swanlab_enable: bool=True,
    resume_from: Optional[str] = None,
    load_optimizer=True
):
    # 1. 解析参数（保持原有逻辑）
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    # 2. 构造训练超参数字典（从 args 和传入参数中提取，便于SwanLab记录）
    train_config = {
        # 训练核心参数
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "save_steps": save_steps,
        "num_workers": num_workers,
        # 数据集参数（从 args 提取）
        "dataset_base_path": args.dataset_base_path,
        "dataset_repeat": args.dataset_repeat,
        "video_height": args.height,
        "video_width": args.width,
        "num_frames": args.num_frames,
    }


    # 3. 初始化优化器、调度器、数据加载器（保持原有逻辑）
    # optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    # 4. 创建Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=find_unused_parameters)],
    )

    raw_model = accelerator.unwrap_model(model)

    #?UCPE线管配置
    camera_condition = "relray_absmap"
    height = args.height
    width = args.width
    attn_compress = 4
    adaptation_method = "parallel"

    keywords = patch_dit(
            raw_model.pipe, camera_condition, height, width,
            attn_compress=attn_compress, adaptation_method=adaptation_method
        )

    has_saved_checkpoint = (model_logger.checkpoint_dir / "latest.json").exists()
    pending_action_path = None
    if has_saved_checkpoint:
        print(f"检测到历史 checkpoint 目录: {model_logger.checkpoint_dir}，将在初始化后自动续训")
    elif args.action_path is not None:
        pending_action_path = args.action_path
    # action_path = "/media/nfs/tmp_data/lihaoyuan/worldmodel/train_new_mode/DiffSynth-Studio_old/out_put/recam_master_new/step-9600.safetensors"
    # 
    def denoising_model(self):
        return self.dit
    def freeze_parameters(model):
        # Freeze parameters
        model.pipe.requires_grad_(False)
        model.pipe.eval()
        model.pipe.denoising_model().train()
    freeze_parameters(raw_model)
    trainable_keywords = keywords
    # trainable_keywords = ["cam_encoder", "projector", "self_attn","cam_scale_layer","cam_shift_layer"]
    # trainable_keywords = ["cam_encoder", "cam_scale_layer","cam_shift_layer"]
    total_trainable_params = 0

    for name, module in raw_model.pipe.denoising_model().named_modules():
        # 检查模块名是否包含目标关键词（兼容嵌套模块）
        if any(keyword in name for keyword in trainable_keywords):
            # 打印可训练模块名 + 模块类型（方便调试）
            if PartialState().is_main_process:
                print(f"Trainable module: {name} (type: {module.__class__.__name__})")
            
            # 设置该模块下所有参数为可训练
            module_trainable_params = 0
            for param in module.parameters():
                param.requires_grad = True
                module_trainable_params += param.numel()  # 统计参数数量
            
            # 累加总可训练参数数
            total_trainable_params += module_trainable_params
            # if PartialState().is_main_process:
            #     print(f"  - Params count: {module_trainable_params:,}")

    if PartialState().is_main_process:
        names = trainable_module_names(model)
        for n in names:
            print(f"[TRAIN MODULE] {n}")
    # for name, module in raw_model.pipe.denoising_model().named_modules():
    #     if any(keyword in name for keyword in ["cam_encoder", "projector", "self_attn"]):
    #     #if any(keyword in name for keyword in ["cam_encoder"]):
    #         print(f"Trainable: {name}")
    #         for param in module.parameters():
    #             param.requires_grad = True

    
    # warm_start_extra_concate(model.pipe.dit)
    all_params = set()
    def add_params(params_list, lr):
        nonlocal all_params
        new_params = []
        for p in params_list:
            if p not in all_params:
                new_params.append(p)
                all_params.add(p)
        return {"params": new_params, "lr": lr}

    #all_trainable_params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    all_trainable_params = [p for p in model.parameters() if p.requires_grad]
    # groups = {
    #     "i2v_layers": [],      # img_emb, k_img, v_img
    #     "patch_embed": [],     # patch_embedding
    #     "lora_layers": [],     # lora
    #     "norm_layers": [],     # norm (排除掉已经被分走的部分)
    # }
    # # 3. 按优先级严格分配（一次遍历，唯一分配）
    # for name, param in all_trainable_params.items():
    #     if any(x in name for x in ["img_emb", "k_img", "v_img"]):
    #         groups["i2v_layers"].append(param)
    #     elif "patch_embedding" in name:
    #         groups["patch_embed"].append(param)
    #     elif "lora" in name.lower():
    #         groups["lora_layers"].append(param)
    #     elif "norm" in name.lower():
    #         groups["norm_layers"].append(param)
    #     else:
    #         # 其他未分类但需要训练的参数（可选）
    #         groups["lora_layers"].append(param) 

    # # 4. 构建优化器参数组
    # optimizer_grouped_parameters = [
    #     {"params": groups["i2v_layers"], "lr": learning_rate},
    #     {"params": groups["lora_layers"], "lr": learning_rate},
    #     {"params": groups["norm_layers"], "lr": learning_rate / 2.0, "weight_decay": 0.0},
    #     {"params": groups["patch_embed"], "lr": learning_rate / 10.0},
    # ]
    
    #optimizer = torch.optim.AdamW(optimizer_grouped_parameters, eps=1e-8)
    optimizer = torch.optim.AdamW(all_trainable_params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(
        dataset, shuffle=True, collate_fn=simple_collate_fn, num_workers=num_workers,
        drop_last=True, pin_memory=False,
    )

    

    # 5. 初始化SwanLab（传入超参数和项目配置）
    if swanlab_enable:
        model_logger.init_swanlab(
            is_main_process=accelerator.is_main_process,
            train_config=train_config,
            swanlab_project=swanlab_project,
            swanlab_experiment=swanlab_experiment,
        )

    # 6. 包装模型、优化器等
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    # 7. 训练循环（添加loss记录）
    start_step = 0
    global_step = 0
    start_epoch = 0
    
    checkpoint_name = resume_from
    if resume_from is None and (model_logger.checkpoint_dir / "latest.json").exists():
        checkpoint_name = None  # auto: read latest.json

    if checkpoint_name is not None or (model_logger.checkpoint_dir / "latest.json").exists():
        metadata = model_logger.load_full_checkpoint(
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            checkpoint_name=checkpoint_name,
            load_optimizer=load_optimizer,
        )
        if metadata:
            start_epoch = metadata.get('epoch', 0) + 1
            start_step = metadata.get('step', 0)
            global_step = metadata.get('global_step', 0)
            model_logger.num_steps = global_step
            model_logger.current_epoch = start_epoch
            opt_msg = "with optimizer" if load_optimizer else "weights only (optimizer reset)"
            print(f"Resuming {opt_msg} from epoch {start_epoch}, step {start_step}, global_step {global_step}")
    elif pending_action_path is not None:
        unwrapped_model = accelerator.unwrap_model(model)
        if accelerator.is_main_process:
            print(f"加载初始 action 权重: {pending_action_path}")
            unwrapped_model.pipe.load_action_ckpt(
                unwrapped_model.pipe.dit, pending_action_path, verbose=True
            )
        accelerator.wait_for_everyone()
        _broadcast_action_params(accelerator, unwrapped_model)
        _release_memory()

    for epoch_id in range(num_epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch_id+1}/{num_epochs}",
            disable=not accelerator.is_main_process  # 仅主进程显示进度条
        )
        

        for step_idx, data in enumerate(progress_bar):
            if epoch_id == start_epoch and step_idx < start_step:
                continue
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                # 计算loss（保持原有逻辑）
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)


                accelerator.backward(loss)

                
                optimizer.step()
                model_logger.on_step_end(
                    accelerator=accelerator,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    save_steps=save_steps,
                    metric=loss.item()
                )
                scheduler.step()

            # 8. 记录单步loss
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                step_loss = loss.detach().cpu().item()
                epoch_loss += step_loss
                # 调用ModelLogger的log_loss方法
                model_logger.log_loss(
                    loss=loss,
                    learning_rate=optimizer.param_groups[0]["lr"],
                    global_step=global_step
                )
                # 更新进度条显示
                progress_bar.set_postfix({
                    "step_loss": round(step_loss, 6),
                    "lr": round(optimizer.param_groups[0]["lr"], 8),
                    "global_step": global_step
                })
            accelerator.wait_for_everyone()

            global_step += 1
            model_logger.num_steps = global_step
            if global_step % 50 == 0:
                _release_memory()
        # 9. 记录epoch平均loss
        accelerator.wait_for_everyone()
        avg_epoch_loss = epoch_loss / len(dataloader) if len(dataloader) > 0 else 0
        if accelerator.is_main_process:
            avg_epoch_loss = epoch_loss / len(dataloader)
            model_logger.log_epoch_avg_loss(avg_loss=avg_epoch_loss, global_step=global_step)
            print(f"\nEpoch {epoch_id+1} | Average Loss: {avg_epoch_loss:.6f} | Global Step: {global_step}\n")
        accelerator.wait_for_everyone()
        model_logger.on_epoch_end(
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch_id=epoch_id,
            metric=avg_epoch_loss,
            save_optimizer=model_logger.save_optimizer
        )

    # 训练结束
    model_logger.on_training_end(
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        save_steps=save_steps
    )
    
def launch_data_process_task(
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    accelerator = Accelerator()
    model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in tqdm(enumerate(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data, return_inputs=True)
                torch.save(data, save_path)



def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--max_pixels", type=int, default=1280*720, help="Maximum number of pixels per frame, used for dynamic resolution..")
    parser.add_argument("--height", type=int, default=None, help="Height of images or videos. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--width", type=int, default=None, help="Width of images or videos. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames per video. Frames are sampled from the video prefix.")
    parser.add_argument("--data_file_keys", type=str, default="image,video", help="Data file keys in the metadata. Comma-separated.")
    parser.add_argument("--dataset_repeat", type=int, default=1, help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.")
    parser.add_argument("--audio_processor_config", type=str, default=None, help="Model ID with origin paths to the audio processor config, e.g., Wan-AI/Wan2.2-S2V-14B:wav2vec2-large-xlsr-53-english/")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt", type=str, default="pipe.dit.", help="Remove prefix in ckpt.")
    parser.add_argument("--trainable_models", type=str, default=None, help="Models to train, e.g., dit, vae, text_encoder.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument("--lora_target_modules", type=str, default="q,k,v,o,ffn.0,ffn.2", help="Which layers LoRA is added to.")
    parser.add_argument("--lora_rank", type=int, default=32, help="Rank of LoRA.")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to the LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint.")
    parser.add_argument("--extra_inputs", default=None, help="Additional model inputs, comma-separated.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true", help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--find_unused_parameters", default=False, action="store_true", help="Whether to find unused parameters in DDP.")
    parser.add_argument("--save_steps", type=int, default=None, help="Number of checkpoint saving invervals. If None, checkpoints will be saved every epoch.")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for data loading.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--train_only_action", type=bool, default=False, help="Only train action model")
    return parser



def flux_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--max_pixels", type=int, default=1024*1024, help="Maximum number of pixels per frame, used for dynamic resolution..")
    parser.add_argument("--height", type=int, default=None, help="Height of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--width", type=int, default=None, help="Width of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--data_file_keys", type=str, default="image", help="Data file keys in the metadata. Comma-separated.")
    parser.add_argument("--dataset_repeat", type=int, default=1, help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt", type=str, default="pipe.dit.", help="Remove prefix in ckpt.")
    parser.add_argument("--trainable_models", type=str, default=None, help="Models to train, e.g., dit, vae, text_encoder.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument("--lora_target_modules", type=str, default="q,k,v,o,ffn.0,ffn.2", help="Which layers LoRA is added to.")
    parser.add_argument("--lora_rank", type=int, default=32, help="Rank of LoRA.")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to the LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint.")
    parser.add_argument("--extra_inputs", default=None, help="Additional model inputs, comma-separated.")
    parser.add_argument("--align_to_opensource_format", default=False, action="store_true", help="Whether to align the lora format to opensource format. Only for DiT's LoRA.")
    parser.add_argument("--use_gradient_checkpointing", default=False, action="store_true", help="Whether to use gradient checkpointing.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true", help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--find_unused_parameters", default=False, action="store_true", help="Whether to find unused parameters in DDP.")
    parser.add_argument("--save_steps", type=int, default=None, help="Number of checkpoint saving invervals. If None, checkpoints will be saved every epoch.")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for data loading.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    return parser



def qwen_image_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--max_pixels", type=int, default=1024*1024, help="Maximum number of pixels per frame, used for dynamic resolution..")
    parser.add_argument("--height", type=int, default=None, help="Height of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--width", type=int, default=None, help="Width of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--data_file_keys", type=str, default="image", help="Data file keys in the metadata. Comma-separated.")
    parser.add_argument("--dataset_repeat", type=int, default=1, help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Paths to tokenizer.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt", type=str, default="pipe.dit.", help="Remove prefix in ckpt.")
    parser.add_argument("--trainable_models", type=str, default=None, help="Models to train, e.g., dit, vae, text_encoder.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument("--lora_target_modules", type=str, default="q,k,v,o,ffn.0,ffn.2", help="Which layers LoRA is added to.")
    parser.add_argument("--lora_rank", type=int, default=32, help="Rank of LoRA.")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to the LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint.")
    parser.add_argument("--extra_inputs", default=None, help="Additional model inputs, comma-separated.")
    parser.add_argument("--use_gradient_checkpointing", default=False, action="store_true", help="Whether to use gradient checkpointing.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true", help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--find_unused_parameters", default=False, action="store_true", help="Whether to find unused parameters in DDP.")
    parser.add_argument("--save_steps", type=int, default=None, help="Number of checkpoint saving invervals. If None, checkpoints will be saved every epoch.")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for data loading.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--processor_path", type=str, default=None, help="Path to the processor. If provided, the processor will be used for image editing.")
    parser.add_argument("--enable_fp8_training", default=False, action="store_true", help="Whether to enable FP8 training. Only available for LoRA training on a single GPU.")
    parser.add_argument("--task", type=str, default="sft", required=False, help="Task type.")
    return parser
