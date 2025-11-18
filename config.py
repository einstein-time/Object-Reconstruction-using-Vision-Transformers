import torch
from dataclasses import dataclass
from typing import Literal


@dataclass
class Config:
    data_dir: str = '/content/shapenet_subset'
    checkpoint_dir: str = '/content/drive/MyDrive/3d_reconstruction_checkpoints'
    output_dir: str = '/content/outputs'

    encoder_name: str = 'vit_base_patch16_224'
    hidden_dim: int = 768
    intermediate_dim: int = 384
    patch_size: int = 16
    image_size: int = 224
    num_patches: int = 196

    depth_decoder_layers: int = 4
    renderer_layers: int = 4
    renderer_hidden_dim: int = 256

    voxel_resolution: int = 32
    num_sampling_points: int = 48

    num_epochs: int = 25
    batch_size: int = 32
    learning_rate: float = 1e-4
    encoder_lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    accumulation_steps: int = 1
    gradient_clip_norm: float = 1.0

    reconstruction_weight: float = 1.0
    depth_weight: float = 0.5
    perceptual_weight: float = 0.3
    ssim_weight: float = 0.2

    num_inference_views: int = 16
    render_video: bool = True
    fps: int = 30

    num_workers: int = 4
    pin_memory: bool = True

    mixed_precision: bool = True
    gradient_checkpointing: bool = True
    empty_cache_every_n_steps: int = 10

    save_every_n_epochs: int = 3
    validate_every_n_epochs: int = 1

    num_target_views: int = 3

    freeze_encoder_layers: int = 8

    seed: int = 42

    def get_gpu_config(self, gpu_type: Literal['A100', 'T4', 'auto'] = 'auto'):
        if gpu_type == 'auto':
            if torch.cuda.is_available():
                total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                if total_memory > 30:
                    gpu_type = 'A100'
                else:
                    gpu_type = 'T4'
            else:
                gpu_type = 'T4'

        if gpu_type == 'A100':
            self.batch_size = 32
            self.num_sampling_points = 48
            self.voxel_resolution = 32
            self.accumulation_steps = 1
        elif gpu_type == 'T4':
            self.batch_size = 8
            self.num_sampling_points = 32
            self.voxel_resolution = 24
            self.accumulation_steps = 4

        return self
