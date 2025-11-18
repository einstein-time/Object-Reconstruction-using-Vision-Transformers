import torch
import numpy as np
import random
import os
from pathlib import Path


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_gpu_info():
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {device_name}")
        print(f"Total Memory: {total_memory:.2f} GB")

        return {
            'name': device_name,
            'memory_gb': total_memory,
            'available': True
        }
    else:
        print("No GPU available")
        return {
            'available': False
        }


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")

    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def format_time(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def check_memory_usage():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        max_allocated = torch.cuda.max_memory_allocated() / 1e9

        print(f"Memory allocated: {allocated:.2f} GB")
        print(f"Memory reserved: {reserved:.2f} GB")
        print(f"Max memory allocated: {max_allocated:.2f} GB")

        return {
            'allocated_gb': allocated,
            'reserved_gb': reserved,
            'max_allocated_gb': max_allocated
        }

    return None


def clear_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def create_directory_structure(base_dir: str):
    base_path = Path(base_dir)

    dirs = [
        'checkpoints',
        'outputs',
        'outputs/visualizations',
        'outputs/videos',
        'outputs/point_clouds',
        'data',
        'logs'
    ]

    for dir_name in dirs:
        (base_path / dir_name).mkdir(parents=True, exist_ok=True)

    print(f"Created directory structure at {base_dir}")


def save_config(config, save_path: str):
    import json

    config_dict = config.__dict__

    with open(save_path, 'w') as f:
        json.dump(config_dict, f, indent=2)

    print(f"Saved configuration to {save_path}")


def load_config(config_path: str):
    import json
    from config import Config

    with open(config_path, 'r') as f:
        config_dict = json.load(f)

    config = Config()

    for key, value in config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return config
