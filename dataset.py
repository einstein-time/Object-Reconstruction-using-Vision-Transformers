import os
import zipfile
import requests
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import json


class ShapeNetDownloader:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.urls = {
            'primary': 'https://huggingface.co/datasets/tiange/Cap3D/resolve/main/misc/shapenet_renders.zip',
            'backup': 'https://drive.google.com/uc?id=1Z9L0eWXBqKFj8sJQjQVxnJj0qL9cR3nM',
        }

    def download_from_url(self, url: str, dest_path: Path, chunk_size: int = 8192) -> bool:
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            with open(dest_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc='Downloading') as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            return True
        except Exception as e:
            print(f"Download failed: {e}")
            if dest_path.exists():
                dest_path.unlink()
            return False

    def extract_zip(self, zip_path: Path, extract_to: Path) -> bool:
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
            return True
        except Exception as e:
            print(f"Extraction failed: {e}")
            return False

    def download_dataset(self, max_retries: int = 3) -> bool:
        zip_path = self.data_dir / 'shapenet_renders.zip'

        if (self.data_dir / 'train').exists():
            print("Dataset already exists")
            return True

        for source_name, url in self.urls.items():
            print(f"Attempting download from {source_name}...")
            for attempt in range(max_retries):
                print(f"Attempt {attempt + 1}/{max_retries}")

                if self.download_from_url(url, zip_path):
                    print("Download successful, extracting...")
                    if self.extract_zip(zip_path, self.data_dir):
                        print("Extraction successful")
                        zip_path.unlink()
                        return True

        print("\nAll download attempts failed.")
        print("Manual download instructions:")
        print("1. Download ShapeNet renders from https://shapenet.org")
        print("2. Extract to:", self.data_dir)
        print("3. Organize as: train/object_id/view_*.png")
        return False

    def create_synthetic_dataset(self, num_objects: int = 100, num_views: int = 24):
        print("Creating synthetic dataset for testing...")

        for split in ['train', 'val', 'test']:
            split_dir = self.data_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)

            n_objects = num_objects if split == 'train' else num_objects // 5

            for obj_idx in tqdm(range(n_objects), desc=f'Creating {split}'):
                obj_dir = split_dir / f'object_{obj_idx:04d}'
                obj_dir.mkdir(exist_ok=True)

                for view_idx in range(num_views):
                    img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                    img_pil = Image.fromarray(img)
                    img_pil.save(obj_dir / f'view_{view_idx:03d}.png')

                metadata = {
                    'object_id': f'object_{obj_idx:04d}',
                    'num_views': num_views,
                    'category': 'chair'
                }
                with open(obj_dir / 'metadata.json', 'w') as f:
                    json.dump(metadata, f)

        print("Synthetic dataset created")
        return True


class MultiViewDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        image_size: int = 224,
        num_target_views: int = 3,
        num_total_views: int = 24,
        augment: bool = True
    ):
        self.data_dir = Path(data_dir) / split
        self.split = split
        self.image_size = image_size
        self.num_target_views = num_target_views
        self.num_total_views = num_total_views
        self.augment = augment and split == 'train'

        self.object_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])

        if len(self.object_dirs) == 0:
            raise ValueError(f"No objects found in {self.data_dir}")

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.augment_transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomHorizontalFlip(p=0.5),
        ])

    def __len__(self) -> int:
        return len(self.object_dirs)

    def load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert('RGB')

        if self.augment:
            img = self.augment_transform(img)

        return self.transform(img)

    def get_camera_pose(self, view_idx: int, reference_idx: int) -> torch.Tensor:
        angle_current = (view_idx / self.num_total_views) * 2 * np.pi
        angle_reference = (reference_idx / self.num_total_views) * 2 * np.pi

        relative_angle = angle_current - angle_reference

        pose = torch.eye(4)
        pose[0, 0] = np.cos(relative_angle)
        pose[0, 2] = np.sin(relative_angle)
        pose[2, 0] = -np.sin(relative_angle)
        pose[2, 2] = np.cos(relative_angle)

        return pose

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        obj_dir = self.object_dirs[idx]

        image_files = sorted(list(obj_dir.glob('view_*.png')) or list(obj_dir.glob('*.png')))

        if len(image_files) < self.num_target_views + 1:
            image_files = image_files * ((self.num_target_views + 2) // len(image_files))

        if self.split == 'train':
            view_indices = np.random.choice(len(image_files), self.num_target_views + 1, replace=False)
        else:
            view_indices = np.linspace(0, len(image_files) - 1, self.num_target_views + 1, dtype=int)

        input_idx = view_indices[0]
        target_indices = view_indices[1:]

        input_image = self.load_image(image_files[input_idx])

        target_images = torch.stack([self.load_image(image_files[i]) for i in target_indices])

        camera_poses = torch.stack([self.get_camera_pose(i, input_idx) for i in target_indices])

        depth_map = torch.zeros(1, self.image_size, self.image_size)

        return {
            'input_image': input_image,
            'target_images': target_images,
            'camera_poses': camera_poses,
            'depth_map': depth_map,
            'object_id': obj_dir.name,
            'input_view_idx': input_idx,
            'target_view_indices': target_indices.tolist()
        }


def create_dataloaders(config) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = MultiViewDataset(
        data_dir=config.data_dir,
        split='train',
        image_size=config.image_size,
        num_target_views=config.num_target_views,
        augment=True
    )

    val_dataset = MultiViewDataset(
        data_dir=config.data_dir,
        split='val',
        image_size=config.image_size,
        num_target_views=config.num_target_views,
        augment=False
    )

    test_dataset = MultiViewDataset(
        data_dir=config.data_dir,
        split='test',
        image_size=config.image_size,
        num_target_views=config.num_target_views,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )

    return train_loader, val_loader, test_loader
