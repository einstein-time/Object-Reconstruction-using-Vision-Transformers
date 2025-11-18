import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import os
from pathlib import Path
from typing import Dict, Tuple, Optional
import json
import numpy as np

from models import SingleImage3DReconstruction
from losses import ReconstructionLoss, compute_metrics
from dataset import create_dataloaders


class Trainer:
    def __init__(self, config, model: SingleImage3DReconstruction):
        self.config = config
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model.to(self.device)

        self.criterion = ReconstructionLoss(config).to(self.device)

        encoder_params = []
        other_params = []
        for name, param in model.named_parameters():
            if 'encoder' in name:
                encoder_params.append(param)
            else:
                other_params.append(param)

        self.optimizer = AdamW([
            {'params': encoder_params, 'lr': config.encoder_lr},
            {'params': other_params, 'lr': config.learning_rate}
        ], weight_decay=config.weight_decay)

        self.scaler = GradScaler(enabled=config.mixed_precision)

        self.scheduler = None

        self.current_epoch = 0
        self.best_psnr = 0.0
        self.train_losses = []
        self.val_metrics = []

        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    def setup_scheduler(self, num_training_steps: int):
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_training_steps,
            eta_min=1e-6
        )

        for _ in range(self.config.warmup_steps):
            if self.scheduler is not None:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = param_group['lr'] * 0.1

    def train_epoch(self, train_loader) -> Dict[str, float]:
        self.model.train()

        epoch_losses = {
            'total': [],
            'mse': [],
            'perceptual': [],
            'ssim': [],
            'depth': []
        }

        progress_bar = tqdm(train_loader, desc=f'Epoch {self.current_epoch + 1}/{self.config.num_epochs}')

        for batch_idx, batch in enumerate(progress_bar):
            input_image = batch['input_image'].to(self.device)
            target_images = batch['target_images'].to(self.device)
            camera_poses = batch['camera_poses'].to(self.device)
            depth_map = batch['depth_map'].to(self.device)

            with autocast(enabled=self.config.mixed_precision):
                outputs = self.model(input_image, camera_poses)

                targets = {
                    'target_images': target_images,
                    'depth_map': depth_map
                }

                losses = self.criterion(outputs, targets)

                loss = losses['total'] / self.config.accumulation_steps

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.config.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip_norm
                )

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                if self.scheduler is not None:
                    if self.current_epoch == 0 and batch_idx < self.config.warmup_steps:
                        warmup_factor = (batch_idx + 1) / self.config.warmup_steps
                        for i, param_group in enumerate(self.optimizer.param_groups):
                            base_lr = self.config.encoder_lr if i == 0 else self.config.learning_rate
                            param_group['lr'] = base_lr * warmup_factor
                    else:
                        self.scheduler.step()

            for key in epoch_losses.keys():
                if key in losses:
                    epoch_losses[key].append(losses[key].item())

            progress_bar.set_postfix({
                'loss': losses['total'].item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })

            if batch_idx % self.config.empty_cache_every_n_steps == 0:
                torch.cuda.empty_cache()

        avg_losses = {k: np.mean(v) if v else 0.0 for k, v in epoch_losses.items()}

        return avg_losses

    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        self.model.eval()

        all_metrics = {
            'psnr': [],
            'ssim': [],
            'mse': [],
            'loss': []
        }

        progress_bar = tqdm(val_loader, desc='Validation')

        for batch in progress_bar:
            input_image = batch['input_image'].to(self.device)
            target_images = batch['target_images'].to(self.device)
            camera_poses = batch['camera_poses'].to(self.device)
            depth_map = batch['depth_map'].to(self.device)

            outputs = self.model(input_image, camera_poses)

            targets = {
                'target_images': target_images,
                'depth_map': depth_map
            }

            losses = self.criterion(outputs, targets)
            all_metrics['loss'].append(losses['total'].item())

            if outputs['rendered_images'] is not None:
                metrics = compute_metrics(
                    outputs['rendered_images'],
                    target_images
                )

                for key in ['psnr', 'ssim', 'mse']:
                    if key in metrics:
                        all_metrics[key].append(metrics[key])

        avg_metrics = {k: np.mean(v) if v else 0.0 for k, v in all_metrics.items()}

        return avg_metrics

    def save_checkpoint(
        self,
        filename: str = 'checkpoint.pth',
        is_best: bool = False
    ):
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict(),
            'best_psnr': self.best_psnr,
            'config': self.config.__dict__,
            'train_losses': self.train_losses,
            'val_metrics': self.val_metrics
        }

        checkpoint_path = Path(self.config.checkpoint_dir) / filename
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            best_path = Path(self.config.checkpoint_dir) / 'best_model.pth'
            torch.save(checkpoint, best_path)

    def load_checkpoint(self, checkpoint_path: str) -> bool:
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            if checkpoint.get('scheduler_state_dict') and self.scheduler:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            if checkpoint.get('scaler_state_dict'):
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

            self.current_epoch = checkpoint['epoch']
            self.best_psnr = checkpoint.get('best_psnr', 0.0)
            self.train_losses = checkpoint.get('train_losses', [])
            self.val_metrics = checkpoint.get('val_metrics', [])

            print(f"Loaded checkpoint from epoch {self.current_epoch}")
            return True

        except FileNotFoundError:
            print(f"No checkpoint found at {checkpoint_path}")
            return False
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return False

    def train(self, train_loader, val_loader):
        num_training_steps = len(train_loader) * self.config.num_epochs
        self.setup_scheduler(num_training_steps)

        print(f"Starting training for {self.config.num_epochs} epochs")
        print(f"Training on device: {self.device}")
        print(f"Total training steps: {num_training_steps}")

        for epoch in range(self.current_epoch, self.config.num_epochs):
            self.current_epoch = epoch

            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"{'='*50}")

            train_losses = self.train_epoch(train_loader)
            self.train_losses.append(train_losses)

            print(f"\nTraining Losses:")
            for key, value in train_losses.items():
                print(f"  {key}: {value:.4f}")

            if (epoch + 1) % self.config.validate_every_n_epochs == 0:
                val_metrics = self.validate(val_loader)
                self.val_metrics.append(val_metrics)

                print(f"\nValidation Metrics:")
                for key, value in val_metrics.items():
                    print(f"  {key}: {value:.4f}")

                is_best = val_metrics['psnr'] > self.best_psnr
                if is_best:
                    self.best_psnr = val_metrics['psnr']
                    print(f"\nNew best PSNR: {self.best_psnr:.2f}")

                if (epoch + 1) % self.config.save_every_n_epochs == 0 or is_best:
                    self.save_checkpoint(
                        filename=f'checkpoint_epoch_{epoch+1}.pth',
                        is_best=is_best
                    )

        print("\nTraining completed!")
        print(f"Best PSNR: {self.best_psnr:.2f}")

        self.save_training_history()

    def save_training_history(self):
        history = {
            'train_losses': self.train_losses,
            'val_metrics': self.val_metrics,
            'best_psnr': self.best_psnr,
            'final_epoch': self.current_epoch
        }

        history_path = Path(self.config.output_dir) / 'training_history.json'

        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            return obj

        serializable_history = {
            k: convert_to_serializable(v) for k, v in history.items()
        }

        with open(history_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)


def main():
    from config import Config

    config = Config()
    config = config.get_gpu_config('auto')

    print("Configuration:")
    for key, value in config.__dict__.items():
        print(f"  {key}: {value}")

    train_loader, val_loader, test_loader = create_dataloaders(config)

    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_loader.dataset)}")
    print(f"  Val: {len(val_loader.dataset)}")
    print(f"  Test: {len(test_loader.dataset)}")

    model = SingleImage3DReconstruction(config)

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel parameters:")
    print(f"  Total: {num_params:,}")
    print(f"  Trainable: {num_trainable:,}")

    trainer = Trainer(config, model)

    checkpoint_path = Path(config.checkpoint_dir) / 'best_model.pth'
    if checkpoint_path.exists():
        print(f"\nFound existing checkpoint, loading...")
        trainer.load_checkpoint(str(checkpoint_path))

    trainer.train(train_loader, val_loader)


if __name__ == '__main__':
    main()
