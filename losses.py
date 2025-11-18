import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Optional
import lpips


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_network = lpips.LPIPS(net='vgg')
        for param in self.loss_network.parameters():
            param.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            target = F.interpolate(target, size=pred.shape[2:], mode='bilinear', align_corners=False)

        if pred.dim() == 5:
            B, N, C, H, W = pred.shape
            pred = pred.reshape(B * N, C, H, W)
            target = target.reshape(B * N, C, H, W)

        pred = pred * 2 - 1
        target = target * 2 - 1

        loss = self.loss_network(pred, target)
        return loss.mean()


class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, reduction: str = 'mean'):
        super().__init__()
        self.window_size = window_size
        self.reduction = reduction

        self.register_buffer('window', self._create_window(window_size, 3))

    def _create_window(self, window_size: int, num_channels: int) -> torch.Tensor:
        def gaussian(window_size, sigma):
            gauss = torch.tensor([
                -(x - window_size // 2) ** 2 / (2 * sigma ** 2)
                for x in range(window_size)
            ])
            gauss = torch.exp(gauss)
            return gauss / gauss.sum()

        _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float()
        window = _2D_window.unsqueeze(0).unsqueeze(0)
        window = window.expand(num_channels, 1, window_size, window_size).contiguous()
        return window

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            target = F.interpolate(target, size=pred.shape[2:], mode='bilinear', align_corners=False)

        if pred.dim() == 5:
            B, N, C, H, W = pred.shape
            pred = pred.reshape(B * N, C, H, W)
            target = target.reshape(B * N, C, H, W)

        C = pred.shape[1]

        if self.window.shape[0] != C:
            window = self._create_window(self.window_size, C).to(pred.device)
            self.register_buffer('window', window)

        mu1 = F.conv2d(pred, self.window, padding=self.window_size // 2, groups=C)
        mu2 = F.conv2d(target, self.window, padding=self.window_size // 2, groups=C)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, self.window, padding=self.window_size // 2, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(target * target, self.window, padding=self.window_size // 2, groups=C) - mu2_sq
        sigma12 = F.conv2d(pred * target, self.window, padding=self.window_size // 2, groups=C) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if self.reduction == 'mean':
            return 1 - ssim_map.mean()
        elif self.reduction == 'sum':
            return 1 - ssim_map.sum()
        else:
            return 1 - ssim_map


class DepthLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def scale_invariant_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(pred)

        diff = torch.log(pred + 1e-6) - torch.log(target + 1e-6)

        diff_masked = diff * mask
        num_pixels = mask.sum() + 1e-6

        scale_inv_loss = (diff_masked ** 2).sum() / num_pixels - \
                        (diff_masked.sum() ** 2) / (num_pixels ** 2)

        return scale_inv_loss

    def gradient_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred_grad_x = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
        pred_grad_y = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])

        target_grad_x = torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:])
        target_grad_y = torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :])

        grad_loss = (pred_grad_x - target_grad_x).abs().mean() + \
                   (pred_grad_y - target_grad_y).abs().mean()

        return grad_loss

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        si_loss = self.scale_invariant_loss(pred, target, mask)
        grad_loss = self.gradient_loss(pred, target)

        return si_loss + 0.5 * grad_loss


class ReconstructionLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.mse = nn.MSELoss()
        self.perceptual = PerceptualLoss()
        self.ssim = SSIMLoss()
        self.depth_loss = DepthLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        losses = {}

        if outputs['rendered_images'] is not None and targets['target_images'] is not None:
            rendered = outputs['rendered_images']
            target = targets['target_images']

            mse_loss = self.mse(rendered, target)
            losses['mse'] = mse_loss * self.config.reconstruction_weight

            try:
                perceptual_loss = self.perceptual(rendered, target)
                losses['perceptual'] = perceptual_loss * self.config.perceptual_weight
            except Exception:
                losses['perceptual'] = torch.tensor(0.0, device=rendered.device)

            try:
                ssim_loss = self.ssim(rendered, target)
                losses['ssim'] = ssim_loss * self.config.ssim_weight
            except Exception:
                losses['ssim'] = torch.tensor(0.0, device=rendered.device)

        if outputs['depth_map'] is not None and targets.get('depth_map') is not None:
            depth_pred = outputs['depth_map']
            depth_target = targets['depth_map']

            if depth_target.sum() > 0:
                depth_l = self.depth_loss(depth_pred, depth_target)
                losses['depth'] = depth_l * self.config.depth_weight
            else:
                depth_smoothness = self.depth_loss.gradient_loss(
                    depth_pred,
                    torch.zeros_like(depth_pred)
                )
                losses['depth'] = depth_smoothness * self.config.depth_weight * 0.1

        total_loss = sum(losses.values())
        losses['total'] = total_loss

        return losses


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor
) -> Dict[str, float]:
    with torch.no_grad():
        if pred.dim() == 5:
            B, N, C, H, W = pred.shape
            pred = pred.reshape(B * N, C, H, W)
            target = target.reshape(B * N, C, H, W)

        mse = F.mse_loss(pred, target)
        psnr = 10 * torch.log10(1.0 / (mse + 1e-8))

        ssim_loss = SSIMLoss()
        ssim = 1 - ssim_loss(pred, target)

        metrics = {
            'psnr': psnr.item(),
            'ssim': ssim.item(),
            'mse': mse.item()
        }

    return metrics
