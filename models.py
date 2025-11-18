import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Tuple, Optional, Dict
import math


class VisionTransformerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.vit = timm.create_model(
            config.encoder_name,
            pretrained=True,
            num_classes=0
        )

        if config.freeze_encoder_layers > 0:
            for i, block in enumerate(self.vit.blocks):
                if i < config.freeze_encoder_layers:
                    for param in block.parameters():
                        param.requires_grad = False

        self.hidden_dim = config.hidden_dim
        self.num_patches = config.num_patches

        if hasattr(self.vit, 'num_features'):
            vit_dim = self.vit.num_features
        else:
            vit_dim = config.hidden_dim

        if vit_dim != config.hidden_dim:
            self.feature_proj = nn.Linear(vit_dim, config.hidden_dim)
        else:
            self.feature_proj = nn.Identity()

        self.intermediate_proj = nn.Linear(config.hidden_dim, config.intermediate_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = x.shape[0]

        if hasattr(self.vit, 'forward_features'):
            features = self.vit.forward_features(x)
        else:
            features = self.vit(x)

        if len(features.shape) == 2:
            global_features = features
            patch_features = features.unsqueeze(1).repeat(1, self.num_patches, 1)
        else:
            if features.shape[1] == self.num_patches + 1:
                global_features = features[:, 0]
                patch_features = features[:, 1:]
            else:
                patch_features = features
                global_features = patch_features.mean(dim=1)

        global_features = self.feature_proj(global_features)
        patch_features = self.feature_proj(patch_features)

        intermediate_features = self.intermediate_proj(patch_features)

        return {
            'global': global_features,
            'patches': patch_features,
            'intermediate': intermediate_features
        }


class DepthPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=config.hidden_dim,
                nhead=8,
                dim_feedforward=config.hidden_dim * 4,
                dropout=0.1,
                batch_first=True
            )
            for _ in range(config.depth_decoder_layers)
        ])

        self.depth_query = nn.Parameter(torch.randn(1, config.num_patches, config.hidden_dim))

        self.upsample_blocks = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(config.hidden_dim, config.hidden_dim // 2, 4, 2, 1),
                nn.GroupNorm(32, config.hidden_dim // 2),
                nn.GELU(),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(config.hidden_dim // 2, config.hidden_dim // 4, 4, 2, 1),
                nn.GroupNorm(16, config.hidden_dim // 4),
                nn.GELU(),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(config.hidden_dim // 4, config.hidden_dim // 8, 4, 2, 1),
                nn.GroupNorm(8, config.hidden_dim // 8),
                nn.GELU(),
            ),
        ])

        self.final_conv = nn.Conv2d(config.hidden_dim // 8, 1, 3, 1, 1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, encoder_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = encoder_features['patches'].shape[0]

        depth_query = self.depth_query.expand(B, -1, -1)

        x = depth_query
        for layer in self.decoder_layers:
            x = layer(x, encoder_features['patches'])

        patch_size = int(math.sqrt(self.config.num_patches))
        x = x.transpose(1, 2).reshape(B, self.config.hidden_dim, patch_size, patch_size)

        for upsample in self.upsample_blocks:
            x = upsample(x)

        depth_map = self.final_conv(x)
        depth_map = self.sigmoid(depth_map)

        return depth_map


class FeatureVolume3D(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.resolution = config.voxel_resolution

        self.feature_aggregator = nn.Sequential(
            nn.Linear(config.intermediate_dim + 3, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )

        self.volume_encoder = nn.Sequential(
            nn.Conv3d(config.hidden_dim, config.hidden_dim, 3, 1, 1),
            nn.GroupNorm(32, config.hidden_dim),
            nn.GELU(),
            nn.Conv3d(config.hidden_dim, config.hidden_dim, 3, 1, 1),
        )

    def backproject_features(
        self,
        features: torch.Tensor,
        depth_map: torch.Tensor
    ) -> torch.Tensor:
        B, C, H, W = features.shape

        y_coords, x_coords = torch.meshgrid(
            torch.linspace(-1, 1, H, device=features.device),
            torch.linspace(-1, 1, W, device=features.device),
            indexing='ij'
        )

        depth_normalized = depth_map.squeeze(1)

        z_coords = (depth_normalized - 0.5) * 2

        coords_3d = torch.stack([
            x_coords.unsqueeze(0).expand(B, -1, -1),
            y_coords.unsqueeze(0).expand(B, -1, -1),
            z_coords
        ], dim=-1)

        features_flat = features.reshape(B, C, -1).permute(0, 2, 1)
        coords_flat = coords_3d.reshape(B, -1, 3)

        features_with_coords = torch.cat([features_flat, coords_flat], dim=-1)

        return features_with_coords, coords_flat

    def create_volume(
        self,
        features_with_coords: torch.Tensor,
        coords: torch.Tensor
    ) -> torch.Tensor:
        B = features_with_coords.shape[0]

        aggregated = self.feature_aggregator(features_with_coords)

        volume = torch.zeros(
            B, self.config.hidden_dim, self.resolution, self.resolution, self.resolution,
            device=features_with_coords.device
        )

        coords_normalized = (coords + 1) / 2
        coords_idx = (coords_normalized * (self.resolution - 1)).long()
        coords_idx = torch.clamp(coords_idx, 0, self.resolution - 1)

        for b in range(B):
            for i in range(coords.shape[1]):
                x, y, z = coords_idx[b, i, 0], coords_idx[b, i, 1], coords_idx[b, i, 2]
                volume[b, :, z, y, x] = aggregated[b, i]

        volume = self.volume_encoder(volume)

        return volume

    def forward(
        self,
        encoder_features: Dict[str, torch.Tensor],
        depth_map: torch.Tensor
    ) -> torch.Tensor:
        B = depth_map.shape[0]

        patch_size = int(math.sqrt(self.config.num_patches))
        features_2d = encoder_features['intermediate'].transpose(1, 2).reshape(
            B, self.config.intermediate_dim, patch_size, patch_size
        )

        features_2d_up = F.interpolate(
            features_2d,
            size=(self.config.image_size, self.config.image_size),
            mode='bilinear',
            align_corners=False
        )

        features_with_coords, coords = self.backproject_features(features_2d_up, depth_map)

        volume = self.create_volume(features_with_coords, coords)

        return volume


class NeuralRenderer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.ray_encoder = nn.Sequential(
            nn.Linear(6, config.renderer_hidden_dim),
            nn.GELU(),
            nn.Linear(config.renderer_hidden_dim, config.renderer_hidden_dim),
        )

        self.feature_processor = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.hidden_dim + config.renderer_hidden_dim, config.renderer_hidden_dim),
                nn.GELU(),
                nn.Linear(config.renderer_hidden_dim, config.renderer_hidden_dim),
            )
            for _ in range(config.renderer_layers)
        ])

        self.rgb_head = nn.Sequential(
            nn.Linear(config.renderer_hidden_dim, config.renderer_hidden_dim // 2),
            nn.GELU(),
            nn.Linear(config.renderer_hidden_dim // 2, 3),
            nn.Sigmoid()
        )

        self.density_head = nn.Sequential(
            nn.Linear(config.renderer_hidden_dim, config.renderer_hidden_dim // 2),
            nn.GELU(),
            nn.Linear(config.renderer_hidden_dim // 2, 1),
            nn.Softplus()
        )

    def sample_along_rays(
        self,
        volume: torch.Tensor,
        ray_origins: torch.Tensor,
        ray_directions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, D, H, W = volume.shape
        num_rays = ray_origins.shape[1]

        t_vals = torch.linspace(0, 1, self.config.num_sampling_points, device=volume.device)
        z_vals = 0.5 + 1.5 * t_vals
        z_vals = z_vals.unsqueeze(0).unsqueeze(0).expand(B, num_rays, -1)

        points = ray_origins.unsqueeze(2) + ray_directions.unsqueeze(2) * z_vals.unsqueeze(3)

        points_normalized = (points + 2) / 4

        points_flat = points_normalized.reshape(B, -1, 3)

        grid = points_flat * 2 - 1
        grid = grid.view(B, num_rays, self.config.num_sampling_points, 1, 3)

        volume_expanded = volume.unsqueeze(1).expand(-1, num_rays, -1, -1, -1, -1)
        volume_reshaped = volume_expanded.reshape(
            B * num_rays, volume.shape[1], D, H, W
        )

        grid_reshaped = grid.reshape(B * num_rays, self.config.num_sampling_points, 1, 1, 3)

        sampled_features = F.grid_sample(
            volume_reshaped,
            grid_reshaped,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )

        sampled_features = sampled_features.squeeze(-1).squeeze(-1)
        sampled_features = sampled_features.reshape(
            B, num_rays, volume.shape[1], self.config.num_sampling_points
        )
        sampled_features = sampled_features.permute(0, 1, 3, 2)

        return sampled_features, z_vals

    def volume_rendering(
        self,
        features: torch.Tensor,
        ray_directions: torch.Tensor,
        z_vals: torch.Tensor
    ) -> torch.Tensor:
        B, num_rays, num_samples, C = features.shape

        ray_dir_encoded = self.ray_encoder(
            torch.cat([ray_directions, torch.zeros_like(ray_directions)], dim=-1)
        )
        ray_dir_encoded = ray_dir_encoded.unsqueeze(2).expand(-1, -1, num_samples, -1)

        x = torch.cat([features, ray_dir_encoded], dim=-1)

        for layer in self.feature_processor:
            x = layer(x) + x

        rgb = self.rgb_head(x)
        density = self.density_head(x)

        dists = z_vals[:, :, 1:] - z_vals[:, :, :-1]
        dists = torch.cat([dists, dists[:, :, -1:]], dim=2)

        alpha = 1.0 - torch.exp(-density.squeeze(-1) * dists)

        transmittance = torch.cumprod(
            torch.cat([torch.ones_like(alpha[:, :, :1]), 1.0 - alpha[:, :, :-1] + 1e-10], dim=2),
            dim=2
        )

        weights = alpha * transmittance

        rendered_rgb = (weights.unsqueeze(-1) * rgb).sum(dim=2)

        return rendered_rgb

    def generate_rays(
        self,
        H: int,
        W: int,
        camera_pose: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = camera_pose.shape[0]

        y_coords, x_coords = torch.meshgrid(
            torch.linspace(-1, 1, H, device=camera_pose.device),
            torch.linspace(-1, 1, W, device=camera_pose.device),
            indexing='ij'
        )

        focal_length = 1.5

        ray_directions_cam = torch.stack([
            x_coords,
            -y_coords,
            -torch.ones_like(x_coords) * focal_length
        ], dim=-1)

        ray_directions_cam = ray_directions_cam / ray_directions_cam.norm(dim=-1, keepdim=True)

        ray_directions_cam_flat = ray_directions_cam.reshape(-1, 3).unsqueeze(0).expand(B, -1, -1)

        rotation = camera_pose[:, :3, :3]

        ray_directions = torch.bmm(ray_directions_cam_flat, rotation.transpose(1, 2))

        ray_origins = camera_pose[:, :3, 3].unsqueeze(1).expand(-1, ray_directions.shape[1], -1)

        return ray_origins, ray_directions

    def forward(
        self,
        volume: torch.Tensor,
        camera_pose: torch.Tensor
    ) -> torch.Tensor:
        B = volume.shape[0]
        num_poses = camera_pose.shape[1] if len(camera_pose.shape) == 4 else 1

        if len(camera_pose.shape) == 3:
            camera_pose = camera_pose.unsqueeze(1)

        all_rendered = []

        for i in range(num_poses):
            pose = camera_pose[:, i]

            ray_origins, ray_directions = self.generate_rays(
                self.config.image_size,
                self.config.image_size,
                pose
            )

            sampled_features, z_vals = self.sample_along_rays(volume, ray_origins, ray_directions)

            rendered = self.volume_rendering(sampled_features, ray_directions, z_vals)

            rendered = rendered.reshape(B, self.config.image_size, self.config.image_size, 3)
            rendered = rendered.permute(0, 3, 1, 2)

            all_rendered.append(rendered)

        if num_poses == 1:
            return all_rendered[0]
        else:
            return torch.stack(all_rendered, dim=1)


class SingleImage3DReconstruction(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.encoder = VisionTransformerEncoder(config)
        self.depth_predictor = DepthPredictor(config)
        self.volume_builder = FeatureVolume3D(config)
        self.renderer = NeuralRenderer(config)

    def forward(
        self,
        input_image: torch.Tensor,
        camera_poses: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        encoder_features = self.encoder(input_image)

        depth_map = self.depth_predictor(encoder_features)

        volume = self.volume_builder(encoder_features, depth_map)

        if camera_poses is not None:
            rendered_images = self.renderer(volume, camera_poses)
        else:
            rendered_images = None

        return {
            'rendered_images': rendered_images,
            'depth_map': depth_map,
            'encoder_features': encoder_features,
            'volume': volume
        }
