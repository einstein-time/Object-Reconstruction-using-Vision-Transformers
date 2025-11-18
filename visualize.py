import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import cv2
from pathlib import Path
from typing import List, Optional, Tuple
import imageio
from PIL import Image
from torchvision import transforms


def denormalize_image(img: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    if img.is_cuda:
        mean = mean.cuda()
        std = std.cuda()

    img = img * std + mean
    img = torch.clamp(img, 0, 1)

    img_np = img.cpu().numpy().transpose(1, 2, 0)

    return (img_np * 255).astype(np.uint8)


def visualize_depth_map(
    depth_map: torch.Tensor,
    colormap: str = 'turbo'
) -> np.ndarray:
    if isinstance(depth_map, torch.Tensor):
        depth_np = depth_map.squeeze().cpu().numpy()
    else:
        depth_np = depth_map.squeeze()

    depth_normalized = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)

    cmap = cm.get_cmap(colormap)
    depth_colored = cmap(depth_normalized)

    depth_colored = (depth_colored[:, :, :3] * 255).astype(np.uint8)

    return depth_colored


def create_visualization_grid(
    input_image: torch.Tensor,
    depth_map: torch.Tensor,
    novel_views: torch.Tensor,
    save_path: Optional[str] = None,
    title: str = "3D Reconstruction Results"
) -> np.ndarray:
    input_img = denormalize_image(input_image)
    depth_img = visualize_depth_map(depth_map)

    num_views = novel_views.shape[0]
    grid_size = int(np.ceil(np.sqrt(num_views)))

    fig = plt.figure(figsize=(20, 20))

    plt.subplot(grid_size + 2, grid_size, 1)
    plt.imshow(input_img)
    plt.title('Input Image', fontsize=12)
    plt.axis('off')

    plt.subplot(grid_size + 2, grid_size, 2)
    plt.imshow(depth_img)
    plt.title('Predicted Depth', fontsize=12)
    plt.axis('off')

    for i in range(num_views):
        view_img = denormalize_image(novel_views[i])

        plt.subplot(grid_size + 2, grid_size, grid_size + 1 + i)
        plt.imshow(view_img)
        plt.title(f'View {i+1}', fontsize=10)
        plt.axis('off')

    plt.suptitle(title, fontsize=16, y=0.98)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved visualization to {save_path}")

    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close()

    return img


def create_side_by_side_comparison(
    input_image: torch.Tensor,
    target_images: torch.Tensor,
    rendered_images: torch.Tensor,
    save_path: Optional[str] = None
) -> np.ndarray:
    num_views = min(target_images.shape[0], rendered_images.shape[0])

    fig, axes = plt.subplots(num_views, 3, figsize=(15, 5 * num_views))

    if num_views == 1:
        axes = axes.reshape(1, -1)

    input_img = denormalize_image(input_image)

    for i in range(num_views):
        target_img = denormalize_image(target_images[i])
        rendered_img = denormalize_image(rendered_images[i])

        axes[i, 0].imshow(input_img)
        axes[i, 0].set_title('Input')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(target_img)
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')

        axes[i, 2].imshow(rendered_img)
        axes[i, 2].set_title('Rendered')
        axes[i, 2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close()

    return img


def create_rotation_video(
    novel_views: List[np.ndarray],
    save_path: str,
    fps: int = 30,
    loop: bool = True
):
    if loop:
        novel_views = novel_views + novel_views[::-1]

    with imageio.get_writer(save_path, fps=fps, codec='libx264', quality=8) as writer:
        for view in novel_views:
            writer.append_data(view)

    print(f"Saved rotation video to {save_path}")


def create_rotation_gif(
    novel_views: List[np.ndarray],
    save_path: str,
    duration: float = 0.1,
    loop: int = 0
):
    pil_images = [Image.fromarray(view) for view in novel_views]

    pil_images[0].save(
        save_path,
        save_all=True,
        append_images=pil_images[1:],
        duration=int(duration * 1000),
        loop=loop
    )

    print(f"Saved rotation GIF to {save_path}")


def plot_training_curves(
    train_losses: List[dict],
    val_metrics: List[dict],
    save_path: Optional[str] = None
):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    epochs = range(1, len(train_losses) + 1)

    total_losses = [loss['total'] for loss in train_losses]
    axes[0, 0].plot(epochs, total_losses, 'b-', label='Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss Over Time')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    if val_metrics:
        val_epochs = range(1, len(val_metrics) + 1)
        psnr_values = [m['psnr'] for m in val_metrics]
        axes[0, 1].plot(val_epochs, psnr_values, 'g-', label='PSNR')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('PSNR (dB)')
        axes[0, 1].set_title('PSNR Over Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        ssim_values = [m['ssim'] for m in val_metrics]
        axes[1, 0].plot(val_epochs, ssim_values, 'r-', label='SSIM')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('SSIM')
        axes[1, 0].set_title('SSIM Over Time')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

    loss_components = ['mse', 'perceptual', 'ssim', 'depth']
    for component in loss_components:
        if component in train_losses[0]:
            values = [loss[component] for loss in train_losses]
            axes[1, 1].plot(epochs, values, label=component)

    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Loss Components Over Time')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    plt.show()


def create_3d_point_cloud(
    image: np.ndarray,
    depth_map: np.ndarray,
    save_path: Optional[str] = None,
    num_points: int = 10000
):
    try:
        import open3d as o3d
    except ImportError:
        print("Open3D not installed, skipping point cloud generation")
        return None

    H, W = depth_map.shape

    y_coords, x_coords = np.meshgrid(
        np.linspace(-1, 1, H),
        np.linspace(-1, 1, W),
        indexing='ij'
    )

    z_coords = (depth_map - 0.5) * 2

    points = np.stack([x_coords, y_coords, z_coords], axis=-1)
    points = points.reshape(-1, 3)

    colors = image.reshape(-1, 3) / 255.0

    if num_points < len(points):
        indices = np.random.choice(len(points), num_points, replace=False)
        points = points[indices]
        colors = colors[indices]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    if save_path:
        o3d.io.write_point_cloud(save_path, pcd)
        print(f"Saved point cloud to {save_path}")

    return pcd


class Visualizer:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def visualize_reconstruction(
        self,
        input_image: torch.Tensor,
        depth_map: torch.Tensor,
        novel_views: torch.Tensor,
        object_id: str,
        create_video: bool = True,
        create_gif: bool = True
    ):
        output_subdir = self.output_dir / object_id
        output_subdir.mkdir(exist_ok=True)

        grid_path = output_subdir / 'reconstruction_grid.png'
        create_visualization_grid(
            input_image,
            depth_map,
            novel_views,
            save_path=str(grid_path),
            title=f"3D Reconstruction: {object_id}"
        )

        depth_colored = visualize_depth_map(depth_map)
        depth_path = output_subdir / 'depth_map.png'
        Image.fromarray(depth_colored).save(depth_path)

        input_img_np = denormalize_image(input_image)
        input_path = output_subdir / 'input_image.png'
        Image.fromarray(input_img_np).save(input_path)

        novel_views_np = [denormalize_image(view) for view in novel_views]

        if create_video:
            video_path = output_subdir / 'rotation.mp4'
            create_rotation_video(novel_views_np, str(video_path), fps=30)

        if create_gif:
            gif_path = output_subdir / 'rotation.gif'
            create_rotation_gif(novel_views_np, str(gif_path))

        try:
            pcd_path = output_subdir / 'point_cloud.ply'
            create_3d_point_cloud(
                input_img_np,
                depth_map.squeeze().cpu().numpy(),
                save_path=str(pcd_path)
            )
        except Exception as e:
            print(f"Could not create point cloud: {e}")

        print(f"All visualizations saved to {output_subdir}")

    def visualize_batch(
        self,
        batch: dict,
        outputs: dict,
        num_samples: int = 4
    ):
        num_samples = min(num_samples, batch['input_image'].shape[0])

        for i in range(num_samples):
            object_id = batch['object_id'][i]

            self.visualize_reconstruction(
                batch['input_image'][i],
                outputs['depth_map'][i],
                outputs['rendered_images'][i],
                object_id
            )
