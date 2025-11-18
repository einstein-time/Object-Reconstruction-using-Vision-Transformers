import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
from typing import Optional, Dict
import argparse

from models import SingleImage3DReconstruction
from visualize import Visualizer, denormalize_image
from config import Config


class Reconstructor:
    def __init__(self, checkpoint_path: str, config: Optional[Config] = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if config is None:
            config = Config()
            config = config.get_gpu_config('auto')

        self.config = config

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if 'config' in checkpoint:
            saved_config = checkpoint['config']
            for key, value in saved_config.items():
                if hasattr(config, key):
                    setattr(config, key, value)

        self.model = SingleImage3DReconstruction(config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        print(f"Loaded model from {checkpoint_path}")
        print(f"Model trained for {checkpoint['epoch']} epochs")
        if 'best_psnr' in checkpoint:
            print(f"Best PSNR: {checkpoint['best_psnr']:.2f}")

    def load_image(self, image_path: str) -> torch.Tensor:
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img)
        return img_tensor

    def generate_camera_poses(self, num_views: int = 16) -> torch.Tensor:
        poses = []

        for i in range(num_views):
            angle = (i / num_views) * 2 * np.pi

            pose = torch.eye(4)
            pose[0, 0] = np.cos(angle)
            pose[0, 2] = np.sin(angle)
            pose[2, 0] = -np.sin(angle)
            pose[2, 2] = np.cos(angle)

            poses.append(pose)

        return torch.stack(poses)

    @torch.no_grad()
    def reconstruct(
        self,
        image_path: str,
        num_views: int = 16,
        output_dir: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        image = self.load_image(image_path)
        image = image.unsqueeze(0).to(self.device)

        camera_poses = self.generate_camera_poses(num_views)
        camera_poses = camera_poses.unsqueeze(0).to(self.device)

        outputs = self.model(image, camera_poses)

        results = {
            'input_image': image.squeeze(0).cpu(),
            'rendered_images': outputs['rendered_images'].squeeze(0).cpu(),
            'depth_map': outputs['depth_map'].squeeze(0).cpu(),
            'camera_poses': camera_poses.squeeze(0).cpu()
        }

        if output_dir:
            visualizer = Visualizer(output_dir)

            object_id = Path(image_path).stem

            visualizer.visualize_reconstruction(
                results['input_image'],
                results['depth_map'],
                results['rendered_images'],
                object_id,
                create_video=True,
                create_gif=True
            )

        return results

    def reconstruct_batch(
        self,
        image_dir: str,
        num_views: int = 16,
        output_dir: Optional[str] = None,
        max_images: Optional[int] = None
    ):
        image_dir = Path(image_dir)
        image_paths = list(image_dir.glob('*.png')) + list(image_dir.glob('*.jpg'))

        if max_images:
            image_paths = image_paths[:max_images]

        print(f"Processing {len(image_paths)} images...")

        for image_path in image_paths:
            print(f"\nProcessing {image_path.name}...")

            try:
                results = self.reconstruct(
                    str(image_path),
                    num_views=num_views,
                    output_dir=output_dir
                )

                print(f"Successfully processed {image_path.name}")

            except Exception as e:
                print(f"Error processing {image_path.name}: {e}")


def main():
    parser = argparse.ArgumentParser(description='3D Reconstruction Inference')

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to input image')
    parser.add_argument('--image_dir', type=str, default=None,
                       help='Path to directory of images')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='Output directory for visualizations')
    parser.add_argument('--num_views', type=int, default=16,
                       help='Number of novel views to generate')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum number of images to process')

    args = parser.parse_args()

    reconstructor = Reconstructor(args.checkpoint)

    if args.image:
        print(f"Processing single image: {args.image}")
        results = reconstructor.reconstruct(
            args.image,
            num_views=args.num_views,
            output_dir=args.output_dir
        )

        print("\nReconstruction complete!")
        print(f"Results saved to {args.output_dir}")

    elif args.image_dir:
        print(f"Processing images from directory: {args.image_dir}")
        reconstructor.reconstruct_batch(
            args.image_dir,
            num_views=args.num_views,
            output_dir=args.output_dir,
            max_images=args.max_images
        )

        print("\nBatch reconstruction complete!")

    else:
        print("Please specify either --image or --image_dir")


if __name__ == '__main__':
    main()
