# 3D Object Reconstruction from Single Image using Vision Transformers

A complete system for reconstructing 3D objects from single 2D images using Vision Transformers and Neural Radiance Fields (NeRF-Lite).

## Overview

This project implements an end-to-end deep learning system that takes a single 2D image as input and generates:
- Multiple novel viewpoints (16+ different angles)
- Dense depth map
- 360-degree rotation videos
- 3D point cloud visualization

## Key Features

- Vision Transformer-based encoder for rich feature extraction
- Transformer-based depth prediction
- 3D feature volume construction
- Neural rendering for novel view synthesis
- Optimized for Google Colab (A100 and T4 GPUs)
- Complete training in 3-4 hours
- Mixed precision training for efficiency
- Comprehensive visualization tools

## Architecture Components

### 1. Vision Transformer Encoder
- Pre-trained ViT-Base/16 backbone
- Multi-scale feature extraction
- Global and local feature representations

### 2. Depth Prediction Module
- Transformer decoder for depth estimation
- Progressive upsampling
- Multi-scale refinement

### 3. 3D Feature Volume Builder
- Back-projection from 2D to 3D
- Voxel grid representation
- Feature aggregation

### 4. Neural Renderer
- Simplified NeRF-style rendering
- Ray marching through feature volume
- Volume rendering with transmittance

## Installation

### Local Installation

```bash
pip install -r requirements.txt
```

### Google Colab

Open the notebook `3D_Reconstruction_ViT.ipynb` in Google Colab and run the installation cells.

## Quick Start

### Using Jupyter Notebook (Recommended)

1. Open `3D_Reconstruction_ViT.ipynb`
2. Run all cells sequentially
3. The notebook includes:
   - Dataset download
   - Model training
   - Evaluation
   - Visualization
   - Interactive demo

### Using Python Scripts

#### Training

```bash
python train.py
```

#### Inference on Single Image

```bash
python inference.py --checkpoint checkpoints/best_model.pth --image path/to/image.png --output_dir outputs
```

#### Batch Inference

```bash
python inference.py --checkpoint checkpoints/best_model.pth --image_dir path/to/images --output_dir outputs --max_images 10
```

## Project Structure

```
Object-Reconstruction-using-Vision-Transformers/
├── config.py                      # Configuration settings
├── dataset.py                     # Dataset loading and download
├── models.py                      # Model architecture
├── losses.py                      # Loss functions
├── train.py                       # Training pipeline
├── inference.py                   # Inference script
├── visualize.py                   # Visualization utilities
├── utils.py                       # Helper functions
├── 3D_Reconstruction_ViT.ipynb   # Main Jupyter notebook
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## Dataset

The system uses ShapeNet rendered images with:
- Multiple object categories (chair, car, airplane, table)
- 24 views per object at different angles
- 224x224 resolution
- Training/validation/test splits

If dataset download fails, the system automatically creates a synthetic dataset for testing.

## Configuration

Key configuration parameters in `config.py`:

```python
batch_size = 32          # For A100 GPU (8 for T4)
image_size = 224         # Input image resolution
voxel_resolution = 32    # 3D voxel grid size
num_sampling_points = 48 # Points per ray
num_epochs = 25          # Training epochs
learning_rate = 1e-4     # Base learning rate
```

The configuration automatically adjusts based on available GPU:
- A100 (40GB): Full batch size and resolution
- T4 (15GB): Reduced batch size with gradient accumulation

## Training

### Training Process

1. Dataset preparation
2. Model initialization
3. Mixed precision training with gradient accumulation
4. Automatic checkpointing
5. Validation every epoch
6. Learning rate scheduling with warmup

### Expected Training Time

- A100 GPU: 3-4 hours
- T4 GPU: 8-10 hours

### Checkpoints

Checkpoints are saved to:
- `checkpoint_epoch_N.pth` every 3 epochs
- `best_model.pth` when validation improves

## Evaluation Metrics

### Quantitative Metrics

- PSNR (Peak Signal-to-Noise Ratio): Measures reconstruction quality
- SSIM (Structural Similarity Index): Perceptual similarity
- LPIPS (Learned Perceptual Image Patch Similarity): Deep perceptual metric
- MSE (Mean Squared Error): Pixel-level error

### Expected Results

- Validation PSNR: 20+ dB (good), 23+ dB (excellent)
- Validation SSIM: 0.80+
- Training loss: Converges within 25 epochs

## Visualization Outputs

The system generates:

1. Reconstruction grid showing input, depth, and novel views
2. Side-by-side comparisons with ground truth
3. 360-degree rotation videos (MP4)
4. Rotation GIFs
5. 3D point clouds (PLY format)
6. Training curves (loss, PSNR, SSIM)

## Memory Optimization

### Techniques Used

- Mixed precision (FP16) training
- Gradient checkpointing
- Gradient accumulation
- Regular cache clearing
- Efficient attention implementations

### GPU Memory Requirements

- Minimum: 15GB (T4 GPU)
- Recommended: 40GB (A100 GPU)

## Troubleshooting

### Out of Memory Errors

1. Reduce `batch_size` in config
2. Reduce `voxel_resolution`
3. Reduce `num_sampling_points`
4. Enable gradient checkpointing

### Dataset Download Fails

The system will automatically create a synthetic dataset for testing. For production:
1. Manual download from ShapeNet
2. Extract to `data_dir` specified in config
3. Organize as: `train/object_id/view_*.png`

### Low PSNR Results

1. Train for more epochs
2. Increase batch size if possible
3. Adjust loss weights
4. Use larger model (increase hidden_dim)

## Advanced Usage

### Custom Dataset

To use your own dataset:

1. Organize images as: `data_dir/split/object_id/view_*.png`
2. Ensure 3+ views per object
3. Update `num_total_views` in dataset config
4. Provide camera poses if available

### Model Customization

Modify architecture in `config.py`:

```python
encoder_name = 'vit_base_patch16_224'  # Change ViT variant
hidden_dim = 768                        # Feature dimensions
depth_decoder_layers = 4                # Depth network depth
renderer_layers = 4                     # Renderer network depth
```

### Loss Function Tuning

Adjust loss weights in `config.py`:

```python
reconstruction_weight = 1.0
depth_weight = 0.5
perceptual_weight = 0.3
ssim_weight = 0.2
```

## Performance Tips

1. Use A100 GPU for fastest training
2. Enable mixed precision training
3. Use larger batch sizes when possible
4. Pre-download dataset before training
5. Save checkpoints to Google Drive for persistence

## Applications

- AR/VR content creation
- E-commerce 3D product visualization
- Robotics and navigation
- 3D modeling and animation
- Computer vision research

## Limitations

- Single object per image
- Limited to objects with clear structure
- Quality depends on training data diversity
- Real-time inference requires optimization

## Future Improvements

- Multi-object reconstruction
- Higher resolution outputs
- Real-time rendering
- Video input support
- Texture refinement
- Integration with existing 3D software

## Citation

If you use this code in your research, please cite:

```
@software{3d_reconstruction_vit,
  title={3D Object Reconstruction using Vision Transformers},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/Object-Reconstruction-using-Vision-Transformers}
}
```

## License

MIT License

## Acknowledgments

- Vision Transformer architecture from timm library
- LPIPS implementation for perceptual loss
- ShapeNet dataset for training data
- Google Colab for computational resources

## Contact

For questions and issues, please open a GitHub issue.

## References

- Vision Transformers (ViT): "An Image is Worth 16x16 Words"
- Neural Radiance Fields (NeRF): "Representing Scenes as Neural Radiance Fields"
- DINOv2: "Learning Robust Visual Features without Supervision"
- ShapeNet: "A Large-scale 3D Shape Repository"
