"""
Texture Complexity Analysis Module
===================================
用于 Mip-Splatting 的内容自适应 3D Filter 改进
基于局部纹理频率估计每个 Gaussian 的 filter_scale_factor

Author: Mip-Splatting Improvement Project
Based on: Mip-Splatting (Yu et al., CVPR 2024)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple


class TextureAnalyzer:
    """
    Estimates local texture complexity for adaptive filter size adjustment.
    
    Uses multi-scale gradient magnitude as a proxy for texture frequency:
    - High gradient → high texture complexity → smaller filter (preserve detail)
    - Low gradient → low texture complexity → larger filter (anti-alias)
    """
    
    def __init__(
        self,
        kernel_size: int = 5,
        num_scales: int = 3,
        high_texture_threshold: float = 0.15,
        low_texture_threshold: float = 0.03,
        min_scale_factor: float = 0.3,
        max_scale_factor: float = 1.0,
    ):
        self.kernel_size = kernel_size
        self.num_scales = num_scales
        self.high_texture_threshold = high_texture_threshold
        self.low_texture_threshold = low_texture_threshold
        self.min_scale_factor = min_scale_factor
        self.max_scale_factor = max_scale_factor
        
        # Sobel-like kernels for gradient computation
        self.register_kernels()
    
    def register_kernels(self):
        """Register fixed gradient kernels (not learnable)."""
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def register_buffer(self, name, tensor):
        """Simulate nn.Module.register_buffer for standalone class."""
        setattr(self, name, tensor)
    
    def to(self, device):
        """Move kernels to device."""
        self.sobel_x = self.sobel_x.to(device)
        self.sobel_y = self.sobel_y.to(device)
        return self
    
    def compute_texture_complexity(
        self, 
        image: torch.Tensor,
        return_map: bool = False,
    ) -> torch.Tensor:
        """
        Compute per-pixel texture complexity from a rendered image.
        
        Args:
            image: (1, 3, H, W) or (3, H, W) rendered RGB image [0, 1]
            return_map: if True, return (H, W) complexity map; else scalar
        
        Returns:
            texture_complexity: (H, W) or scalar ∈ [0, 1]
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        # Convert to grayscale
        if image.shape[1] == 3:
            gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        else:
            gray = image
        
        # Multi-scale gradient magnitude
        gradient_magnitudes = []
        current = gray
        
        for scale in range(self.num_scales):
            if scale > 0:
                current = F.avg_pool2d(current, kernel_size=2, stride=2)
            
            # Pad and compute gradients
            padded = F.pad(current, (1, 1, 1, 1), mode='reflect')
            gx = F.conv2d(padded, self.sobel_x.to(current.device))
            gy = F.conv2d(padded, self.sobel_y.to(current.device))
            grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
            
            # Upsample to original resolution
            if scale > 0:
                grad_mag = F.interpolate(
                    grad_mag, size=gray.shape[2:], mode='bilinear', align_corners=False
                )
            
            gradient_magnitudes.append(grad_mag)
        
        # Fuse multi-scale gradients (emphasize fine details)
        texture_map = torch.stack(gradient_magnitudes, dim=1).mean(dim=1)  # (1, 1, H, W)
        texture_map = texture_map.squeeze(1)  # (1, H, W)
        
        # Normalize to [0, 1] via robust normalization
        texture_map = texture_map / (texture_map.max() + 1e-8)
        
        if return_map:
            return texture_map.squeeze(0)  # (H, W)
        else:
            return texture_map.mean()
    
    def compute_filter_scale_factors(
        self,
        texture_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert texture complexity to filter scale factors.
        
        Args:
            texture_map: (H, W) texture complexity map
        
        Returns:
            scale_factors: (H, W) ∈ [min_scale_factor, max_scale_factor]
        """
        # Linear mapping: low texture → 1.0, high texture → min_scale_factor
        normalized = torch.clamp(
            (texture_map - self.low_texture_threshold) / 
            (self.high_texture_threshold - self.low_texture_threshold),
            0.0, 1.0
        )
        
        scale_factors = self.max_scale_factor - normalized * (self.max_scale_factor - self.min_scale_factor)
        return scale_factors


def estimate_texture_complexity_gaussian(
    xyz: torch.Tensor,           # (N, 3) Gaussian centers in world space
    camera_center: torch.Tensor,  # (3,) camera position
    rendered_image: torch.Tensor, # (H, W, 3) rendered image
    viewmatrix: torch.Tensor,     # (4, 4) world-to-camera transform
    focal_length: Tuple[float, float],
    image_size: Tuple[int, int],
    texture_analyzer: TextureAnalyzer = None,
) -> torch.Tensor:
    """
    Estimate per-Gaussian texture complexity by projecting to screen
    and sampling the texture complexity map.
    
    Args:
        xyz: (N, 3) Gaussian positions
        camera_center: (3,) camera position
        rendered_image: (H, W, 3) rendered image
        viewmatrix: (4, 4) world-to-camera matrix
        focal_length: (fx, fy)
        image_size: (H, W)
        texture_analyzer: TextureAnalyzer instance
    
    Returns:
        per_gaussian_scale_factors: (N,) ∈ [min_scale, 1.0]
    """
    if texture_analyzer is None:
        texture_analyzer = TextureAnalyzer()
    
    H, W = image_size
    fx, fy = focal_length
    
    device = xyz.device
    texture_analyzer.to(device)
    
    # Compute texture complexity map
    image_tensor = rendered_image.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    texture_map = texture_analyzer.compute_texture_complexity(
        image_tensor, return_map=True
    )  # (H, W)
    
    scale_factors_2d = texture_analyzer.compute_filter_scale_factors(texture_map)  # (H, W)
    
    # Project 3D points to image plane
    # Transform to camera space
    xyz_homo = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1)  # (N, 4)
    xyz_cam = (viewmatrix[:3] @ xyz_homo.T).T  # (N, 3)
    
    # Perspective projection
    z = xyz_cam[:, 2].clamp(min=1e-6)  # depth
    u = (fx * xyz_cam[:, 0] / z + W / 2).long()  # pixel x
    v = (fy * xyz_cam[:, 1] / z + H / 2).long()  # pixel y
    
    # Clamp to image bounds
    u = u.clamp(0, W - 1)
    v = v.clamp(0, H - 1)
    
    # Sample scale factors
    per_gaussian_scale = scale_factors_2d[v, u]  # (N,)
    
    return per_gaussian_scale


# ============================================================
# Integration Patch for scene/gaussian_model.py
# ============================================================
"""
# === ORIGINAL CODE ===
def _setup_3D_filter(self, ...):
    ...
    filter_3d = compute_3D_filter(gaussian_scale)
    ...

# === IMPROVED CODE ===
# Add at top of file:
from scene.texture_analysis import TextureAnalyzer, estimate_texture_complexity_gaussian

# In __init__():
self.texture_analyzer = TextureAnalyzer()
self.use_content_adaptive_filter = True  # toggle for ablation

# Modify _setup_3D_filter():
def _setup_3D_filter_improved(self, camera, rendered_image=None):
    filter_3d = compute_3D_filter(self.get_scaling)
    
    if self.use_content_adaptive_filter and rendered_image is not None:
        scale_factors = estimate_texture_complexity_gaussian(
            xyz=self.get_xyz,
            camera_center=camera.camera_center,
            rendered_image=rendered_image,
            viewmatrix=camera.world_view_transform,
            focal_length=(camera.focal_x, camera.focal_y),
            image_size=(camera.image_height, camera.image_width),
            texture_analyzer=self.texture_analyzer,
        )
        # Apply per-Gaussian scaling: clamp factors to [0.3, 1.0]
        scale_factors = scale_factors.clamp(0.3, 1.0).unsqueeze(-1)
        filter_3d = filter_3d * scale_factors
    
    return filter_3d
"""