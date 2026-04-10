"""
PolarQuant — Full pipeline: rotate → quantize → reconstruct.
"""

import numpy as np
from typing import Tuple, Optional
from .rotation import generate_rotation_matrix
from .quantizer import quantize, dequantize


class PolarQuant:
    """
    PolarQuant vector compression.
    
    Applies random rotation to make vectors quantization-friendly,
    then uses optimal Gaussian quantizer.
    
    Usage:
        pq = PolarQuant(dimension=128, bits=3)
        compressed = pq.compress(vector)
        reconstructed = pq.decompress(compressed)
    """
    
    def __init__(self, dimension: int, bits: int = 3, seed: int = 42):
        """
        Args:
            dimension: Vector dimension
            bits: Bits per coordinate for main quantization (1-4 recommended)
            seed: Random seed for rotation matrix
        """
        self.dimension = dimension
        self.bits = bits
        self.seed = seed
        self.R = generate_rotation_matrix(dimension, seed)
    
    def compress(self, x: np.ndarray) -> dict:
        """
        Compress a vector using PolarQuant.
        
        Args:
            x: Input vector of shape (d,) or (n, d)
        
        Returns:
            Dictionary with compressed representation:
            - 'indices': quantization indices
            - 'norm': original vector norm (needed for reconstruction)
            - 'bits': bit width used
        """
        single = x.ndim == 1
        if single:
            x = x.reshape(1, -1)
        
        # Store norms for reconstruction
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        
        # Normalize (rotation preserves norm, but quantizer needs unit scale)
        x_normalized = x / (norms + 1e-10)
        
        # Rotate: after rotation, each coordinate ≈ N(0, 1/d)
        x_rotated = x_normalized @ self.R.T
        
        # Scale factor: std of each coordinate after rotation
        scale = 1.0 / np.sqrt(self.dimension)
        
        # Quantize each coordinate
        indices, centroids = quantize(x_rotated.ravel(), self.bits, scale)
        indices = indices.reshape(x.shape)
        
        return {
            'indices': indices.squeeze() if single else indices,
            'norms': norms.squeeze() if single else norms,
            'centroids': centroids,
            'bits': self.bits,
        }
    
    def decompress(self, compressed: dict) -> np.ndarray:
        """
        Reconstruct vector from compressed representation.
        
        Args:
            compressed: Output from compress()
        
        Returns:
            Reconstructed vector(s)
        """
        indices = compressed['indices']
        single = indices.ndim == 1
        if single:
            indices = indices.reshape(1, -1)
        
        norms = compressed['norms']
        if single:
            norms = norms.reshape(1, 1)
        
        # Dequantize
        x_rotated = dequantize(indices.ravel(), compressed['centroids'])
        x_rotated = x_rotated.reshape(indices.shape)
        
        # Inverse rotation (R is orthogonal, so R^-1 = R^T)
        x_normalized = x_rotated @ self.R
        
        # Restore norm
        x_reconstructed = x_normalized * norms
        
        return x_reconstructed.squeeze() if single else x_reconstructed
    
    def compression_ratio(self) -> float:
        """
        Theoretical compression ratio vs float32.
        
        Returns:
            Ratio (e.g., 10.67 means 10.67x smaller)
        """
        bits_original = 32  # float32
        bits_compressed = self.bits  # per coordinate, no overhead!
        return bits_original / bits_compressed
    
    def error(self, x: np.ndarray) -> dict:
        """
        Measure compression error.
        
        Returns:
            Dictionary with error metrics
        """
        compressed = self.compress(x)
        x_hat = self.decompress(compressed)
        
        mse = np.mean((x - x_hat) ** 2)
        cosine_sim = np.dot(x.ravel(), x_hat.ravel()) / (
            np.linalg.norm(x) * np.linalg.norm(x_hat) + 1e-10
        )
        
        return {
            'mse': float(mse),
            'cosine_similarity': float(cosine_sim),
            'compression_ratio': self.compression_ratio(),
        }
