"""
Optimal scalar quantizer for Gaussian-distributed data.

After random rotation (PolarQuant), each vector coordinate is 
approximately Gaussian. This module provides optimal quantization
grids for Gaussian data at various bit widths.
"""

import numpy as np
from typing import Tuple


# Pre-computed optimal quantization levels for Gaussian distribution
# (Lloyd-Max quantizer centroids, normalized to unit variance)
GAUSSIAN_CENTROIDS = {
    1: np.array([-0.7979, 0.7979]),  # 1-bit: just the sign
    2: np.array([-1.5104, -0.4528, 0.4528, 1.5104]),  # 2-bit
    3: np.array([-2.1520, -1.3440, -0.7560, -0.2451,  # 3-bit
                  0.2451,  0.7560,  1.3440,  2.1520]),
    4: np.array([-2.7326, -2.0690, -1.6180, -1.2562,  # 4-bit
                 -0.9424, -0.6568, -0.3880, -0.1284,
                  0.1284,  0.3880,  0.6568,  0.9424,
                  1.2562,  1.6180,  2.0690,  2.7326]),
}

# Decision boundaries (midpoints between centroids)
def _compute_boundaries(centroids: np.ndarray) -> np.ndarray:
    """Compute decision boundaries as midpoints between centroids."""
    return (centroids[:-1] + centroids[1:]) / 2


def quantize(x: np.ndarray, bits: int, scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantize values using optimal Gaussian quantizer.
    
    Args:
        x: Input values (should be approximately Gaussian after rotation)
        bits: Bit width (1-4 supported with pre-computed, others use uniform)
        scale: Standard deviation of x (used to scale centroids)
    
    Returns:
        indices: Quantization bin indices
        centroids: The centroid values (for reconstruction)
    """
    if bits in GAUSSIAN_CENTROIDS:
        centroids = GAUSSIAN_CENTROIDS[bits] * scale
    else:
        # Fall back to uniform quantizer for unsupported bit widths
        n_levels = 2 ** bits
        centroids = np.linspace(-3 * scale, 3 * scale, n_levels)
    
    boundaries = _compute_boundaries(centroids)
    indices = np.digitize(x, boundaries).astype(np.int8)
    
    return indices, centroids


def dequantize(indices: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Reconstruct values from quantization indices.
    
    Args:
        indices: Quantization bin indices
        centroids: Centroid values
    
    Returns:
        Reconstructed values
    """
    return centroids[indices]
