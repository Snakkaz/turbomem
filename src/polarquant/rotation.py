"""
PolarQuant — Random rotation + optimal scalar quantization.

Based on the PolarQuant paper (AISTATS 2026).
This is an experimental implementation from the paper description,
NOT Google's official code.
"""

import numpy as np
from typing import Tuple


def generate_rotation_matrix(d: int, seed: int = 42) -> np.ndarray:
    """
    Generate a random orthogonal rotation matrix using structured
    random rotation (Randomized Hadamard Transform).
    
    For large d, this is more efficient than full QR decomposition.
    Falls back to QR for non-power-of-2 dimensions.
    
    Args:
        d: Dimension of the vectors
        seed: Random seed for reproducibility
    
    Returns:
        d x d orthogonal matrix R where R @ R.T = I
    """
    rng = np.random.RandomState(seed)
    
    # Check if d is power of 2 for fast Hadamard
    if d > 0 and (d & (d - 1)) == 0:
        return _fast_random_rotation(d, rng)
    else:
        return _qr_random_rotation(d, rng)


def _fast_random_rotation(d: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Structured random rotation: HD where H is Hadamard and D is 
    random diagonal signs. O(d log d) to apply.
    """
    # Random sign flips
    signs = rng.choice([-1, 1], size=d).astype(np.float64)
    D = np.diag(signs)
    
    # Hadamard matrix (normalized)
    H = _hadamard(d) / np.sqrt(d)
    
    return H @ D


def _hadamard(d: int) -> np.ndarray:
    """Construct d x d Hadamard matrix recursively."""
    if d == 1:
        return np.array([[1.0]])
    half = _hadamard(d // 2)
    return np.block([[half, half], [half, -half]])


def _qr_random_rotation(d: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Generate Haar-distributed random orthogonal matrix via QR decomposition
    of a Gaussian random matrix. O(d³) but works for any d.
    """
    G = rng.randn(d, d)
    Q, R = np.linalg.qr(G)
    # Ensure uniform distribution (Haar measure)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    return Q
