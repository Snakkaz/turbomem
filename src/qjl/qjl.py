"""
QJL — Quantized Johnson-Lindenstrauss Transform.

1-bit error correction for PolarQuant residuals.
Based on QJL paper (AAAI 2025).
"""

import numpy as np
from typing import Tuple


class QJL:
    """
    Quantized Johnson-Lindenstrauss error correction.
    
    Takes the quantization error from PolarQuant and compresses it
    to a single sign bit per coordinate, with an unbiased estimator
    for dot-product computation.
    
    Usage:
        qjl = QJL(dimension=128)
        signs = qjl.compress_residual(error_vector)
        correction = qjl.estimate_correction(query, signs)
    """
    
    def __init__(self, dimension: int, projection_dim: int = None, seed: int = 123):
        """
        Args:
            dimension: Original vector dimension
            projection_dim: JL projection dimension (default: dimension)
            seed: Random seed for projection matrix
        """
        self.dimension = dimension
        self.projection_dim = projection_dim or dimension
        self.seed = seed
        
        # Random projection matrix (Rademacher: ±1/sqrt(m))
        rng = np.random.RandomState(seed)
        self.S = rng.choice([-1, 1], size=(self.projection_dim, dimension)).astype(np.float64)
        self.S /= np.sqrt(self.projection_dim)
    
    def compress_residual(self, residual: np.ndarray) -> np.ndarray:
        """
        Compress residual to sign bits.
        
        Args:
            residual: Quantization error vector (x - x_hat)
        
        Returns:
            Sign bits: +1 or -1 for each projected dimension
        """
        projected = self.S @ residual
        signs = np.sign(projected)
        signs[signs == 0] = 1  # Break ties
        return signs.astype(np.int8)
    
    def estimate_correction(self, query: np.ndarray, signs: np.ndarray) -> float:
        """
        Estimate the dot product correction using the QJL estimator.
        
        The key insight: we use the FULL PRECISION query with the
        1-bit compressed residual to get an unbiased estimate of
        <query, residual>.
        
        Args:
            query: Full-precision query vector
            signs: Sign bits from compress_residual
        
        Returns:
            Estimated dot product correction
        """
        # Project query with same random matrix
        query_projected = self.S @ query
        
        # QJL estimator: Use projected signs to estimate <query, residual>
        #
        # ⚠️ KNOWN ISSUE: This estimator is NOT correctly calibrated yet.
        # The scaling factor needs to account for the relationship between
        # the sign-quantized projection and the true inner product.
        # The paper's exact estimator formula isn't fully public.
        #
        # THIS IS THE MAIN OPEN CHALLENGE — see README.md
        # If you can derive the correct unbiased estimator, please open a PR!
        #
        # Current approach: sign-sketch with scaling
        # E[sign(S@r) * (S@q)] should approximate <q, r> with correct scaling
        correction = np.sum(signs * query_projected)
        
        # Rough scaling — needs mathematical derivation for correctness
        # The residual norm matters for proper calibration
        residual_norm_est = np.sqrt(np.sum(signs != 0))  # rough proxy
        if residual_norm_est > 0:
            correction *= 1.0 / self.projection_dim
        
        return float(correction)


class TurboQuant:
    """
    Full TurboQuant pipeline: PolarQuant + QJL.
    
    Uses (b-1) bits for PolarQuant main quantization,
    plus 1 bit for QJL residual correction.
    Total: b bits per coordinate with zero overhead.
    """
    
    def __init__(self, dimension: int, total_bits: int = 4, seed: int = 42):
        """
        Args:
            dimension: Vector dimension
            total_bits: Total bit budget per coordinate
            seed: Random seed
        """
        from polarquant.polar import PolarQuant
        
        self.dimension = dimension
        self.total_bits = total_bits
        self.main_bits = total_bits - 1  # Reserve 1 bit for QJL
        
        self.polar = PolarQuant(dimension, bits=self.main_bits, seed=seed)
        self.qjl = QJL(dimension, seed=seed + 1000)
    
    def compress(self, x: np.ndarray) -> dict:
        """
        Compress vector with TurboQuant (PolarQuant + QJL).
        """
        # Stage 1: PolarQuant
        compressed = self.polar.compress(x)
        x_hat = self.polar.decompress(compressed)
        
        # Residual
        residual = x - x_hat
        
        # Stage 2: QJL on residual
        signs = self.qjl.compress_residual(residual)
        
        compressed['qjl_signs'] = signs
        compressed['total_bits'] = self.total_bits
        
        return compressed
    
    def dot_product(self, query: np.ndarray, compressed: dict) -> float:
        """
        Compute approximate dot product between full-precision query
        and TurboQuant-compressed vector.
        
        This is the key operation for attention scores in LLMs.
        """
        # Stage 1: dot product with PolarQuant reconstruction
        x_hat = self.polar.decompress(compressed)
        main_dot = float(np.dot(query, x_hat))
        
        # Stage 2: QJL correction for residual
        correction = self.qjl.estimate_correction(query, compressed['qjl_signs'])
        
        return main_dot + correction
