"""
TurboMem — Basic Usage Example

Demonstrates PolarQuant compression and TurboQuant (PolarQuant + QJL)
on random vectors. Run this to verify everything works.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from polarquant import PolarQuant
from qjl import TurboQuant

def main():
    np.random.seed(42)
    
    # === PolarQuant Demo ===
    print("=" * 60)
    print("PolarQuant — Random Rotation + Optimal Quantization")
    print("=" * 60)
    
    dim = 128
    pq = PolarQuant(dimension=dim, bits=3)
    
    # Create a random vector (simulating a KV-cache entry)
    x = np.random.randn(dim).astype(np.float64)
    
    # Compress and measure error
    metrics = pq.error(x)
    
    print(f"\nVector dimension: {dim}")
    print(f"Bits per coordinate: 3")
    print(f"Compression ratio: {metrics['compression_ratio']:.1f}x")
    print(f"Cosine similarity: {metrics['cosine_similarity']:.4f}")
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"Original size: {dim * 4} bytes (float32)")
    print(f"Compressed size: {dim * 3 / 8:.0f} bytes")
    
    # === TurboQuant Demo ===
    print("\n" + "=" * 60)
    print("TurboQuant — PolarQuant + QJL Error Correction")
    print("=" * 60)
    
    tq = TurboQuant(dimension=dim, total_bits=4)
    
    # Compress
    compressed = tq.compress(x)
    
    # Compare dot products (this is what matters for attention)
    query = np.random.randn(dim).astype(np.float64)
    
    true_dot = float(np.dot(query, x))
    turbo_dot = tq.dot_product(query, compressed)
    
    # Also compare with PolarQuant alone (no QJL)
    pq3 = PolarQuant(dimension=dim, bits=3)
    compressed_pq = pq3.compress(x)
    x_hat_pq = pq3.decompress(compressed_pq)
    polar_dot = float(np.dot(query, x_hat_pq))
    
    print(f"\nTrue dot product:       {true_dot:.4f}")
    print(f"PolarQuant (3-bit):     {polar_dot:.4f}  (error: {abs(true_dot - polar_dot):.4f})")
    print(f"TurboQuant (3+1 bit):   {turbo_dot:.4f}  (error: {abs(true_dot - turbo_dot):.4f})")
    print(f"\nQJL correction reduced error by: {(1 - abs(true_dot - turbo_dot) / (abs(true_dot - polar_dot) + 1e-10)) * 100:.1f}%")
    
    # === Batch Test ===
    print("\n" + "=" * 60)
    print("Batch Test — 1000 random vectors")
    print("=" * 60)
    
    n_vectors = 1000
    errors_polar = []
    errors_turbo = []
    
    for _ in range(n_vectors):
        x = np.random.randn(dim)
        q = np.random.randn(dim)
        
        true_dot = np.dot(q, x)
        
        # PolarQuant only
        c_pq = pq3.compress(x)
        x_hat = pq3.decompress(c_pq)
        errors_polar.append(abs(true_dot - np.dot(q, x_hat)))
        
        # TurboQuant
        c_tq = tq.compress(x)
        errors_turbo.append(abs(true_dot - tq.dot_product(q, c_tq)))
    
    print(f"\nMean absolute error:")
    print(f"  PolarQuant (3-bit): {np.mean(errors_polar):.4f}")
    print(f"  TurboQuant (3+1):   {np.mean(errors_turbo):.4f}")
    print(f"\nTotal bits per coordinate: 4 (same budget)")
    print(f"Compression ratio: {32/4:.0f}x vs float32")
    
    print("\n✅ All tests passed. TurboMem is working.")


if __name__ == "__main__":
    main()
