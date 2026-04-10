# TurboQuant — Paper Analysis & Implementation Notes

## Paper: "TurboQuant: Optimal Vector Quantization" (ICLR 2026)

### Core Idea
Traditional vector quantization wastes 1-2 bits per number on "quantization constants" (scale/offset values stored per block). TurboQuant eliminates this overhead entirely through two stages:

### Stage 1: PolarQuant
1. **Random rotation** — Multiply the vector by a random orthogonal matrix. This transforms the data so each coordinate has roughly the same variance (Central Limit Theorem effect).
2. **Scalar quantization** — With uniform variance, a simple uniform quantizer works optimally on each coordinate independently. No per-block constants needed.
3. **Bit budget** — This stage uses (b-1) bits per coordinate, where b is total bit budget.

### Stage 2: QJL Error Correction
1. Take the quantization error from Stage 1
2. Apply Johnson-Lindenstrauss random projection
3. Store only the **sign bit** (+1 or -1) — just 1 bit per coordinate
4. Use a special unbiased estimator that combines high-precision query with 1-bit residual

### Key Math

**Random rotation:** R is a random orthogonal matrix (Haar-distributed)
- After rotation: x' = Rx
- Each coordinate of x' is approximately Gaussian with variance ||x||²/d
- This means uniform quantization is near-optimal

**QJL estimator:** For query q and quantized key k̂:
- Compute: q·k̂ + correction_from_sign_bits
- The correction eliminates the systematic bias from Stage 1

### Implementation Challenges

1. **Generating Haar-random orthogonal matrices** efficiently
   - QR decomposition of Gaussian random matrix works but is O(d³)
   - Structured random rotations (Hadamard + random signs) are O(d log d) — probably better
   
2. **Optimal uniform quantizer** for Gaussian-distributed data
   - Lloyd-Max quantizer is optimal but data-dependent
   - Paper may use simpler uniform grid since rotation makes distribution predictable

3. **Integration point** in llama.cpp
   - KV-cache stores key/value vectors in `ggml_tensor` format
   - Need to intercept at cache write (compress) and cache read (decompress + QJL correction)
   - Look at `llama_kv_cache_seq_*` functions

### What Google Hasn't Released
- Reference implementation
- Exact rotation matrix construction
- Benchmark code for KV-cache experiments
- Optimal quantizer grid points for various bit widths

### What We Can Build
- PolarQuant with structured random rotation (Hadamard)
- Uniform scalar quantizer with analytically-derived grid points for Gaussian data
- QJL sign-bit compression with the unbiased estimator
- Benchmark harness comparing against vanilla GPTQ/AWQ
