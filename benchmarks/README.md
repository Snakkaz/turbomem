# Benchmarks

Benchmark scripts for comparing TurboMem components against baselines.

## Planned Benchmarks

1. **Compression quality** — MSE and cosine similarity at various bit widths
2. **Dot product accuracy** — TurboQuant vs PolarQuant vs vanilla quantization
3. **KV-cache compression** — Perplexity impact on real LLM inference
4. **MemPalace retrieval** — LongMemEval with quantized embeddings
5. **End-to-end** — Full pipeline: local model + compressed KV-cache + memory

## Running

```bash
# Coming soon
python benchmarks/compression_quality.py
python benchmarks/dot_product_accuracy.py
```
