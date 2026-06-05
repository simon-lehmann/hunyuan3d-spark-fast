# Performance plan — best speed, least quality loss

Goal: a fast Hunyuan3D 2.1 baseline on the DGX Spark (GB10) where the **default** config only
uses optimizations that are *mathematically near-equivalent* to the reference (no visible
quality change). Lossy levers are opt-in and measured.

## The mental model

The ~170–200 s/asset reference time is spent in:
1. **Shape DiT flow-matching sampling** (~N steps of transformer forward passes) — GPU kernels
2. **Shape VAE decode** + marching cubes
3. **Texture**: multiview diffusion + the `custom_rasterizer` / `DifferentiableRenderer` (C++/CUDA)

Python is orchestration glue. **Rewriting in another language buys nothing** — the work is
GPU-bound and already in compiled CUDA. The Spark is **bandwidth-bound (273 GB/s)**, so the
biggest wins reduce *memory traffic*, not FLOPs.

## Levers, ranked, with quality impact

| Lever | Speedup (est.) | Quality impact | Default |
|---|---|---|---|
| **bf16 weights/activations** | baseline | none vs reference (already fp16 weights) | ✅ on |
| **`torch.compile`** (reduce-overhead / max-autotune) | 1.2–1.8× | none (same math, fused) | ✅ on |
| **Fused SDPA / flash attention** | 1.1–1.4× | none (same math ± fp accumulation) | ✅ on |
| **CUDA graphs** (via compile reduce-overhead) | 1.1–1.3× | none | ✅ on |
| **channels_last** memory format | 1.0–1.1× | none | ✅ on (where applicable) |
| **TF32 matmul** | small | negligible | ✅ on |
| Fewer sampling steps (e.g. 50→30 + better scheduler) | 1.3–1.7× | **low–medium** (geometry softening) | ⛔ opt-in `--steps` |
| **fp8** DiT (Spark sweet spot, bandwidth win) | 1.2–1.5× | **low** if calibrated | ⛔ opt-in `--dtype fp8` |
| **fp4 / NVFP4** DiT | larger | **medium** (3D quant immature) | ⛔ experimental |
| Fewer texture views / lower res (`max_num_view`, `resolution`) | scales | **medium** | ⛔ opt-in |
| **TensorRT** export of the DiT | 1.5–2.5× | none–low | ⛔ later phase (high effort) |

## Method

1. Build `shape` target → run `benchmark.py` with **all optimizations off** → record cold baseline.
2. Turn on the near-lossless levers one at a time → record speedup, eyeball the mesh for parity.
3. Lock in the near-lossless set as the **default**.
4. Only then explore the opt-in lossy levers, each with a side-by-side quality check.

## Results (to be filled in on the GB10)

| Config | Steps | dtype | compile | s/asset (shape) | s/asset (full) | notes |
|---|---|---|---|---|---|---|
| reference (upstream defaults) | 50 | bf16 | off | _TBD_ | ~170–200 (community) | |
| baseline near-lossless | 50 | bf16 | on | _TBD_ | _TBD_ | target config |
| +fewer steps | 30 | bf16 | on | _TBD_ | _TBD_ | opt-in |
| +fp8 DiT | 50 | fp8 | on | _TBD_ | _TBD_ | opt-in |

> Numbers are intentionally blank until measured on the actual hardware — see design principle #4.
