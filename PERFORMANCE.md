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

## Results — measured on the GB10 (DGX Spark), shape pipeline

Input: `assets/demo.png`, 50 steps, fp16, `octree_resolution=384`. Times are mean of 3 timed
runs after a warmup (compile/graph capture not counted). Peak GPU mem ~9 GB (box has 121 GB —
the model is tiny relative to the hardware; lots of headroom for batching).

| Config | s/asset | speedup | mesh faces | notes |
|---|---|---|---|---|
| reference (no compile, no FlashVDM) | **114–122** | 1.0× | ~0.75 M | dense marching-cubes decode |
| `compile` only | **112.8** | 1.08× | ~0.75 M | lossless, but marginal — decode is the bottleneck, not sampling |
| **FlashVDM only** | **46.5** | **2.46×** | ~1.28 M | fast volume decode; quality-equivalent (see below) |
| **FlashVDM + compile (DEFAULT)** | **43.95 ±0.11** | **2.78×** | ~1.28 M | recommended baseline |

### Why FlashVDM is the win
Profiling showed the bottleneck is **volume decoding**, not diffusion sampling — so `compile`
(which mainly helps the sampler) only buys ~8%, while FlashVDM (which rewrites the decode) buys
2.5×. The decode-bound nature of this model is the key insight.

### Quality: FlashVDM is equivalent, not lossy
Seed-controlled A/B (same `generator`, seed 42) — only the decoder differs:
- **Point-cloud Chamfer = 0.0116 = 0.58 % of object size** (p95 ~2 %, max ~3.3 %)
- Volume within 3 %, bounding box within ~1 %, surface area within 2 %
- FlashVDM actually produces **more** geometry (1.28 M vs 0.75 M faces)

Note: meshes from this model are **not watertight regardless of decoder** (verified on the
baseline too) — that's a property of the model output, not a FlashVDM artifact. Add a
`trimesh.repair`/hole-fill post-process if you need watertight output (e.g. for 3D printing).

> Methodology note: the pipeline is **stochastic**; always fix `--seed` before comparing meshes,
> or you are comparing different generations, not measuring an optimization. (Learned the hard way.)

## Results — texture/PBR pipeline (`full` target)

Input: a shape mesh (from the shape stage) + `assets/demo.png`, `max_num_view=6`, `resolution=512`.
Output: remeshed to ~40 K faces, glTF PBRMaterial with **albedo (2048²) + metallic-roughness (2048²)**.

| Stage | s/asset | notes |
|---|---|---|
| **texture baseline** | **58.1** | TF32 on; multiview diffusion (6 views) + super-res + bake + inpaint |
| **end-to-end** (shape + texture) | **~102** (44 + 58) | vs community reference ~170–200 s |

The texture stage is dominated by the **multiview diffusion** (6 view-conditioned UNet passes).
`torch.compile` on that UNet (`--compile`) **measured 147.8 s one-shot vs 58.1 s baseline** — i.e.
*slower*, because the ~90 s compile warmup isn't amortized in a single run (and the GB10 has too
few SMs for `max_autotune_gemm`, so the steady-state win is modest). Output is identical (lossless).
**Recommendation: default OFF for one-shot; only enable for a long-running server** that reuses the
compiled UNet across many generations. (No FlashVDM here — that's a shape-decode optimization.)

### Not yet measured (opt-in lossy levers, next)
| Config | expectation | status |
|---|---|---|
| shape: fewer steps (50→30) | ~1.5× more, low quality cost | TODO |
| shape: fp8 DiT | bandwidth win on Spark | TODO |
| texture: `--compile` one-shot | 147.8 s — slower (warmup) | measured: don't use one-shot |
| texture: fewer views (6→4) / res | faster, lower coverage | opt-in |
