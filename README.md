# hunyuan3d-spark

Run **Hunyuan3D 2.1** (image → 3D) on an **NVIDIA DGX Spark** (GB10 Grace-Blackwell,
aarch64, compute capability **sm_121**, CUDA 13) — built from **official Tencent sources**,
optimized for **the best inference speed at the least quality loss**.

This is a sibling of [`dgx-spark-setup`](../dgx-spark-setup). It exists because the
upstream Hunyuan3D install assumes x86 + CUDA 12, and the public Spark Docker images are
either amd64-only or third-party. Everything that runs here comes from Tencent's official
repo + weights, plus our own Dockerfile.

## Design principles

1. **Shape-first.** The `shape` image is small and fast to build (no Blender, no texture
   kernels) and gets you to a working image→mesh baseline quickly. The `full` image adds
   the PBR texture pipeline (Blender `bpy`, `custom_rasterizer`, `DifferentiableRenderer`).
2. **Official sources only.** The Dockerfile clones `Tencent-Hunyuan/Hunyuan3D-2.1` and uses
   `tencent/Hunyuan3D-2.1` weights. We use the community
   [dr-vij](https://github.com/dr-vij/Hunyuan3D-2.1-DGX-Docker) Spark port **only as a
   read-only blueprint** for which dependencies need patching on aarch64 — none of its code runs here.
3. **Performance with least quality loss.** The default config enables only
   *mathematically near-equivalent* speedups (bf16, `torch.compile`, fused SDPA, CUDA graphs).
   Lossy levers (fewer sampling steps, fp8/fp4 quant, fewer texture views) are **opt-in** and
   documented with their quality trade-off in [`PERFORMANCE.md`](PERFORMANCE.md).
4. **Measured, not assumed.** `scripts/benchmark.py` reports seconds/asset so every change
   is judged against a real baseline.

## Why the box fits this easily

| Phase | Upstream VRAM need | Spark (121 GB unified) |
|---|---|---|
| Shape | 10 GB | trivial |
| Texture | 21 GB | trivial |
| Combined | 29 GB | trivial |

The Spark is **memory-bandwidth-bound (273 GB/s)**, not compute-bound — so the highest-value
optimizations are the ones that cut memory traffic (precision, fused kernels), not raw FLOPs.
See [`PERFORMANCE.md`](PERFORMANCE.md).

## Key Spark facts baked into the build

- Base image: `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04` (arm64, CUDA 13 — Hunyuan3D 2.1
  **does** work on CUDA 13, unlike TRELLIS which needs 12.9.1).
- `TORCH_CUDA_ARCH_LIST="12.1+PTX"` for the sm_121 GB10.
- PyTorch from the **cu130 aarch64** wheel index (sm_121-capable); the upstream pin
  `torch==2.5.1+cu124` will **not** run on Blackwell and is deliberately overridden.
- Python **3.10** via `uv` (prebuilt standalone) — matches upstream's pinned env **without**
  compiling CPython from source (an improvement over the community port).

## Quick start

```bash
cp .env.example .env          # set HF_HOME + UID/GID
# Shape pipeline (fast build):
./scripts/build-shape.sh
docker compose run --rm shape python scripts/benchmark.py --image assets/demo.png --runs 5
```

Weights are read from the host HF cache (mounted), so no in-container download — stage
`tencent/Hunyuan3D-2.1` first (see `dgx-spark-setup`).

## Status

See the task list / commit history. Current: **scaffolding**. The Dockerfile and inference
scripts are a recon-informed first draft and will be iterated against real build output on the
GB10 — sections most likely to need a tweak are flagged with `# SPARK-VERIFY` comments.
