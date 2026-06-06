#!/usr/bin/env python
"""Image -> 3D shape (mesh) with Hunyuan3D 2.1, tuned for the DGX Spark (GB10).

Default config uses only near-lossless speedups (bf16, torch.compile, fused SDPA,
TF32). Lossy levers are opt-in. See PERFORMANCE.md.

The pipeline import path / call signature can vary slightly across Hunyuan3D 2.1
revisions; the resolver below tries the known locations and fails loudly.  # SPARK-VERIFY
"""
import argparse
import time

import torch


def resolve_local_path(model: str) -> str:
    """Resolve a HF repo id to its local snapshot dir (offline).

    Hunyuan3D's smart_load_model() does `os.path.join(base_dir, model_path, subfolder)`,
    so handing it an ABSOLUTE snapshot path makes it load directly from the mounted HF
    cache instead of calling snapshot_download (which mis-handles offline mode here).
    """
    import os
    if os.path.isdir(model):
        return model
    try:
        import huggingface_hub
        return huggingface_hub.snapshot_download(model, local_files_only=True)
    except Exception:  # noqa: BLE001
        return model  # let from_pretrained try its own resolution


def load_pipeline(model: str, dtype: "torch.dtype" = torch.float16, device: str = "cuda"):
    """Return a Hunyuan3D shape pipeline loaded from the local cache."""
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    model_path = resolve_local_path(model)
    return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model_path, device=device, dtype=dtype
    )


def apply_near_lossless_opts(pipe, *, compile_model: bool, dtype: torch.dtype, flashvdm: bool = True):
    """Enable speedups designed to preserve quality.

    Prefers Hunyuan's *native* accelerators — FlashVDM (fast volume decode, the
    headline shape-speedup) and pipeline.compile() — over generic per-module hooks.
    """
    torch.set_float32_matmul_precision("high")           # TF32 matmul
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if flashvdm and hasattr(pipe, "enable_flashvdm"):
        try:
            pipe.enable_flashvdm(enabled=True)
            print("[opt] FlashVDM enabled (fast volume decode)")
        except Exception as e:  # noqa: BLE001
            print(f"[opt] FlashVDM unavailable: {e}")

    if compile_model and hasattr(pipe, "compile"):
        try:
            pipe.compile()
            print("[opt] native pipeline.compile() enabled")
        except Exception as e:  # noqa: BLE001
            print(f"[opt] compile failed: {e}")
    return pipe


def run(args):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    print(f"[shape] loading {args.model} …")
    pipe = load_pipeline(args.model, dtype=dtype)
    pipe = apply_near_lossless_opts(pipe, compile_model=args.compile, dtype=dtype, flashvdm=args.flashvdm)

    call_kwargs = dict(image=args.image)
    if args.steps:
        call_kwargs["num_inference_steps"] = args.steps   # opt-in lossy lever
    if args.seed is not None and args.seed >= 0:
        call_kwargs["generator"] = torch.Generator(device="cuda").manual_seed(args.seed)

    t0 = time.perf_counter()
    out = pipe(**call_kwargs)
    mesh = out[0] if isinstance(out, (list, tuple)) else out
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    if args.out:
        mesh.export(args.out)
        print(f"[shape] wrote {args.out}")
    print(f"[shape] done in {dt:.1f}s  (compile={args.compile}, dtype={args.dtype}, steps={args.steps or 'default'})")
    return dt


def build_argparser():
    p = argparse.ArgumentParser(description="Hunyuan3D 2.1 image->shape on DGX Spark")
    p.add_argument("--model", default="tencent/Hunyuan3D-2.1")
    p.add_argument("--image", required=True, help="input image path")
    p.add_argument("--out", default="", help="output mesh path (.glb/.obj); empty = no export")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="fp16",
                   help="fp16 is the model's native checkpoint precision (least loss)")
    p.add_argument("--compile", action="store_true", default=True, help="torch.compile (near-lossless)")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--flashvdm", action="store_true", default=True, help="Hunyuan FlashVDM fast decode")
    p.add_argument("--no-flashvdm", dest="flashvdm", action="store_false")
    p.add_argument("--steps", type=int, default=0, help="override sampling steps (LOSSY; 0=model default)")
    p.add_argument("--seed", type=int, default=42, help="fix RNG for reproducible A/B (use -1 to randomize)")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
