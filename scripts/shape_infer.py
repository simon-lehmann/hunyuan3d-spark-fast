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


def load_pipeline(model_id: str):
    """Return a Hunyuan3D shape pipeline, trying known import paths."""
    errors = []
    for modpath in ("hy3dshape.pipelines", "hy3dgen.shapegen", "hy3dshape"):
        try:
            mod = __import__(modpath, fromlist=["Hunyuan3DDiTFlowMatchingPipeline"])
            cls = getattr(mod, "Hunyuan3DDiTFlowMatchingPipeline")
            return cls.from_pretrained(model_id)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{modpath}: {e}")
    raise ImportError(
        "Could not load Hunyuan3DDiTFlowMatchingPipeline. Tried:\n  " + "\n  ".join(errors)
    )


def apply_near_lossless_opts(pipe, *, compile_model: bool, dtype: torch.dtype):
    """Enable speedups that do not change the math (within fp tolerance)."""
    torch.set_float32_matmul_precision("high")           # TF32 matmul
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Move the heavy module(s) to GPU + low precision. Attribute name varies, so
    # cast whatever nn.Modules the pipeline exposes.
    for attr in ("model", "vae", "transformer", "dit"):
        m = getattr(pipe, attr, None)
        if isinstance(m, torch.nn.Module):
            m.to(device="cuda", dtype=dtype)
            try:
                m.to(memory_format=torch.channels_last)
            except Exception:  # noqa: BLE001
                pass
            if compile_model:
                setattr(pipe, attr, torch.compile(m, mode="reduce-overhead", fullgraph=False))
    return pipe


def run(args):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    print(f"[shape] loading {args.model} …")
    pipe = load_pipeline(args.model)
    pipe = apply_near_lossless_opts(pipe, compile_model=args.compile, dtype=dtype)

    call_kwargs = dict(image=args.image)
    if args.steps:
        call_kwargs["num_inference_steps"] = args.steps   # opt-in lossy lever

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
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--compile", action="store_true", default=True, help="torch.compile (near-lossless)")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--steps", type=int, default=0, help="override sampling steps (LOSSY; 0=model default)")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
