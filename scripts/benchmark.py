#!/usr/bin/env python
"""Benchmark Hunyuan3D shape inference on the DGX Spark.

Runs a warmup (so torch.compile / CUDA-graph capture isn't counted), then N timed
runs, and prints a Markdown table row ready to paste into PERFORMANCE.md.
"""
import argparse
import statistics
import time

import torch

import shape_infer


def main():
    p = argparse.ArgumentParser(description="Benchmark Hunyuan3D shape inference")
    p.add_argument("--model", default="tencent/Hunyuan3D-2.1")
    p.add_argument("--image", required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="fp16")
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--flashvdm", action="store_true", default=True)
    p.add_argument("--no-flashvdm", dest="flashvdm", action="store_false")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=42, help="fix RNG for reproducible A/B (-1 = random)")
    p.add_argument("--save-first", default="", help="export the first mesh for a quality check")
    args = p.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    pipe = shape_infer.load_pipeline(args.model, dtype=dtype)
    pipe = shape_infer.apply_near_lossless_opts(pipe, compile_model=args.compile, dtype=dtype, flashvdm=args.flashvdm)

    call_kwargs = dict(image=args.image)
    if args.steps:
        call_kwargs["num_inference_steps"] = args.steps
    if args.seed is not None and args.seed >= 0:
        call_kwargs["generator"] = torch.Generator(device="cuda").manual_seed(args.seed)

    def one():
        t0 = time.perf_counter()
        out = pipe(**call_kwargs)
        torch.cuda.synchronize()
        return (out[0] if isinstance(out, (list, tuple)) else out), time.perf_counter() - t0

    print(f"[bench] warmup x{args.warmup} (compile/graph capture not timed)…")
    first_mesh = None
    for i in range(args.warmup):
        first_mesh, _ = one()

    if args.save_first and first_mesh is not None:
        first_mesh.export(args.save_first)
        print(f"[bench] saved warmup mesh -> {args.save_first} (inspect for quality)")

    times = []
    for i in range(args.runs):
        _, dt = one()
        times.append(dt)
        print(f"[bench] run {i+1}/{args.runs}: {dt:.2f}s")

    mean = statistics.mean(times)
    std = statistics.pstdev(times) if len(times) > 1 else 0.0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print("\n=== RESULT ===")
    print(f"mean {mean:.2f}s  ±{std:.2f}  (min {min(times):.2f}, max {max(times):.2f}, n={args.runs})")
    print(f"peak GPU mem: {peak_gb:.1f} GB")
    print("\nMarkdown row for PERFORMANCE.md:")
    print(f"| baseline | {args.steps or 'default'} | {args.dtype} | "
          f"{'on' if args.compile else 'off'} | {mean:.1f} | — | peak {peak_gb:.1f}GB |")


if __name__ == "__main__":
    main()
