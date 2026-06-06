#!/usr/bin/env python
"""Texture (PBR) a mesh with Hunyuan3D 2.1 on the DGX Spark.

Takes a mesh (e.g. the output of shape_infer.py) + the original image and bakes
albedo/metallic/roughness/normal, writing an OBJ+MTL+maps and a GLB (trimesh
conversion — no Blender). See PERFORMANCE.md for the optimization plan.

Needs models in the HF cache: tencent/Hunyuan3D-2.1 (paint) + facebook/dinov2-giant.
"""
import argparse
import os
import shutil
import sys
import time

HY3D = "/opt/hunyuan3d/hy3dpaint"


def main():
    p = argparse.ArgumentParser(description="Hunyuan3D 2.1 texture/PBR on DGX Spark")
    p.add_argument("--mesh", required=True, help="input mesh (.glb/.obj) to texture")
    p.add_argument("--image", required=True, help="reference image")
    p.add_argument("--out", default="/workspace/out/textured.glb", help="output GLB path")
    p.add_argument("--max-views", type=int, default=6, help="6-9 (more = better coverage, slower)")
    p.add_argument("--resolution", type=int, default=512, help="multiview res: 512 or 768")
    p.add_argument("--seed", type=int, default=42, help="-1 to randomize")
    p.add_argument("--compile", action="store_true", default=False,
                   help="torch.compile the multiview UNet (near-lossless; adds warmup)")
    args = p.parse_args()

    # The pipeline uses some cwd-relative paths; run from its dir and set the rest absolute.
    os.chdir(HY3D)
    if HY3D not in sys.path:
        sys.path.insert(0, HY3D)

    # Repo-provided torchvision compat shim (mocks transforms.functional_tensor)
    try:
        from utils.torchvision_fix import apply_fix
        apply_fix()
    except Exception as e:  # noqa: BLE001
        print(f"[texture] torchvision_fix skipped: {e}")

    import torch
    if args.seed is not None and args.seed >= 0:
        torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

    conf = Hunyuan3DPaintConfig(args.max_views, args.resolution)
    conf.multiview_cfg_path = os.path.join(HY3D, "cfgs/hunyuan-paint-pbr.yaml")
    conf.realesrgan_ckpt_path = os.path.join(HY3D, "ckpt/RealESRGAN_x4plus.pth")

    print(f"[texture] loading paint pipeline (views={args.max_views}, res={args.resolution}) …")
    pipe = Hunyuan3DPaintPipeline(conf)

    if args.compile:
        try:
            mv = pipe.models["multiview_model"]
            for attr in ("pipeline", "model", "unet"):
                tgt = getattr(mv, attr, None)
                unet = getattr(tgt, "unet", tgt)
                if isinstance(unet, torch.nn.Module):
                    setattr(tgt if tgt is not unet else mv, "unet", torch.compile(unet, mode="reduce-overhead"))
                    print(f"[opt] compiled multiview UNet via {attr}")
                    break
        except Exception as e:  # noqa: BLE001
            print(f"[opt] compile skipped: {e}")

    out_obj = "/workspace/out/_textured.obj"
    os.makedirs("/workspace/out", exist_ok=True)

    t0 = time.perf_counter()
    pipe(mesh_path=args.mesh, image_path=args.image, output_mesh_path=out_obj, save_glb=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    glb = out_obj.replace(".obj", ".glb")
    if os.path.exists(glb) and os.path.abspath(glb) != os.path.abspath(args.out):
        shutil.copy(glb, args.out)
    print(f"[texture] done in {dt:.1f}s -> {args.out}  (obj+maps at {out_obj})")


if __name__ == "__main__":
    main()
