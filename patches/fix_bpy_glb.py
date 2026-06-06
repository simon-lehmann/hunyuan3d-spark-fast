#!/usr/bin/env python
"""Remove the Blender (bpy) dependency from Hunyuan3D's texture pipeline.

bpy is used in exactly one place — `DifferentiableRenderer/mesh_utils.py:convert_obj_to_glb`,
a final OBJ->GLB format conversion. Building Blender as a Python module from source on aarch64
is the single biggest install cost, so we replace that function with a trimesh implementation
and drop `import bpy`. The pipeline still writes the full textured OBJ + MTL + PBR maps via
`save_obj_mesh` (which never used bpy), so nothing is lost — we just convert with trimesh and
preserve PBR (base color + packed metallic-roughness + normal) in the GLB.

Idempotent.
"""
import pathlib

TARGET = pathlib.Path("/opt/hunyuan3d/hy3dpaint/DifferentiableRenderer/mesh_utils.py")
if not TARGET.exists():
    raise SystemExit(f"mesh_utils.py not found at {TARGET}")

src = TARGET.read_text(encoding="utf-8")

REPLACEMENT = '''

# --- aarch64/Spark patch: trimesh-based OBJ->GLB (no Blender/bpy) ---
def convert_obj_to_glb(obj_path, glb_path, shade_type="SMOOTH", auto_smooth_angle=60, merge_vertices=False):
    """Convert a textured OBJ (+MTL+PBR maps) to GLB using trimesh, preserving PBR."""
    import os as _os
    import numpy as _np
    import trimesh as _trimesh
    from PIL import Image as _Image
    try:
        mesh = _trimesh.load(obj_path, process=False)
        if isinstance(mesh, _trimesh.Scene):
            mesh = mesh.to_geometry()
        base = _os.path.splitext(obj_path)[0]

        def _load(suffix):
            for ext in (".jpg", ".png"):
                p = base + suffix + ext
                if _os.path.exists(p):
                    return _Image.open(p).convert("RGB")
            return None

        diffuse = _load("")
        metallic = _load("_metallic")
        rough = _load("_roughness")
        normal = _load("_normal")
        uv = getattr(getattr(mesh, "visual", None), "uv", None)

        if diffuse is not None and uv is not None:
            mat_kwargs = {"baseColorTexture": diffuse}
            if metallic is not None or rough is not None:
                ref = rough if rough is not None else metallic
                size = ref.size
                g = _np.array((rough if rough is not None else _Image.new("L", size, 255)).convert("L"))
                b = _np.array((metallic if metallic is not None else _Image.new("L", size, 0)).convert("L"))
                mr = _np.stack([_np.zeros_like(g), g, b], axis=-1).astype("uint8")  # glTF: G=rough, B=metal
                mat_kwargs["metallicRoughnessTexture"] = _Image.fromarray(mr)
                mat_kwargs["metallicFactor"] = 1.0
                mat_kwargs["roughnessFactor"] = 1.0
            if normal is not None:
                mat_kwargs["normalTexture"] = normal
            mat = _trimesh.visual.material.PBRMaterial(**mat_kwargs)
            mesh.visual = _trimesh.visual.TextureVisuals(uv=uv, material=mat)

        mesh.export(glb_path)
        return True
    except Exception as _e:  # noqa: BLE001
        print(f"convert_obj_to_glb (trimesh) failed: {_e}")
        return False
'''

changed = False

# 1) neutralise the top-level `import bpy` so the module imports without Blender
if "\nimport bpy\n" in src:
    src = src.replace("\nimport bpy\n", "\n# import bpy  # removed: replaced with trimesh (aarch64/Spark)\n")
    changed = True

# 2) append the trimesh override (last definition wins, shadows the bpy one)
if "aarch64/Spark patch: trimesh-based OBJ->GLB" not in src:
    src = src + REPLACEMENT
    changed = True

if changed:
    TARGET.write_text(src, encoding="utf-8")
    print(f"patched {TARGET}: bpy removed, trimesh convert_obj_to_glb installed")
else:
    print(f"{TARGET} already patched")
