#!/usr/bin/env python
"""Fix Hunyuan3D's remesh call for modern trimesh.

utils/simplify_mesh_utils.py calls `mesh.simplify_quadric_decimation(target_count)`,
but trimesh >= 4.x changed the signature to (percent, face_count, aggression) — a bare
positional int is read as `percent` and rejected ("must be between 0 and 1"). Pass it
as the `face_count` keyword instead. Idempotent.
"""
import pathlib

TARGET = pathlib.Path("/opt/hunyuan3d/hy3dpaint/utils/simplify_mesh_utils.py")
if not TARGET.exists():
    raise SystemExit(f"not found: {TARGET}")

src = TARGET.read_text(encoding="utf-8")
old = "simplify_quadric_decimation(target_count)"
new = "simplify_quadric_decimation(face_count=target_count)"
if old in src:
    TARGET.write_text(src.replace(old, new), encoding="utf-8")
    print(f"patched {TARGET}: simplify_quadric_decimation -> face_count=")
else:
    print(f"{TARGET}: already patched or call not found")
