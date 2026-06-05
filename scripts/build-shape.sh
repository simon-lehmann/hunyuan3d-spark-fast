#!/usr/bin/env bash
# Build the shape-only image (fast: no Blender, no texture kernels).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-hunyuan3d-spark:shape}"
echo ">>> building $TAG (target=shape) on $(uname -m)"
DOCKER_BUILDKIT=1 docker build --target shape -t "$TAG" .
echo ">>> done. smoke test:"
echo "    docker compose run --rm shape python scripts/shape_infer.py --image assets/demo.png --out /workspace/out/demo.glb"
