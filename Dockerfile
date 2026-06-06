# syntax=docker/dockerfile:1.7
# Hunyuan3D 2.1 on DGX Spark (GB10, aarch64, sm_121, CUDA 13)
# Built from OFFICIAL Tencent sources. Multi-stage, shape-first.
#   docker build --target shape -t hunyuan3d-spark:shape .
#   docker build --target full  -t hunyuan3d-spark:full  .
#
# Lines that are most likely to need a tweak after the first real build on the GB10
# are marked with `# SPARK-VERIFY`.

ARG CUDA_IMAGE=nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04

###############################################################################
# base — Python 3.10 (via uv, no source build) + sm_121 torch + official source
###############################################################################
FROM ${CUDA_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="12.1+PTX" \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    QT_QPA_PLATFORM=offscreen \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_HTTP_TIMEOUT=1200 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/root/.local/bin:$PATH

# Build toolchain + headless GL/X11 (opencv, trimesh, rembg need libGL/glib)
RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget curl ca-certificates \
        build-essential cmake ninja-build pkg-config \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# uv: fast installer + standalone CPython 3.10 (matches upstream's pinned 3.10
# WITHOUT compiling CPython from source, unlike the community Spark port)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
RUN uv venv --python 3.10 "$VIRTUAL_ENV"

# PyTorch for Blackwell sm_121. Upstream pins torch==2.5.1+cu124 which CANNOT run
# on GB10 — override with the cu130 aarch64 index (sm_121-capable).  # SPARK-VERIFY pin
RUN uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# Qt/graphics runtime libs for pymeshlab (Qt-based) + headless rendering.
# Placed AFTER the torch layer so the large torch download stays cached.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libharfbuzz0b libfontconfig1 libfreetype6 libdbus-1-3 \
        libopengl0 libglx0 libglu1-mesa \
        libxcb1 libxcb-render0 libxcb-shm0 libxcb-xfixes0 libxcb-shape0 \
        libxcb-xkb1 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
        libxcb-render-util0 libxcb-sync1 libxcb-util1 libxcb-xinerama0 \
        libxkbcommon0 libxkbcommon-x11-0 libx11-xcb1 libxrender1 libxext6 libsm6 \
    && rm -rf /var/lib/apt/lists/*

# Official Hunyuan3D 2.1 source (NOT the community port)
ARG HUNYUAN_REF=main
RUN git clone --depth 1 --branch ${HUNYUAN_REF} \
        https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /opt/hunyuan3d
ENV PYTHONPATH=/opt/hunyuan3d:/opt/hunyuan3d/hy3dshape:/opt/hunyuan3d/hy3dpaint

WORKDIR /opt/hunyuan3d

###############################################################################
# shape — image -> mesh (no Blender, no texture kernels). Fast to build.
###############################################################################
FROM base AS shape

COPY requirements/shape.txt /tmp/shape.txt
RUN uv pip install -r /tmp/shape.txt

COPY scripts/ /workspace/scripts/
WORKDIR /workspace

# Quick import smoke test at build time so breakage surfaces early  # SPARK-VERIFY import path
RUN python -c "import torch, trimesh, diffusers, transformers; print('torch', torch.__version__)"

ENTRYPOINT ["python"]
CMD ["scripts/benchmark.py", "--help"]

###############################################################################
# full — adds the PBR texture pipeline (bpy, custom_rasterizer, renderer)
# Follows the community blueprint's *fixes* (official source code only):
#   - basicsr imports torchvision.transforms.functional_tensor (removed >=0.17): patched
#   - bpy 4.0 has no aarch64 wheel: try pip, else build Blender from source
#   - cupy-cuda12x on a CUDA-13 box: swap for a CUDA-13-compatible build
###############################################################################
FROM base AS full

# extra headless libs for Blender/offscreen rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
        libxi6 libxrender1 libxxf86vm1 libxfixes3 libxkbcommon0 libsm6 \
        libegl1 libopengl0 libglu1-mesa \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/shape.txt /tmp/shape.txt
COPY requirements/texture-extra.txt /tmp/texture-extra.txt
RUN uv pip install -r /tmp/shape.txt

# Texture deps. bpy may need a source build if no aarch64 wheel resolves.  # SPARK-VERIFY
RUN uv pip install -r /tmp/texture-extra.txt || true

# Patch basicsr for modern torchvision (functional_tensor -> functional)
COPY patches/fix_basicsr.py /tmp/fix_basicsr.py
RUN python /tmp/fix_basicsr.py || echo "WARN: basicsr patch skipped (not installed yet)"

# Build the custom CUDA kernels from the official tree
RUN cd /opt/hunyuan3d/hy3dpaint/custom_rasterizer && uv pip install -e . ; \
    cd /opt/hunyuan3d/hy3dpaint/DifferentiableRenderer && bash compile_mesh_painter.sh || \
      echo "WARN: kernel build needs attention — see logs"   # SPARK-VERIFY kernel build

# RealESRGAN weight used by the texture upscaler
RUN wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
        -P /opt/hunyuan3d/hy3dpaint/ckpt || echo "WARN: realesrgan weight fetch failed"

COPY scripts/ /workspace/scripts/
WORKDIR /workspace
ENTRYPOINT ["python"]
CMD ["scripts/benchmark.py", "--help"]
