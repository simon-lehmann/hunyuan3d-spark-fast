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
# full — adds the PBR texture pipeline. Source recon found this is far simpler
# than the community blueprint suggested:
#   - NO Blender: bpy only did OBJ->GLB; replaced with trimesh (patches/fix_bpy_glb.py)
#   - NO cupy: not imported in the inference path
#   - basicsr imports torchvision.transforms.functional_tensor (removed >=0.17): patched
#   - custom_rasterizer: a torch CUDAExtension; DifferentiableRenderer: a one-line c++ build
# Builds are fail-loud (no `|| true`) so nothing is silently broken.
###############################################################################
FROM base AS full

COPY requirements/shape.txt /tmp/shape.txt
COPY requirements/texture-extra.txt /tmp/texture-extra.txt
RUN uv pip install -r /tmp/shape.txt
RUN uv pip install -r /tmp/texture-extra.txt

# Patch basicsr for modern torchvision (functional_tensor -> functional)
COPY patches/fix_basicsr.py /tmp/fix_basicsr.py
RUN python /tmp/fix_basicsr.py

# Replace the bpy OBJ->GLB path with a trimesh one (no Blender build)
COPY patches/fix_bpy_glb.py /tmp/fix_bpy_glb.py
RUN python /tmp/fix_bpy_glb.py

# Fix the remesh call for modern trimesh (face_count= keyword)
COPY patches/fix_trimesh_simplify.py /tmp/fix_trimesh_simplify.py
RUN python /tmp/fix_trimesh_simplify.py

# Build the custom CUDA rasterizer (torch CUDAExtension, sm_121 via TORCH_CUDA_ARCH_LIST).
# --no-build-isolation so setup.py's `import torch` resolves against our venv.
RUN cd /opt/hunyuan3d/hy3dpaint/custom_rasterizer && \
    uv pip install -e . --no-build-isolation

# Build the DifferentiableRenderer mesh-inpaint helper (CPU pybind11).
# The shipped compile_mesh_painter.sh uses `python3-config` (absent in the uv standalone
# python), so it emits a wrongly-named, un-importable file. Build with the correct
# EXT_SUFFIX and verify the import here (fail-loud).
RUN cd /opt/hunyuan3d/hy3dpaint/DifferentiableRenderer && \
    EXT=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))") && \
    c++ -O3 -Wall -shared -std=c++11 -fPIC $(python -m pybind11 --includes) \
        mesh_inpaint_processor.cpp -o "mesh_inpaint_processor${EXT}" && \
    python -c "from mesh_inpaint_processor import meshVerticeInpaint; print('inpaint .so OK')"

# RealESRGAN weight used by the texture upscaler
RUN mkdir -p /opt/hunyuan3d/hy3dpaint/ckpt && \
    wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
        -P /opt/hunyuan3d/hy3dpaint/ckpt

# The compiled kernel links libc10.so (torch core); make torch's lib dir discoverable
# so the .so loads even if torch isn't imported first. (Placed late: keeps kernel cache.)
ENV LD_LIBRARY_PATH=/opt/venv/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH}

# Import smoke test: confirms kernels + trimesh-glb + pipeline import on aarch64
RUN cd /opt/hunyuan3d/hy3dpaint && python -c "import torch, custom_rasterizer; from DifferentiableRenderer.mesh_utils import convert_obj_to_glb; print('texture deps import OK')"

COPY scripts/ /workspace/scripts/
WORKDIR /workspace
ENTRYPOINT ["python"]
CMD ["scripts/benchmark.py", "--help"]
