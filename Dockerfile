# Football Vision inference / training image for NVIDIA GPUs (CUDA 12.1).
#   docker build -t football-vision .
#   docker run --gpus all -v "$PWD/data:/app/data" -v "$PWD/outputs:/app/outputs" \
#       football-vision --video data/clip_30fps.mp4
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The base image already ships CUDA 12.1 builds of torch/torchvision. Drop the
# local (macOS) torch pins so pip keeps them instead of pulling CPU/other-CUDA wheels.
COPY requirements.txt .
RUN grep -vE '^(torch|torchvision)==' requirements.txt > /tmp/requirements-docker.txt \
    && pip install --no-cache-dir -r /tmp/requirements-docker.txt \
    && python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

COPY src/ src/
COPY configs/ configs/

ENTRYPOINT ["python", "-m", "src.track"]
