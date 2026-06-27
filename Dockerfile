FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV HF_HOME=/app/data/hf_cache
ENV PIP_NO_CACHE_DIR=1
# уберём предупреждение bitsandbytes и настроим аллокатор
ENV BNB_CUDA_VERSION=121
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.8

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip ffmpeg git wget libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Torch под CUDA 12.1 (на этом index ставится wheel с cu121)
RUN pip3 install --upgrade pip \
 && pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 torch==2.1.2

# ВАЖНО: сначала bnb + triton + numpy<2
RUN pip3 install --no-cache-dir bitsandbytes==0.43.2 triton==2.1.0 numpy==1.26.4

# Остальные зависимости (без torch/torchaudio!)
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt


COPY . .
RUN ln -sf /usr/bin/python3 /usr/bin/python

CMD ["bash","-lc","tail -f /dev/null"]
