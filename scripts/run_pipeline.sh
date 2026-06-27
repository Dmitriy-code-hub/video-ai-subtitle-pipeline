#!/usr/bin/env bash
set -euo pipefail

# убедимся, что сервис поднят
docker compose up -d

# запустим пайплайн внутри контейнера с нужными env
docker compose exec video_mvp bash -lc \
'PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUDA_VISIBLE_DEVICES=0 python3 worker/pipeline_old.py'
