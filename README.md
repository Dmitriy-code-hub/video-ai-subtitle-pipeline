# Video AI Subtitle Pipeline

Applied AI prototype for video transcription, subtitle generation, translation, and title/hashtag generation.

The project processes input video/audio files and produces transcripts, subtitles, and generated metadata using speech-to-text and LLM-based post-processing.

## Main features

- Video/audio processing pipeline
- Speech-to-text transcription
- Subtitle generation
- LLM-based subtitle/text refinement
- Title and hashtag generation
- Docker-based execution
- CLI scripts for running different pipeline modes

## Technical stack

- Python
- Whisper-style speech recognition workflow
- LLM-based text processing
- Docker
- Shell scripts
- Subtitle formats: SRT / ASS

## Repository structure

- `worker/` — pipeline logic and CLI runners
- `backend/` — backend package structure
- `scripts/` — execution scripts
- `Dockerfile` — container setup
- `docker-compose.yml` — container orchestration
- `.env.example` — example environment configuration

## Data note

Input videos, audio files, generated subtitles, transcripts, model files, local environments, and real `.env` files are not included.

This repository contains code only.
