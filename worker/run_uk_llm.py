# worker/run_uk_llm.py
# -*- coding: utf-8 -*-
import os
from pipeline_core import (
    INPUT_VIDEO, OUTPUT_DIR,
    transcribe_video, burn_subtitles, generate_captions,
    regularize_srt,
)

SRT         = os.path.join(OUTPUT_DIR, "subs_uk_llm.srt")
VIDEO       = os.path.join(OUTPUT_DIR, "video_uk_llm.mp4")
META        = os.path.join(OUTPUT_DIR, "title_hashtags_uk.txt")
TRANSCRIPT  = os.path.join(OUTPUT_DIR, "transcript_uk.txt")

WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")

def main():
    srt = transcribe_video(
        input_video=INPUT_VIDEO,
        srt_file=SRT,
        transcript_txt=TRANSCRIPT,
        target_lang="uk",
        method="llm",
        whisper_device=WHISPER_DEVICE
    )

    # ← РЕГУЛЯТОР МЕЖДУ транскрипцией и прожаркой
    srt = regularize_srt(srt)

    burn_subtitles(INPUT_VIDEO, srt, VIDEO)
    meta = generate_captions(TRANSCRIPT, META, target_lang="uk")
    print("DONE (UK LLM):", meta)

if __name__ == "__main__":
    main()


# docker compose up -d

# docker exec -it   -e INPUT_VIDEO=/app/data/input/english_sample.mp4   -e OUTPUT_DIR=/app/data/output   video_mvp bash -c "cd /app/worker && python3 run_uk_llm.py"