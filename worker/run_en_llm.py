# -*- coding: utf-8 -*-
import os
from pipeline_core import (
    INPUT_VIDEO, OUTPUT_DIR,
    transcribe_video, burn_subtitles, generate_captions, regularize_srt
)

SRT         = os.path.join(OUTPUT_DIR, "subs_en_llm.srt")
VIDEO       = os.path.join(OUTPUT_DIR, "video_en_llm.mp4")
META        = os.path.join(OUTPUT_DIR, "title_hashtags_en_llm.txt")
TRANSCRIPT  = os.path.join(OUTPUT_DIR, "transcript_en_llm.txt")

# Whisper можно на cpu, LLM пойдёт в 4-бит на CUDA внутри core
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")

def main():
    srt = transcribe_video(
        input_video=INPUT_VIDEO,
        srt_file=SRT,
        transcript_txt=TRANSCRIPT,
        target_lang="en",
        method="llm",                # creative
        whisper_device=WHISPER_DEVICE
    )
    srt = regularize_srt(srt)
    burn_subtitles(INPUT_VIDEO, srt, VIDEO)
    meta = generate_captions(TRANSCRIPT, META, target_lang="en")
    print("DONE (EN LLM):", meta)

if __name__ == "__main__":
    main()
