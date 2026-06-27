# -*- coding: utf-8 -*-
import os
from pipeline_core import (
    INPUT_VIDEO, OUTPUT_DIR,
    transcribe_video, burn_subtitles, generate_captions, regularize_srt
)

SRT         = os.path.join(OUTPUT_DIR, "subs_en_whisper.srt")
VIDEO       = os.path.join(OUTPUT_DIR, "video_en_whisper.mp4")
META        = os.path.join(OUTPUT_DIR, "title_hashtags_en.txt")
TRANSCRIPT  = os.path.join(OUTPUT_DIR, "transcript_en.txt")

# 'cpu' по умолчанию; можно поставить WHISPER_DEVICE=cuda в compose/env
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")

def main():
    srt = transcribe_video(
        input_video=INPUT_VIDEO,
        srt_file=SRT,
        transcript_txt=TRANSCRIPT,
        target_lang="en",
        method="whisper",            # fast & precise
        whisper_device=WHISPER_DEVICE
    )
    srt = regularize_srt(srt)
    burn_subtitles(INPUT_VIDEO, srt, VIDEO)
    meta = generate_captions(TRANSCRIPT, META, target_lang="en")
    print("DONE (EN Whisper):", meta)

if __name__ == "__main__":
    main()
