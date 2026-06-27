# -*- coding: utf-8 -*-
import sys

def ask(prompt, valid):
    v = input(prompt).strip().lower()
    while v not in valid:
        v = input(f"Select {', '.join(valid)}: ").strip().lower()
    return v

def main():
    print("=== Select language ===")
    print("[1] English")
    print("[2] Українська")
    lang = ask("Select 1/2: ", {"1", "2"})

    if lang == "1":
        print("\nEnglish mode:")
        print("[1] FAST & PRECISE (Whisper translate)")
        print("[2] CREATIVE (LLM translate)")
        mode = ask("Select 1/2: ", {"1", "2"})
        if mode == "1":
            from run_en_whisper import main as run
        else:
            from run_en_llm import main as run
        run()
    else:
        from run_uk_llm import main as run
        run()

if __name__ == "__main__":
    main()
