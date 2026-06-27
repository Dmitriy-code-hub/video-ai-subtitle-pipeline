# -*- coding: utf-8 -*-
import os, re, gc, json, subprocess
from collections import Counter
from typing import List, Optional
import torch
import pysubs2
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ====== ПУТИ / МОДЕЛИ ======
INPUT_VIDEO  = os.getenv("INPUT_VIDEO")
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "/app/data/output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

WHISPER_DIR  = os.getenv("WHISPER_MODEL_PATH", "/app/data/models/whisper_large_v3")
MISTRAL_DIR  = os.getenv("MISTRAL_MODEL_PATH", "/app/data/models/mistral_local")

# стабильные env для bnb/alloc
os.environ.setdefault("BNB_CUDA_VERSION", "121")
os.environ.setdefault("BITSANDBYTES_NOWELCOME", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.8")


# ====== УТИЛЫ ======
def extract_wav(input_video: str) -> str:
    wav_path = os.path.splitext(input_video)[0] + ".wav"
    cmd = ["ffmpeg", "-y", "-i", input_video, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav_path]
    subprocess.run(cmd, check=True)
    return wav_path


def _load_whisper(device: str = "cpu") -> WhisperModel:
    # device: 'cpu' | 'cuda'
    try:
        compute = "float16" if (device == "cuda") else "int8"
        return WhisperModel(WHISPER_DIR, device=device, compute_type=compute)
    except Exception:
        # безопасный фолбэк
        return WhisperModel(WHISPER_DIR, device="cpu", compute_type="int8")


def _load_llm_4bit_cuda(path: str):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for LLM")
    gc.collect()
    try:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        pass

    bnb4 = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    print("[LLM] Loading 4-bit model on CUDA…")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        quantization_config=bnb4,
        torch_dtype=torch.float16,
        device_map={"": "cuda"},
        low_cpu_mem_usage=True,
    )
    return model, tok


def llm_translate_lines(lines: List[str], target_lang: str) -> List[str]:
    """Строго помимо пояснений. Переводим построчно (устойчивее к «болтовне» модели)."""
    if not lines:
        return lines
    target_lang = (target_lang or "en").lower()
    lang_name = {"en": "English", "uk": "Ukrainian"}.get(target_lang, "English")

    model, tok = _load_llm_4bit_cuda(MISTRAL_DIR)
    device = next(model.parameters()).device

    sys_prompt = (
        "You are a precise subtitle translator. "
        "Translate the user text ONLY into the target language. "
        "Keep meaning, stay concise. No notes, no explanations, no quotes."
    )

    out = []
    for t in lines:
        t = (t or "").strip()
        if not t:
            out.append("")
            continue
        user_prompt = f"Target language: {lang_name}\nText:\n{t}"
        if hasattr(tok, "apply_chat_template") and tok.apply_chat_template is not None:
            messages = [
                {"role":"system","content":sys_prompt},
                {"role":"user","content":user_prompt},
            ]
            model_input = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            model_input = sys_prompt + "\n\n" + user_prompt

        inputs = tok(model_input, return_tensors="pt").to(device)
        eos_id = tok.eos_token_id or getattr(model.config, "eos_token_id", None)
        pad_id = tok.pad_token_id or eos_id
        with torch.inference_mode():
            gen = model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.2,
                top_p=0.95,
                do_sample=True,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                use_cache=True,
            )
        gen_ids = gen[0][inputs["input_ids"].shape[-1]:]
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        out.append(txt)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try: torch.cuda.ipc_collect()
        except: pass

    return out


# ====== ТРАНСКРИПЦИЯ + (ОПЦ.) ПЕРЕВОД ======
def transcribe_video(
    input_video: str,
    srt_file: str,
    transcript_txt: str,
    target_lang: str,
    method: str = "whisper",       # 'whisper' | 'llm'
    whisper_device: str = "cpu"    # 'cpu' | 'cuda'
) -> str:
    """
    1) ASR (Whisper)
    2) (опц.) перевод (Whisper->EN или LLM->EN/UK)
    3) SRT + transcript.txt
    """
    print(">> Transcribe…")
    wav = extract_wav(input_video)
    wm = _load_whisper(device=whisper_device)

    # базовая транскрибация
    base_segments, info = wm.transcribe(
        wav, beam_size=5, vad_filter=True, condition_on_previous_text=True, temperature=0.0
    )

    # источник (инфо)
    src_lang = (getattr(info, "language", "") or "").lower()
    print(f">> Detected language: {src_lang.upper() if src_lang else 'UNK'}")

    # генератор -> список (один раз!)
    base_segments_list = list(base_segments)
    base_texts = [(s.text or "").strip() for s in base_segments_list]

    tgt = (target_lang or "en").lower()
    if tgt not in {"en","uk"}:
        tgt = "en"
    need_tr = bool(src_lang) and (tgt != src_lang)

    if need_tr and method == "whisper" and tgt == "en":
        tr_segments, _ = wm.transcribe(
            wav, task="translate", beam_size=5, vad_filter=True,
            condition_on_previous_text=True, temperature=0.0
        )
        final_segments = list(tr_segments)
        final_texts = [(s.text or "").strip() for s in final_segments]
        print(">> Translation via Whisper → EN")
    elif need_tr:
        print(f">> Translation via LLM → {tgt.upper()}")
        final_segments = list(base_segments_list)
        final_texts = llm_translate_lines(base_texts, tgt)
    else:
        final_segments = list(base_segments_list)
        final_texts = base_texts

    # SRT + transcript
    subs = pysubs2.SSAFile()
    with open(transcript_txt, "w", encoding="utf-8") as ftxt:
        for seg, text in zip(final_segments, final_texts):
            start = int(seg.start * 1000)
            end   = int(seg.end * 1000)
            subs.events.append(pysubs2.SSAEvent(start=start, end=end, text=text))
            ftxt.write(text + "\n")

    subs.save(srt_file)

    # sanity check
    try:
        if os.path.getsize(srt_file) < 5:
            raise RuntimeError("Empty SRT after transcription.")
    except Exception as e:
        print(f"[WARN] SRT sanity check: {e}")

    print(f">> Saved SRT: {srt_file}")
    return srt_file


# ====== ПРОЖИГ СУБТИТРОВ ======
def burn_subtitles(input_video: str, srt_file: str, output_video: str):
    print(">> Burn-in subtitles…")
    srt_file = os.path.abspath(srt_file)
    if not os.path.exists(srt_file) or os.path.getsize(srt_file) == 0:
        raise FileNotFoundError(f"SRT empty or missing: {srt_file}")

    ass_path = os.path.splitext(srt_file)[0] + ".ass"
    subs = pysubs2.load(srt_file, encoding="utf-8")
    if "Default" not in subs.styles:
        subs.styles["Default"] = pysubs2.SSAStyle()
    st = subs.styles["Default"]
    st.fontsize = 28
    st.primarycolor = pysubs2.Color(255,255,255,0)
    st.outline = 2
    st.shadow = 0
    st.borderstyle = 1
    subs.save(ass_path)

    vf = f"ass='{ass_path}'"
    cmd = ["ffmpeg", "-y", "-i", input_video, "-vf", vf, "-c:a", "aac", "-b:a", "192k", output_video]
    subprocess.run(cmd, check=True)
    print(f">> Burned video saved: {output_video}")


# ====== КЭПШЕНЫ (TITLE/HOOK/TAGS) ======
_UA_STOP = {
    "і","й","та","або","але","як","що","це","цей","ця","ці","ті","той","такий","таке","так","ні",
    "в","у","на","до","з","із","за","від","під","над","про","для","без","через","між","перед",
    "я","ми","ви","вони","він","вона","воно","мене","мені","тебе","тобі","нам","вас","їх",
    "є","було","були","бути","може","має","мають","буде","тут","там","ось","ще","вже","лише",
}
_EN_STOP = {
    "the","a","an","to","of","in","on","and","or","for","with","is","are","was","were",
    "be","been","being","it","this","that","there","here","your","you","we","they","he","she",
    "his","her","their","our","i","me","my","mine","yours","just","very","only","not","no","yes",
}

def _extract_allowed_tokens(text: str) -> List[str]:
    # буквы латиницы и кириллицы + цифры/дефисы/подчёркивания
    toks = re.findall(r"[A-Za-zА-Яа-яЇїІіЄєҐґ0-9][A-Za-zА-Яа-яЇїІіЄєҐґ0-9\-_]+", text)
    low = [t.strip().lower() for t in toks if len(t.strip()) >= 2]
    cnt = Counter(low)
    for stop in (_UA_STOP | _EN_STOP):
        cnt.pop(stop, None)
    # выкинуть совсем «служебные» токены
    bad = {"spk1","spk2","emo","pru","translation","ukrainian","english","provided","meaning","term"}
    for b in bad:
        cnt.pop(b, None)
    return [w for w,_ in cnt.most_common(40)]


def generate_captions(transcript_path: str, out_file: str, target_lang: str = "en"):
    """
    Генерит title/hook/tags на языке target_lang.
    Теги — только из слов транскрипта (whitelist + пост-фильтр).
    """
    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript = f.read().strip()

    allowed = _extract_allowed_tokens(transcript)
    allowed_set = set(allowed)
    allowed_str = ", ".join(allowed)

    # LLM для заголовка/хука; теги после — жёстко фильтруем
    model, tok = _load_llm_4bit_cuda(MISTRAL_DIR)
    device = next(model.parameters()).device
    lang_name = {"en":"English","uk":"Ukrainian"}.get((target_lang or "en").lower(), "English")

    prompt = (
        "You create social-media metadata strictly from transcript.\n"
        f"Target language: {lang_name}\n\n"
        "Rules:\n"
        "- Use ONLY the allowed words/phrases for TAGS.\n"
        "- No English if target is not English.\n"
        "- No extra notes.\n\n"
        f"Allowed TAG tokens: [{allowed_str}]\n\n"
        "Output STRICT JSON only:\n"
        "{\n"
        '  "title": "...",\n'
        '  "hook": "...",\n'
        '  "tags": ["...", "...", "..."]\n'
        "}\n\n"
        "Transcript:\n"
        f"{transcript[:4000]}"
    )

    if hasattr(tok, "apply_chat_template") and tok.apply_chat_template is not None:
        messages = [
            {"role":"system","content":"Return STRICT JSON only."},
            {"role":"user","content":prompt},
        ]
        model_input = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        model_input = prompt

    inputs = tok(model_input, return_tensors="pt").to(device)
    eos_id = tok.eos_token_id or getattr(model.config, "eos_token_id", None)
    pad_id = tok.pad_token_id or eos_id
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.2,
            top_p=0.95,
            do_sample=True,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[-1]:]
    raw = tok.decode(gen_ids, skip_special_tokens=True).strip()

    # сохранить сырой ответ рядом
    try:
        raw_path = os.path.join(os.path.dirname(out_file), "raw_llm.txt")
        with open(raw_path, "w", encoding="utf-8") as f: f.write(raw)
    except Exception:
        pass

    data = None
    m = re.search(r"\{.*?\}", raw, re.S)
    if m:
        try: data = json.loads(m.group(0))
        except Exception: data = None
    title = (data or {}).get("title") or ""
    hook  = (data or {}).get("hook")  or ""
    tags  = (data or {}).get("tags")  or []

    # пост-фильтр тегов
    clean = []
    seen = set()
    for t in tags:
        base = str(t).strip().lstrip("#").lower().replace(" ", "_").replace("-", "_")
        if base in allowed_set and base and base not in seen:
            clean.append("#"+base)
            seen.add(base)
        if len(clean) >= 12: break

    # фолбэк теги — просто топ-allowed
    if not clean:
        clean = ["#"+w for w in allowed[:8]]

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"TITLE: {title.strip()}\n")
        f.write(f"HOOK: {hook.strip()}\n")
        f.write("TAGS: " + " ".join(clean) + "\n")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try: torch.cuda.ipc_collect()
        except: pass

    return {"title": title.strip(), "hook": hook.strip(), "tags": clean}

# pipeline_core.py
def regularize_srt(path_in, path_out=None, min_gap_ms=120, merge_window_ms=1000):
    import srt, datetime as dt, pathlib as p
    path_in = p.Path(path_in)
    path_out = p.Path(path_out) if path_out else path_in
    items = list(srt.parse(path_in.read_text(encoding="utf-8")))
    items.sort(key=lambda x: x.start)

    def norm(txt):  # нормализатор текста для сравнения
        return " ".join(txt.split()).strip().lower()

    out = []
    for it in items:
        it.content = it.content.strip()
        if not out:
            out.append(it); continue
        prev = out[-1]

        # 1) Склейка соседних дублей (одинаковый текст, зазор < merge_window)
        if norm(prev.content) == norm(it.content) and (it.start - prev.end) <= dt.timedelta(milliseconds=merge_window_ms):
            prev.end = max(prev.end, it.end)
            continue

        # 2) Гарантируем монотонность и минимальный зазор
        if it.start <= prev.end:
            it.start = prev.end + dt.timedelta(milliseconds=min_gap_ms)
            if it.end <= it.start:
                it.end = it.start + dt.timedelta(milliseconds=1500)  # дефолтная длина 1.5s

        out.append(it)

    path_out.write_text(srt.compose(out), encoding="utf-8")
    return str(path_out)

