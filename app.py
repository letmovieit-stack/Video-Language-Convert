import os
import re
import shutil
import tempfile
import subprocess
import traceback
import sys
from dataclasses import dataclass
from datetime import timedelta

import gradio as gr
import ffmpeg
import srt
from pydub import AudioSegment
from faster_whisper import WhisperModel

import argostranslate.package
import argostranslate.translate


# =========================
# Paths / Folders
# =========================
OUTPUT_DIR = "outputs"
TEMP_DIR = "temp"
PIPER_EXE = os.path.join("piper", "piper.exe")
VOICES_DIR = "voices"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(VOICES_DIR, exist_ok=True)

# Make stdout/stderr tolerant on Windows
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# =========================
# Language Maps
# =========================
LANG_CODE_MAP = {
    "Chinese": "zh",
    "English": "en",
    "Indonesian": "id",
    "Vietnamese": "vi",
    "German": "de",
    "French": "fr",
    "Spanish": "es",
    "Hindi": "hi",
}


# Piper voice filenames usually start with locale like "en_US", "id_ID", etc.
# We'll auto-pick any .onnx in ./voices that matches these prefixes.
PIPER_PREFIXES = {
    "en": ["en_US", "en_GB", "en_AU", "en_CA"],
    "zh": ["zh_CN", "zh_TW", "zh_HK"],
    "id": ["id_ID"],
    "th": ["th_TH"],
    "ms": ["ms_MY"],
    "vi": ["vi_VN"],
    "ko": ["ko_KR"],
    "ja": ["ja_JP"],
    "de": ["de_DE"],
    "fr": ["fr_FR"],
    "es": ["es_ES", "es_MX"],
    "hi": ["hi_IN"],
}


# =========================
# Helpers
# =========================
def safe_name(path: str) -> str:
    base = os.path.basename(path)
    base = re.sub(r"[^\w\-. ]+", "_", base)
    return base


def run_cmd(cmd: list[str]) -> str:
    """
    Run external command and capture output safely on Windows.
    Force UTF-8 decode + replace to avoid GBK crashes on special chars (e.g., ♪).
    """
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if p.returncode != 0:
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n\n{p.stdout}")
    return p.stdout


def extract_audio_wav(video_path: str, wav_path: str, sr: int = 16000):
    """
    Extract mono 16k wav for ASR stability.
    """
    (
        ffmpeg.input(video_path)
        .output(wav_path, ac=1, ar=sr, format="wav")
        .overwrite_output()
        .run(quiet=True)
    )


# =========================
# Step 2: Demucs Vocal Separation (MP3 output to avoid torchaudio/torchcodec issues)
# =========================
def demucs_vocal_separation(audio_wav: str, work_dir: str) -> str:
    """
    Use demucs to separate vocals.
    IMPORTANT: Force MP3 output so Demucs uses ffmpeg encoder (avoids torchaudio.save + torchcodec DLL issues).
    Return a 16k mono wav vocals track for ASR.
    """
    demucs_out = os.path.join(work_dir, "demucs_out")
    os.makedirs(demucs_out, exist_ok=True)

    cmd = [
        "python", "-m", "demucs",
        "-n", "htdemucs",
        "--mp3", "--mp3-bitrate", "192",
        "-o", demucs_out,
        audio_wav
    ]
    run_cmd(cmd)

    track = os.path.splitext(os.path.basename(audio_wav))[0]
    vocals_mp3 = os.path.join(demucs_out, "htdemucs", track, "vocals.mp3")

    if not os.path.exists(vocals_mp3):
        # fallback: return original
        return audio_wav

    vocals_wav = os.path.join(work_dir, f"{track}_vocals.wav")
    (
        ffmpeg.input(vocals_mp3)
        .output(vocals_wav, ac=1, ar=16000, format="wav")
        .overwrite_output()
        .run(quiet=True)
    )
    return vocals_wav


# =========================
# Step 3: Whisper ASR (auto-detect source language)
# =========================
def whisper_to_srt(audio_path: str, srt_path: str, model_size: str = "medium", device: str = "cpu") -> str:
    """
    Transcribe audio and write SRT. Return detected language code (e.g., 'zh', 'en', 'id' ...).
    """
    model = WhisperModel(model_size, device=device, compute_type="int8")
    segments, info = model.transcribe(audio_path, vad_filter=True, beam_size=5)

    subs = []
    idx = 1
    for seg in segments:
        start = timedelta(seconds=float(seg.start))
        end = timedelta(seconds=float(seg.end))
        subs.append(srt.Subtitle(index=idx, start=start, end=end, content=seg.text.strip()))
        idx += 1

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt.compose(subs))

    return getattr(info, "language", "unknown") or "unknown"


# =========================
# Step 4: Argos Translate (auto from->to, fallback via English)
# =========================
def ensure_argos_model(from_code: str, to_code: str):
    argostranslate.package.update_package_index()
    available = argostranslate.package.get_available_packages()
    pkg = next((p for p in available if p.from_code == from_code and p.to_code == to_code), None)
    if pkg is None:
        raise RuntimeError(f"Argos package not found: {from_code} -> {to_code}")
    path = pkg.download()
    argostranslate.package.install_from_path(path)


def translate_srt_auto(in_srt: str, out_srt: str, from_code: str, to_code: str, route: str = "auto", pivot: str = "en"):
    """
    route:
      - auto: try direct from->to, else from->en->to
      - direct: force direct from->to (error if missing)
      - via_english: force from->en->to (or en->to if from==en)
    """
    with open(in_srt, "r", encoding="utf-8") as f:
        subs = list(srt.parse(f.read()))

    def t(text: str, a: str, b: str) -> str:
        return argostranslate.translate.translate(text, a, b)

    if from_code == "unknown":
        # If Whisper fails to detect, best-effort: assume English
        from_code = "en"

    direct_ok = False

    if route == "direct":
        ensure_argos_model(from_code, to_code)
        direct_ok = True
    elif route == "via_english":
        if from_code == pivot:
            ensure_argos_model(pivot, to_code)
        else:
            ensure_argos_model(from_code, pivot)
            ensure_argos_model(pivot, to_code)
    else:
        # auto
        try:
            ensure_argos_model(from_code, to_code)
            direct_ok = True
        except Exception:
            # fallback via English
            if from_code == pivot:
                ensure_argos_model(pivot, to_code)
            else:
                ensure_argos_model(from_code, pivot)
                ensure_argos_model(pivot, to_code)

    new_subs = []
    for sub in subs:
        txt = (sub.content or "").strip()
        if not txt:
            new_subs.append(srt.Subtitle(sub.index, sub.start, sub.end, ""))
            continue

        if direct_ok:
            out_txt = t(txt, from_code, to_code)
        else:
            if from_code == pivot:
                out_txt = t(txt, pivot, to_code)
            else:
                mid = t(txt, from_code, pivot)
                out_txt = t(mid, pivot, to_code)

        new_subs.append(srt.Subtitle(sub.index, sub.start, sub.end, (out_txt or "").strip()))

    with open(out_srt, "w", encoding="utf-8") as f:
        f.write(srt.compose(new_subs))


# =========================
# Step 5: Piper TTS (target voice; if missing -> fallback to English voice)
# =========================
@dataclass
class PiperVoice:
    lang_code: str
    model: str
    config: str


def find_piper_voice_for_lang(lang_code: str) -> PiperVoice | None:
    """
    Try to find a matching Piper .onnx + .json pair in ./voices by language prefixes.
    """
    prefixes = PIPER_PREFIXES.get(lang_code, [])
    if not prefixes:
        return None

    # List all .onnx files once
    try:
        files = os.listdir(VOICES_DIR)
    except Exception:
        return None

    onnx_files = [f for f in files if f.lower().endswith(".onnx")]

    # Prefer "medium" if multiple
    def score(name: str) -> int:
        s = 0
        lower = name.lower()
        if "medium" in lower:
            s += 3
        if "high" in lower:
            s += 2
        if "low" in lower:
            s += 1
        return s

    candidates = []
    for pref in prefixes:
        for f in onnx_files:
            if f.startswith(pref):
                json_name = f + ".json" if (f + ".json") in files else (os.path.splitext(f)[0] + ".onnx.json")
                # Piper voices on HF often use ".onnx.json"
                if json_name in files:
                    candidates.append((score(f), f, json_name))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    _, onnx_name, json_name = candidates[0]
    return PiperVoice(lang_code=lang_code,
                      model=os.path.join(VOICES_DIR, onnx_name),
                      config=os.path.join(VOICES_DIR, json_name))


def get_voice_with_fallback(to_code: str) -> PiperVoice:
    """
    If target voice missing, fallback to English voice.
    """
    v = find_piper_voice_for_lang(to_code)
    if v is not None:
        return v

    # fallback to English
    v_en = find_piper_voice_for_lang("en")
    if v_en is not None:
        return v_en

    raise RuntimeError(
        "No usable Piper voice model found.\n"
        "Please put at least an English voice model (.onnx + .onnx.json) into ./voices/.\n"
        "Also ensure ./piper/piper.exe exists."
    )


def piper_tts(text: str, out_wav: str, voice: PiperVoice):
    if not os.path.exists(PIPER_EXE):
        raise RuntimeError(f"piper.exe not found: {PIPER_EXE}\nPut piper.exe into ./piper/")

    if not os.path.exists(voice.model) or not os.path.exists(voice.config):
        raise RuntimeError(f"Piper voice model/config not found:\n{voice.model}\n{voice.config}")

    # Sanitize to avoid weird symbols that can cause encoding/display issues
    text = (text or "").replace("\u266a", "").replace("\u266b", "").strip()
    if not text:
        # generate tiny silence
        AudioSegment.silent(duration=50).export(out_wav, format="wav")
        return

    cmd = [
        PIPER_EXE,
        "--model", voice.model,
        "--config", voice.config,
        "--output_file", out_wav,
    ]

    p = subprocess.run(
        cmd,
        input=text,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if p.returncode != 0:
        raise RuntimeError(f"Piper TTS failed:\n{p.stdout}")


def srt_to_dub_wav(translated_srt: str, out_wav: str, to_code: str, sample_rate: int = 48000) -> tuple[str, str]:
    """
    Generate a full-length dub wav aligned to SRT timing.
    Returns (used_voice_lang, note_if_fallback)
    """
    voice = get_voice_with_fallback(to_code)
    note = "" if voice.lang_code == to_code else f"(TTS fallback: {to_code} -> {voice.lang_code})"

    with open(translated_srt, "r", encoding="utf-8") as f:
        subs = list(srt.parse(f.read()))

    if not subs:
        raise RuntimeError("Translated SRT is empty; cannot generate dubbing audio.")

    total_ms = int((subs[-1].end.total_seconds() + 0.5) * 1000)
    base = AudioSegment.silent(duration=total_ms, frame_rate=sample_rate)

    tmp_dir = tempfile.mkdtemp(dir=TEMP_DIR, prefix="tts_")
    try:
        for i, sub in enumerate(subs):
            text = (sub.content or "").strip()
            if not text:
                continue

            start_ms = int(sub.start.total_seconds() * 1000)
            end_ms = int(sub.end.total_seconds() * 1000)
            next_start_ms = int(subs[i + 1].start.total_seconds() * 1000) if i < len(subs) - 1 else total_ms

            # limit duration so it won't overlap too much
            max_len_ms = max(150, min(next_start_ms - start_ms, (end_ms - start_ms) + 1200))

            tts_wav = os.path.join(tmp_dir, f"line_{i:04d}.wav")
            piper_tts(text, tts_wav, voice)

            seg = AudioSegment.from_wav(tts_wav).set_frame_rate(sample_rate).set_channels(1)
            if len(seg) > max_len_ms:
                seg = seg[:max_len_ms]

            base = base.overlay(seg, position=start_ms)

        base.export(out_wav, format="wav")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return voice.lang_code, note


# =========================
# Step 6: Mux audio into video
# =========================
def mux_audio_to_video(input_video: str, new_audio_wav: str, output_video: str, keep_original_audio: bool):
    if keep_original_audio:
        cmd = [
            "ffmpeg", "-y",
            "-i", input_video,
            "-i", new_audio_wav,
            "-map", "0:v:0",
            "-map", "0:a?",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_video
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", input_video,
            "-i", new_audio_wav,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_video
        ]
    run_cmd(cmd)


# =========================
# Main pipeline (auto detect source, translate to target, dub in target with fallback to English voice)
# =========================
def pipeline(video_file, target_language, whisper_model_size, do_demucs, translation_route, keep_original_audio):
    try:
        if video_file is None:
            raise gr.Error("Please select a local video file first.")

        video_path = video_file
        base = os.path.splitext(safe_name(video_path))[0]
        work_dir = tempfile.mkdtemp(dir=TEMP_DIR, prefix="job_")

        try:
            local_video = os.path.join(work_dir, safe_name(video_path))
            shutil.copy(video_path, local_video)

            # Step 1: extract audio
            audio_wav = os.path.join(work_dir, f"{base}_audio.wav")
            extract_audio_wav(local_video, audio_wav)

            # Step 2: optional demucs
            asr_wav = demucs_vocal_separation(audio_wav, work_dir) if do_demucs else audio_wav

            # Step 3: ASR -> source SRT + detected source language
            srt_src = os.path.join(OUTPUT_DIR, f"{base}.src.srt")
            from_code = whisper_to_srt(asr_wav, srt_src, model_size=whisper_model_size, device="cpu")

            # Step 4: translate -> target SRT
            to_code = LANG_CODE_MAP.get(target_language, "en")
            srt_tr = os.path.join(OUTPUT_DIR, f"{base}.{to_code}.srt")

            # translation_route mapping
            # UI choices: auto / direct / via_english
            route = translation_route
            translate_srt_auto(srt_src, srt_tr, from_code=from_code, to_code=to_code, route=route, pivot="en")

            # Step 5: TTS dub (fallback voice to English if target voice missing)
            dub_wav = os.path.join(OUTPUT_DIR, f"{base}.{to_code}.dub.wav")
            used_voice_lang, tts_note = srt_to_dub_wav(srt_tr, dub_wav, to_code=to_code)

            # Step 6: mux into video
            out_mp4 = os.path.join(OUTPUT_DIR, f"{base}.{to_code}.dub.mp4")
            mux_audio_to_video(local_video, dub_wav, out_mp4, keep_original_audio)

            status = (
                f"Done ✅\n"
                f"- Detected source language: {from_code}\n"
                f"- Target language: {to_code}\n"
                f"- TTS voice used: {used_voice_lang} {tts_note}\n"
                f"- Source SRT: {srt_src}\n"
                f"- Translated SRT: {srt_tr}\n"
                f"- Dub WAV: {dub_wav}\n"
                f"- Output video: {out_mp4}\n"
                f"{'(Original audio kept as an extra track)' if keep_original_audio else '(Original audio replaced)'}"
            )
            return status, srt_src, srt_tr, dub_wav, out_mp4

        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    except Exception:
        err = traceback.format_exc()
        return "❌ ERROR\n\n" + err, None, None, None, None


# =========================
# Gradio UI (All English)
# =========================
with gr.Blocks(title="Video Language Dubbing Tool") as demo:
    gr.Markdown(
        """
# Video Translation & Dubbing

**Workflow**
1. Select a local video file  
2. (Optional) Separate vocals with Demucs  
3. Auto speech recognition with Faster-Whisper (auto-detects source language)  
4. Translate subtitles to target language (Argos Translate; fallback via English if needed)  
5. Generate dubbing audio with Piper TTS (if target voice missing → fallback to English voice)  
6. Replace (or keep) original audio track in the output video  

**Folders**
- Put `piper.exe` into `./piper/`  
- Put Piper voice models (`*.onnx` + `*.onnx.json`) into `./voices/`
        """
    )

    video_in = gr.File(
        label="Step 1: Select Local Video File",
        file_types=[".mp4", ".mov", ".mkv", ".avi"],
        type="filepath",
    )

    with gr.Row():
        do_demucs = gr.Checkbox(
            value=True,
            label="Step 2: Vocal Separation (Demucs) – Better ASR quality but slower (CPU)",
        )
        whisper_model_size = gr.Dropdown(
            choices=["small", "medium"],
            value="medium",
            label="Step 3: Whisper Model Size (CPU)",
        )

    with gr.Row():
        target_language = gr.Dropdown(
    choices=[
        "Chinese",
        "English",
        "Indonesian",
        "Vietnamese",
        "German",
        "French",
        "Spanish",
        "Hindi",
    ],
    value="English",
    label="Step 4: Target Language",
)

        translation_route = gr.Dropdown(
            choices=["auto", "direct", "via_english"],
            value="auto",
            label="Translation Route",
        )

    keep_original_audio = gr.Checkbox(
        value=False,
        label="Keep original audio track (adds dubbed audio as an extra track)",
    )

    run_btn = gr.Button("Run (Translate + Dub + Export Video)", variant="primary")
    status = gr.Textbox(label="Status / Logs", lines=10)

    with gr.Row():
        out_srt_src = gr.File(label="Output: Source SRT")
        out_srt_tr = gr.File(label="Output: Translated SRT")

    with gr.Row():
        out_dub_wav = gr.File(label="Output: Dub WAV (aligned)")
        out_video = gr.File(label="Output: Dubbed MP4")

    run_btn.click(
        fn=pipeline,
        inputs=[video_in, target_language, whisper_model_size, do_demucs, translation_route, keep_original_audio],
        outputs=[status, out_srt_src, out_srt_tr, out_dub_wav, out_video],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
