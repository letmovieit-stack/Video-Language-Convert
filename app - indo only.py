import os
import re
import shutil
import tempfile
import subprocess
from dataclasses import dataclass
from datetime import timedelta

import gradio as gr
import ffmpeg
import srt
from pydub import AudioSegment
from faster_whisper import WhisperModel

import argostranslate.package
import argostranslate.translate

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


OUTPUT_DIR = "outputs"
TEMP_DIR = "temp"
PIPER_EXE = os.path.join("piper", "piper.exe")  # Windows
VOICES_DIR = "voices"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(VOICES_DIR, exist_ok=True)


def safe_name(path: str) -> str:
    base = os.path.basename(path)
    base = re.sub(r"[^\w\-. ]+", "_", base)
    return base


def run_cmd(cmd: list[str]) -> str:
    # Windows 默认 cp936/gbk，遇到 ♪ 等字符会炸
    # 这里强制用 utf-8 解码，并用 replace 防止异常字符导致崩溃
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
    (
        ffmpeg
        .input(video_path)
        .output(wav_path, ac=1, ar=sr, format="wav")
        .overwrite_output()
        .run(quiet=True)
    )


def demucs_vocal_separation(audio_wav: str, work_dir: str) -> str:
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

    # 如果没找到就退回原音频
    if not os.path.exists(vocals_mp3):
        return audio_wav

    # 转回 wav（16k mono）给 Whisper，避免 mp3 对 ASR 造成额外损失
    vocals_wav = os.path.join(work_dir, f"{track}_vocals.wav")
    (
        ffmpeg
        .input(vocals_mp3)
        .output(vocals_wav, ac=1, ar=16000, format="wav")
        .overwrite_output()
        .run(quiet=True)
    )
    return vocals_wav



def whisper_to_srt(audio_path: str, srt_path: str, model_size: str = "small", device: str = "cpu"):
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

    return getattr(info, "language", "unknown")


def ensure_argos_model(from_code: str, to_code: str):
    argostranslate.package.update_package_index()
    available = argostranslate.package.get_available_packages()
    pkg = next((p for p in available if p.from_code == from_code and p.to_code == to_code), None)
    if pkg is None:
        raise RuntimeError(
            f"Argos 没找到语言包: {from_code} -> {to_code}\n"
            f"（可在 auto 路线下走 zh->en->id 两段）"
        )
    path = pkg.download()
    argostranslate.package.install_from_path(path)


def translate_text_argos(text: str, from_code: str, to_code: str) -> str:
    return argostranslate.translate.translate(text, from_code, to_code)


def translate_srt(in_srt: str, out_srt: str, target_lang: str, route: str = "auto"):
    with open(in_srt, "r", encoding="utf-8") as f:
        subs = list(srt.parse(f.read()))

    to_code = "en" if target_lang == "English" else "id"
    from_code = "zh"

    if to_code == "en":
        ensure_argos_model("zh", "en")
        new_subs = []
        for sub in subs:
            txt = sub.content.strip()
            new_subs.append(
                srt.Subtitle(sub.index, sub.start, sub.end, translate_text_argos(txt, "zh", "en") if txt else "")
            )
    else:
        if route == "force_zh_id":
            ensure_argos_model("zh", "id")
            new_subs = []
            for sub in subs:
                txt = sub.content.strip()
                new_subs.append(
                    srt.Subtitle(sub.index, sub.start, sub.end, translate_text_argos(txt, "zh", "id") if txt else "")
                )
        else:
            # auto / force_zh_en_id：优先确保 zh->en & en->id
            if route == "auto":
                try:
                    ensure_argos_model("zh", "id")
                    route = "force_zh_id"
                    return translate_srt(in_srt, out_srt, target_lang, route)
                except Exception:
                    route = "force_zh_en_id"

            ensure_argos_model("zh", "en")
            ensure_argos_model("en", "id")
            new_subs = []
            for sub in subs:
                txt = sub.content.strip()
                if txt:
                    mid = translate_text_argos(txt, "zh", "en")
                    out = translate_text_argos(mid, "en", "id")
                else:
                    out = ""
                new_subs.append(srt.Subtitle(sub.index, sub.start, sub.end, out))

    with open(out_srt, "w", encoding="utf-8") as f:
        f.write(srt.compose(new_subs))


@dataclass
class PiperVoice:
    name: str
    model: str
    config: str


def get_voice(target_lang: str) -> PiperVoice:
    # 你可以在这里换成自己下载的其他声线文件名
    if target_lang == "English":
        model = os.path.join(VOICES_DIR, "en_US-lessac-medium.onnx")
        cfg = model + ".json"
        return PiperVoice("en_US-lessac-medium", model, cfg)
    else:
        model = os.path.join(VOICES_DIR, "id_ID-news_tts-medium.onnx")
        cfg = model + ".json"
        return PiperVoice("id_ID-news_tts-medium", model, cfg)


def piper_tts(text: str, out_wav: str, voice: PiperVoice):
    if not os.path.exists(PIPER_EXE):
        raise RuntimeError(f"找不到 {PIPER_EXE}。请把 piper.exe 放到 ./piper/ 目录。")
    if not os.path.exists(voice.model) or not os.path.exists(voice.config):
        raise RuntimeError(
            f"找不到 Piper 声音模型文件：\n{voice.model}\n{voice.config}\n"
            f"请下载对应 onnx 和 onnx.json 放到 ./voices/ 目录。"
        )

    # Windows 下用 stdin 传文字，输出 wav
    # 注意：cmd 需要 piper.exe 支持 --output_file
    cmd = [
        PIPER_EXE,
        "--model", voice.model,
        "--config", voice.config,
        "--output_file", out_wav
    ]
    p = subprocess.run(cmd, input=text, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"Piper TTS 失败：\n{p.stdout}")


def srt_to_dub_wav(translated_srt: str, out_wav: str, target_lang: str, sample_rate: int = 48000):
    voice = get_voice(target_lang)

    with open(translated_srt, "r", encoding="utf-8") as f:
        subs = list(srt.parse(f.read()))

    if not subs:
        raise RuntimeError("字幕为空，无法生成配音。")

    # 生成一条足够长的静音轨（到最后一句结束+0.5s）
    total_ms = int((subs[-1].end.total_seconds() + 0.5) * 1000)
    base = AudioSegment.silent(duration=total_ms, frame_rate=sample_rate)

    # 为每句生成 tts wav，然后按时间 overlay
    tmp_dir = tempfile.mkdtemp(dir=TEMP_DIR, prefix="tts_")
    try:
        for i, sub in enumerate(subs):
            text = (sub.content or "").strip()
            if not text:
                continue

            start_ms = int(sub.start.total_seconds() * 1000)
            end_ms = int(sub.end.total_seconds() * 1000)
            next_start_ms = int(subs[i + 1].start.total_seconds() * 1000) if i < len(subs) - 1 else total_ms
            max_len_ms = max(150, min(next_start_ms - start_ms, end_ms - start_ms + 1200))  # 保护：别无限长

            tts_wav = os.path.join(tmp_dir, f"line_{i:04d}.wav")
            piper_tts(text, tts_wav, voice)

            seg = AudioSegment.from_wav(tts_wav).set_frame_rate(sample_rate).set_channels(1)

            # 如果一句太长，裁切到允许长度
            if len(seg) > max_len_ms:
                seg = seg[:max_len_ms]

            base = base.overlay(seg, position=start_ms)

        # 导出最终配音 wav（48kHz mono）
        base.export(out_wav, format="wav")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def mux_audio_to_video(input_video: str, new_audio_wav: str, output_video: str, keep_original_audio: bool):
    # 替换/附加音轨；视频流 copy，不重编码
    if keep_original_audio:
        # 保留原音轨 + 加一条新音轨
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
        # 只保留视频 + 新音轨（替换）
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


def pipeline(video_file, target_language, whisper_model_size, do_demucs, translation_route, keep_original_audio):
    if video_file is None:
        raise gr.Error("请先选择一个本地视频文件。")

    video_path = video_file
    base = os.path.splitext(safe_name(video_path))[0]
    work_dir = tempfile.mkdtemp(dir=TEMP_DIR, prefix="job_")

    try:
        local_video = os.path.join(work_dir, safe_name(video_path))
        shutil.copy(video_path, local_video)

        # 1) 提取音频
        audio_wav = os.path.join(work_dir, f"{base}_audio.wav")
        extract_audio_wav(local_video, audio_wav)

        # 2) 分离人声（可选）
        asr_wav = demucs_vocal_separation(audio_wav, work_dir) if do_demucs else audio_wav

        # 3) ASR -> zh srt
        srt_zh = os.path.join(OUTPUT_DIR, f"{base}.zh.srt")
        detected = whisper_to_srt(asr_wav, srt_zh, model_size=whisper_model_size, device="cpu")

        # 4) 翻译 srt
        lang_code = "en" if target_language == "English" else "id"
        srt_tr = os.path.join(OUTPUT_DIR, f"{base}.{lang_code}.srt")
        translate_srt(srt_zh, srt_tr, target_language, translation_route)

        # 5) 字幕 -> 配音 wav（按时间轴）
        dub_wav = os.path.join(OUTPUT_DIR, f"{base}.{lang_code}.dub.wav")
        srt_to_dub_wav(srt_tr, dub_wav, target_language)

        # 6) 合成输出视频
        out_mp4 = os.path.join(OUTPUT_DIR, f"{base}.{lang_code}.dub.mp4")
        mux_audio_to_video(local_video, dub_wav, out_mp4, keep_original_audio)

        status = (
            f"完成 ✅\n"
            f"- Whisper 估计语种: {detected}\n"
            f"- 原字幕: {srt_zh}\n"
            f"- 翻译字幕: {srt_tr}\n"
            f"- 配音音轨: {dub_wav}\n"
            f"- 输出视频: {out_mp4}\n"
            f"{'(保留原音轨 + 新音轨)' if keep_original_audio else '(已替换为新音轨)'}"
        )
        return status, srt_zh, srt_tr, dub_wav, out_mp4
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


with gr.Blocks(title="ZH -> EN/ID Dub + Replace Audio Track") as demo:
    gr.Markdown(
        """
# 视频中文 -> 英语/印尼语：字幕翻译 + 自动配音 + 替换音轨（离线开源）
- ASR: faster-whisper（CPU）
- 翻译: Argos Translate（离线）
- TTS: Piper（离线 ONNX）
- 封装: ffmpeg（视频流 copy，只重编码音频）
        """
    )

    video_in = gr.File(label="Step 1: 选择本地视频文件", file_types=[".mp4", ".mov", ".mkv", ".avi"], type="filepath")

    with gr.Row():
        do_demucs = gr.Checkbox(value=True, label="Step 2: 分离人声（Demucs）— CPU 会慢，3分钟内视频可先不勾")
        whisper_model_size = gr.Dropdown(choices=["small", "medium"], value="medium", label="Step 3: Whisper 模型（CPU 推荐 small）")

    with gr.Row():
        target_language = gr.Radio(choices=["Indonesian", "English"], value="Indonesian", label="Step 4: 目标语言")
        translation_route = gr.Dropdown(
            choices=["auto", "force_zh_id", "force_zh_en_id"],
            value="auto",
            label="翻译路线（印尼语推荐 auto，会自动 fallback zh->en->id）"
        )

    keep_original_audio = gr.Checkbox(value=False, label="输出视频保留原音轨（作为第2音轨）")

    run_btn = gr.Button("开始处理（生成配音 + 输出视频）", variant="primary")
    status = gr.Textbox(label="状态 / 日志", lines=8)

    with gr.Row():
        out_srt_zh = gr.File(label="输出：原始中文 SRT")
        out_srt_tr = gr.File(label="输出：翻译后 SRT")
    with gr.Row():
        out_dub_wav = gr.File(label="输出：配音 WAV（按时间轴）")
        out_video = gr.File(label="输出：配音后 MP4")

    run_btn.click(
        fn=pipeline,
        inputs=[video_in, target_language, whisper_model_size, do_demucs, translation_route, keep_original_audio],
        outputs=[status, out_srt_zh, out_srt_tr, out_dub_wav, out_video]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
