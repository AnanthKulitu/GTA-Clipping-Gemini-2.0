import os
import subprocess
from faster_whisper import WhisperModel

_MODEL_CACHE: dict[tuple[str, str, str, int], WhisperModel] = {}


def _get_model(
    model_size: str, device: str, compute_type: str, cpu_threads: int = 2
) -> WhisperModel:
    key = (model_size, device, compute_type, cpu_threads)
    if key not in _MODEL_CACHE:
        print(
            f"  [*] Loading Whisper model '{model_size}' ({compute_type}, threads={cpu_threads})...",
            flush=True,
        )
        _MODEL_CACHE[key] = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
    return _MODEL_CACHE[key]


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000)))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    millis = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _wrap_lines(text: str, max_chars_per_line: int = 42, max_lines: int = 2) -> str:
    words = text.strip().split()
    if not words:
        return ""
    lines: list[str] = []
    cur = ""
    for w in words:
        candidate = f"{cur} {w}".strip()
        if len(candidate) <= max_chars_per_line:
            cur = candidate
        else:
            if cur:
                lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return "\n".join(lines).strip()


def generate_srt_for_clip(
    video_path: str,
    srt_path: str,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 1,
    initial_prompt: str | None = None,
    max_chars_per_line: int = 42,
    max_lines_per_block: int = 2,
    cpu_threads: int = 2,
) -> bool:
    if not os.path.exists(video_path):
        return False

    wav_path = f"{video_path}.srt_audio.wav"
    try:
        print("  [*] Extracting mono WAV audio for subtitles...", flush=True)
        ff_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            wav_path,
        ]
        res = subprocess.run(
            ff_cmd, capture_output=True, text=True, timeout=60, check=False
        )
        if res.returncode != 0 or not os.path.exists(wav_path):
            print("  [!] Audio extraction failed, skipping SRT.", flush=True)
            return False

        model = _get_model(model_size, device, compute_type, cpu_threads=cpu_threads)
        print("  [*] Transcribing clip audio to SRT...", flush=True)
        segments, _ = model.transcribe(
            wav_path,
            beam_size=max(1, int(beam_size)),
            vad_filter=True,
            condition_on_previous_text=False,
            word_timestamps=False,
            initial_prompt=initial_prompt,
        )

        srt_entries: list[str] = []
        idx = 1

        for seg in segments:
            if getattr(seg, "no_speech_prob", 0.0) > 0.75:
                continue
            raw_text = (getattr(seg, "text", "") or "").strip()
            if not raw_text:
                continue
            wrapped = _wrap_lines(
                raw_text,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines_per_block,
            )
            if not wrapped:
                continue
            start_ts = _format_srt_timestamp(seg.start)
            end_ts = _format_srt_timestamp(max(seg.end, seg.start + 0.5))
            srt_entries.append(f"{idx}\n{start_ts} --> {end_ts}\n{wrapped}\n")
            idx += 1

        if not srt_entries:
            print("  [*] No speech segments found, skipping SRT.", flush=True)
            return False

        os.makedirs(os.path.dirname(srt_path), exist_ok=True)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_entries))

        ok = os.path.exists(srt_path) and os.path.getsize(srt_path) > 0
        print(f"  [*] SRT {'written' if ok else 'empty'}.", flush=True)
        return ok
    except Exception as exc:
        print(f"  [!] Skipping SRT ({type(exc).__name__}).", flush=True)
        return False
    finally:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass
