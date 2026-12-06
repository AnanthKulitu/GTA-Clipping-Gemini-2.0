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


def _format_caption_lines(
    text: str, max_chars_per_line: int = 28, max_lines: int = 2
) -> list[str]:
    """Breaks speech into short, social-caption-style chunks."""
    words = [w.strip() for w in (text or "").strip().split() if w.strip()]
    if not words:
        return []

    max_chunk_chars = max(12, int(max_chars_per_line) * max(1, int(max_lines)))
    chunks: list[str] = []
    cur_words: list[str] = []

    for word in words:
        trial = " ".join(cur_words + [word])
        if len(trial) <= max_chunk_chars or not cur_words:
            cur_words.append(word)
        else:
            chunks.append(" ".join(cur_words))
            cur_words = [word]

    if cur_words:
        chunks.append(" ".join(cur_words))

    rendered: list[str] = []
    for chunk in chunks:
        lines: list[str] = []
        line = ""
        for w in chunk.split():
            candidate = f"{line} {w}".strip()
            if len(candidate) <= max_chars_per_line:
                line = candidate
            else:
                if line:
                    lines.append(line)
                line = w
                if len(lines) >= max_lines:
                    break
        if line and len(lines) < max_lines:
            lines.append(line)
        if lines:
            rendered.append("\n".join(lines))

    return rendered


def generate_srt_for_clip(
    video_path: str,
    srt_path: str,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 1,
    initial_prompt: str | None = None,
    max_chars_per_line: int = 28,
    max_lines_per_block: int = 2,
    cpu_threads: int = 2,
) -> bool:
    if not os.path.exists(video_path):
        return False

    wav_path = f"{video_path}.srt_audio.wav"
    try:
        print("  [*] Extracting audio for caption SRT...", flush=True)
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
        print("  [*] Generating caption-style SRT from speech...", flush=True)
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
            spoken = (getattr(seg, "text", "") or "").strip()
            if not spoken:
                continue

            caption_chunks = _format_caption_lines(
                spoken,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines_per_block,
            )
            if not caption_chunks:
                continue

            seg_start = float(getattr(seg, "start", 0.0) or 0.0)
            seg_end = max(float(getattr(seg, "end", seg_start + 0.6) or (seg_start + 0.6)), seg_start + 0.6)
            step = (seg_end - seg_start) / len(caption_chunks)

            for c_idx, caption_text in enumerate(caption_chunks):
                c_start = seg_start + (c_idx * step)
                c_end = max(c_start + 0.45, seg_start + ((c_idx + 1) * step))
                srt_entries.append(
                    f"{idx}\n{_format_srt_timestamp(c_start)} --> {_format_srt_timestamp(c_end)}\n{caption_text}\n"
                )
                idx += 1

        if not srt_entries:
            print("  [*] No speech captions detected, skipping SRT.", flush=True)
            return False

        os.makedirs(os.path.dirname(srt_path), exist_ok=True)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_entries))

        ok = os.path.exists(srt_path) and os.getsize(srt_path) > 0
        print(f"  [*] Caption SRT {'saved' if ok else 'empty'}.", flush=True)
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
