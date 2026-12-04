import os
import subprocess
from faster_whisper import WhisperModel

_MODEL_CACHE: dict[tuple[str, str, str], WhisperModel] = {}


def _get_model(model_size: str, device: str, compute_type: str) -> WhisperModel:
    key = (model_size, device, compute_type)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )
    return _MODEL_CACHE[key]


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000)))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    millis = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _wrap_and_split_words(
    words: list,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
) -> list[tuple[float, float, str]]:
    """Splits word timestamps into clean, accurate SRT blocks."""
    max_block_chars = max(16, max_chars_per_line * max_lines)
    blocks: list[tuple[float, float, str]] = []

    cur_words: list[str] = []
    cur_start: float | None = None
    cur_end: float | None = None

    for w in words:
        token = (getattr(w, "word", "") or "").strip()
        if not token:
            continue
        w_start = float(getattr(w, "start", 0.0) or 0.0)
        w_end = float(getattr(w, "end", w_start + 0.2) or (w_start + 0.2))

        if cur_start is None:
            cur_start = w_start
        cur_end = max(cur_end or w_end, w_end)

        candidate_text = " ".join(cur_words + [token])
        pause_gap = (w_start - cur_end) > 0.85 if cur_words else False

        if (len(candidate_text) > max_block_chars or pause_gap) and cur_words:
            blocks.append((cur_start, cur_end, " ".join(cur_words)))
            cur_words = [token]
            cur_start = w_start
            cur_end = w_end
        else:
            cur_words.append(token)

    if cur_words and cur_start is not None and cur_end is not None:
        blocks.append((cur_start, cur_end, " ".join(cur_words)))

    formatted_blocks: list[tuple[float, float, str]] = []
    for start_s, end_s, text in blocks:
        # Wrap into up to max_lines
        words_list = text.split()
        lines: list[str] = []
        line = ""
        for word in words_list:
            test = f"{line} {word}".strip()
            if len(test) <= max_chars_per_line:
                line = test
            else:
                if line:
                    lines.append(line)
                line = word
                if len(lines) >= max_lines:
                    break
        if line and len(lines) < max_lines:
            lines.append(line)
        wrapped = "\n".join(lines).strip()
        if wrapped:
            formatted_blocks.append((start_s, max(end_s, start_s + 0.4), wrapped))

    return formatted_blocks


def generate_srt_for_clip(
    video_path: str,
    srt_path: str,
    model_size: str = "large-v3-turbo",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    initial_prompt: str | None = None,
    max_chars_per_line: int = 42,
    max_lines_per_block: int = 2,
) -> bool:
    if not os.path.exists(video_path):
        return False

    wav_path = f"{video_path}.srt_audio.wav"
    try:
        # Normalize loudness slightly & keep clean 16kHz mono speech channel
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
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a",
            "pcm_s16le",
            wav_path,
        ]
        res = subprocess.run(
            ff_cmd, capture_output=True, text=True, timeout=90, check=False
        )
        if res.returncode != 0 or not os.path.exists(wav_path):
            return False

        model = _get_model(model_size, device, compute_type)
        segments, _ = model.transcribe(
            wav_path,
            beam_size=max(1, int(beam_size)),
            vad_filter=True,
            condition_on_previous_text=False,
            word_timestamps=True,
            initial_prompt=initial_prompt,
        )

        srt_entries: list[str] = []
        idx = 1

        for seg in segments:
            # Skip low-confidence / high-no-speech hallucinations
            if getattr(seg, "no_speech_prob", 0.0) > 0.75:
                continue

            words = getattr(seg, "words", None) or []
            if words:
                chunks = _wrap_and_split_words(
                    words=words,
                    max_chars_per_line=max_chars_per_line,
                    max_lines=max_lines_per_block,
                )
                for start_s, end_s, chunk_text in chunks:
                    srt_entries.append(
                        f"{idx}\n{_format_srt_timestamp(start_s)} --> {_format_srt_timestamp(end_s)}\n{chunk_text}\n"
                    )
                    idx += 1
            else:
                text = (getattr(seg, "text", "") or "").strip()
                if text:
                    start_ts = _format_srt_timestamp(seg.start)
                    end_ts = _format_srt_timestamp(max(seg.end, seg.start + 0.4))
                    srt_entries.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}\n")
                    idx += 1

        if not srt_entries:
            return False

        os.makedirs(os.path.dirname(srt_path), exist_ok=True)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_entries))

        return os.path.exists(srt_path) and os.getsize(srt_path) > 0
    except Exception:
        return False
    finally:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass
