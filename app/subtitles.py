import os
import re
import subprocess
from faster_whisper import WhisperModel

_MODEL_CACHE: dict[tuple[str, str, str, int], WhisperModel] = {}

_NOISE_ONLY_RE = re.compile(r"^[\[\(\*♪♫\s\-–—.,!?…]+[\]\)\*♪♫\s\-–—.,!?…]*$")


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


def _is_valid_speech_text(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _NOISE_ONLY_RE.match(cleaned):
        return False
    lower = cleaned.lower()
    if lower in {"music", "applause", "laughter", "cheering", "sigh", "inaudible"}:
        return False
    return any(ch.isalnum() for ch in cleaned)


def _wrap_caption_block(
    words: list[str], max_chars_per_line: int = 26, max_lines: int = 2
) -> str:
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


def _split_word_events(
    word_items: list[tuple[float, float, str]],
    max_chars_per_line: int = 26,
    max_lines: int = 2,
    pause_gap_seconds: float = 0.45,
) -> list[tuple[float, float, str]]:
    """Groups word timestamps into short captions, breaking cleanly on pauses."""
    max_block_chars = max(12, int(max_chars_per_line) * max(1, int(max_lines)))
    captions: list[tuple[float, float, str]] = []

    cur_tokens: list[str] = []
    cur_start: float | None = None
    cur_end: float | None = None

    for w_start, w_end, token in word_items:
        token = token.strip()
        if not _is_valid_speech_text(token):
            continue

        if cur_start is None:
            cur_start = w_start
            cur_end = max(w_end, w_start + 0.15)
            cur_tokens = [token]
            continue

        prev_end = cur_end if cur_end is not None else w_start
        gap = max(0.0, w_start - prev_end)
        prev_word = cur_tokens[-1] if cur_tokens else ""
        sentence_end = prev_word.endswith((".", "?", "!"))
        trial_text = " ".join(cur_tokens + [token])

        should_split = (
            gap >= pause_gap_seconds
            or sentence_end
            or len(trial_text) > max_block_chars
            or len(cur_tokens) >= 8
        )

        if should_split:
            wrapped = _wrap_caption_block(
                cur_tokens,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
            )
            if wrapped:
                captions.append((cur_start, max(prev_end, cur_start + 0.35), wrapped))
            cur_start = w_start
            cur_end = max(w_end, w_start + 0.15)
            cur_tokens = [token]
        else:
            cur_tokens.append(token)
            cur_end = max(prev_end, w_end, w_start + 0.12)

    if cur_tokens and cur_start is not None:
        wrapped = _wrap_caption_block(
            cur_tokens,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
        )
        if wrapped:
            final_end = max(cur_end or (cur_start + 0.4), cur_start + 0.4)
            captions.append((cur_start, final_end, wrapped))

    return captions


def generate_srt_for_clip(
    video_path: str,
    srt_path: str,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 1,
    initial_prompt: str | None = None,
    max_chars_per_line: int = 26,
    max_lines_per_block: int = 2,
    cpu_threads: int = 2,
    pause_gap_seconds: float = 0.45,
    no_speech_threshold: float = 0.60,
    logprob_threshold: float = -1.10,
) -> bool:
    if not os.path.exists(video_path):
        return False

    wav_path = f"{video_path}.srt_audio.wav"
    try:
        print("  [*] Extracting mono speech audio for caption SRT...", flush=True)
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
        print("  [*] Transcribing speech with word & pause boundaries...", flush=True)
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
            no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
            if no_speech_prob > no_speech_threshold or avg_logprob < logprob_threshold:
                continue

            seg_text = (getattr(seg, "text", "") or "").strip()
            if not _is_valid_speech_text(seg_text):
                continue

            raw_words = getattr(seg, "words", None) or []
            word_events: list[tuple[float, float, str]] = []
            for w in raw_words:
                token = (getattr(w, "word", "") or "").strip()
                if not _is_valid_speech_text(token):
                    continue
                w_start = float(getattr(w, "start", 0.0) or 0.0)
                w_end = float(getattr(w, "end", w_start + 0.15) or (w_start + 0.15))
                word_events.append((w_start, w_end, token))

            if word_events:
                chunks = _split_word_events(
                    word_items=word_events,
                    max_chars_per_line=max_chars_per_line,
                    max_lines=max_lines_per_block,
                    pause_gap_seconds=pause_gap_seconds,
                )
            else:
                wrapped = _wrap_caption_block(
                    seg_text.split(),
                    max_chars_per_line=max_chars_per_line,
                    max_lines=max_lines_per_block,
                )
                s_start = float(getattr(seg, "start", 0.0) or 0.0)
                s_end = max(float(getattr(seg, "end", s_start + 0.5) or (s_start + 0.5)), s_start + 0.5)
                chunks = [(s_start, s_end, wrapped)] if wrapped else []

            for c_start, c_end, caption_text in chunks:
                srt_entries.append(
                    f"{idx}\n{_format_srt_timestamp(c_start)} --> {_format_srt_timestamp(c_end)}\n{caption_text}\n"
                )
                idx += 1

        if not srt_entries:
            print("  [*] No clear speech detected, skipping SRT.", flush=True)
            return False

        os.makedirs(os.path.dirname(srt_path), exist_ok=True)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_entries))

        ok = os.path.exists(srt_path) and os.path.getsize(srt_path) > 0
        print(f"  [*] Caption SRT saved ({idx - 1} caption blocks).", flush=True)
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
