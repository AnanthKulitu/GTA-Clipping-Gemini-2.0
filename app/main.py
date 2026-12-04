from datetime import datetime, timezone
import json
import os
import re
import subprocess
import yaml

from app.clip_finder import (
    build_direct_clip_candidates,
    fetch_streamer_clips_no_key,
)
from app.gemini_editor import evaluate_clip_with_gemini
from app.state import StateDB
from app.subtitles import generate_srt_for_clip

CLIPS_DIR = "data/clips"
DB_PATH = "data/state.sqlite3"
METADATA_PATH = os.path.join(CLIPS_DIR, "clips_metadata.json")


def sanitize(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip()).strip("_")
    return cleaned[:50] if cleaned else "clip"


def has_gaming_keyword(title: str, broadcaster: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    haystack = f"{title} {broadcaster}".lower()
    return any(kw.strip().lower() in haystack for kw in keywords if kw and kw.strip())


def get_media_info(filepath: str) -> tuple[bool, float]:
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return False, 0.0
    try:
        a_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            filepath,
        ]
        a_res = subprocess.run(a_cmd, capture_output=True, text=True, timeout=20, check=False)
        if "audio" not in (a_res.stdout or "").lower():
            return False, 0.0

        d_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            filepath,
        ]
        d_res = subprocess.run(d_cmd, capture_output=True, text=True, timeout=20, check=False)
        duration = float((d_res.stdout or "0").strip() or "0")
        return True, max(0.0, duration)
    except Exception:
        return False, 0.0


def download_and_normalize_mp4(
    clip_url: str,
    final_mp4_path: str,
    fmt: str,
    video_crf: int,
    audio_bitrate: str,
    max_seconds: int,
) -> tuple[bool, float]:
    raw_path = f"{final_mp4_path}.raw.mp4"
    try:
        dl_cmd = [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "--socket-timeout",
            "20",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "-o",
            raw_path,
            clip_url,
        ]
        dl_res = subprocess.run(
            dl_cmd, capture_output=True, text=True, timeout=120, check=False
        )
        if dl_res.returncode != 0 or not os.path.exists(raw_path):
            return False, 0.0

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            raw_path,
            "-t",
            str(max(1, int(max_seconds))),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(int(video_crf)),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-movflags",
            "+faststart",
            final_mp4_path,
        ]
        ff_res = subprocess.run(
            ff_cmd, capture_output=True, text=True, timeout=180, check=False
        )
        if ff_res.returncode != 0:
            return False, 0.0

        has_audio, duration = get_media_info(final_mp4_path)
        if not has_audio or duration <= 0:
            return False, 0.0

        return True, duration
    except Exception:
        return False, 0.0
    finally:
        if os.path.exists(raw_path):
            try:
                os.remove(raw_path)
            except Exception:
                pass


def write_metadata_json(records: list[dict]) -> None:
    os.makedirs(CLIPS_DIR, exist_ok=True)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def main() -> None:
    os.makedirs(CLIPS_DIR, exist_ok=True)

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
