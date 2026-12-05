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
        a_res = subprocess.run(
            a_cmd, capture_output=True, text=True, timeout=20, check=False
        )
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
        d_res = subprocess.run(
            d_cmd, capture_output=True, text=True, timeout=20, check=False
        )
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
            dl_cmd, capture_output=True, text=True, timeout=90, check=False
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
            ff_cmd, capture_output=True, text=True, timeout=120, check=False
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
    except Exception as exc:
        print(f"[!] Failed reading config.yaml ({exc}), using defaults.", flush=True)
        cfg = {}

    streamers = [
        str(s).strip()
        for s in (cfg.get("streamers") or [])
        if s and str(s).strip()
    ]
    direct_urls = [
        str(u).strip()
        for u in (cfg.get("direct_clip_urls") or [])
        if u and str(u).strip()
    ]

    game_cfg = cfg.get("gaming_filter", {})
    gaming_only = bool(game_cfg.get("enabled", True))
    gaming_keywords = [str(k) for k in (game_cfg.get("keywords") or [])]

    disc = cfg.get("discovery", {})
    dl_cfg = cfg.get("download", {})
    det_cfg = cfg.get("detector", {})
    sub_cfg = cfg.get("subtitles", {})

    clip_range = str(disc.get("clip_range", "last_day"))
    clips_per_streamer = int(disc.get("clips_checked_per_streamer", 6))
    min_clip_views = int(disc.get("min_clip_views", 500))
    max_approved = int(disc.get("max_approved_clips_per_run", 5))
    max_clip_seconds = min(180, max(1, int(disc.get("max_clip_seconds", 180))))

    db = StateDB(DB_PATH)
    approved_metadata: list[dict] = []

    try:
        candidates: list[dict] = []
        seen_ids: set[str] = set()

        for item in build_direct_clip_candidates(direct_urls):
            try:
                cid = str(item.get("id", ""))
                if cid and cid not in seen_ids and not db.is_clip_processed(cid):
                    seen_ids.add(cid)
                    candidates.append(item)
            except Exception:
                continue

        print(f"Scanning {len(streamers)} streamers...", flush=True)
        for streamer in streamers:
            try:
                clips = fetch_streamer_clips_no_key(
                    streamer=streamer,
                    clip_range=clip_range,
                    limit=clips_per_streamer,
                )
                for clip in clips:
                    clip_id = str(clip.get("id", ""))
                    if not clip_id or clip_id in seen_ids or db.is_clip_processed(clip_id):
                        continue
                    views = int(clip.get("view_count", 0))
                    if views > 0 and views < min_clip_views:
                        continue
                    seen_ids.add(clip_id)
                    candidates.append(clip)
            except Exception as exc:
                print(f"  [!] Skipping streamer {streamer}: {type(exc).__name__}", flush=True)
                continue

        candidates.sort(key=lambda item: int(item.get("view_count", 0)), reverse=True)
        print(f"Found {len(candidates)} new candidate clips.", flush=True)

        approved_count = 0
        fmt = str(
            dl_cfg.get(
                "format",
                "bv*[vcodec^=avc1]+ba[acodec^=mp4a]/b[vcodec^=avc1]/bv*+ba/b",
            )
        )
        video_crf = int(dl_cfg.get("video_crf", 22))
        audio_bitrate = str(dl_cfg.get("audio_bitrate", "192k"))

        gemini_enabled = bool(det_cfg.get("gemini_enabled", True))
        gemini_model = str(det_cfg.get("gemini_model", "gemini-2.5-flash"))
        min_confidence = float(det_cfg.get("gemini_min_confidence", 6.5))
        sample_frames = int(det_cfg.get("sample_frames", 4))

        srt_enabled = bool(sub_cfg.get("enabled", True))
        whisper_model = str(sub_cfg.get("whisper_model", "base"))
        whisper_device = str(sub_cfg.get("device", "cpu"))
        whisper_compute = str(sub_cfg.get("compute_type", "int8"))
        whisper_beam_size = int(sub_cfg.get("beam_size", 1))
        whisper_threads = int(sub_cfg.get("cpu_threads", 2))
        whisper_prompt = sub_cfg.get("initial_prompt")
        max_chars = int(sub_cfg.get("max_chars_per_line", 42))
        max_lines = int(sub_cfg.get("max_lines_per_block", 2))

        for clip in candidates:
            if approved_count >= max_approved:
                break

            clip_id = str(clip.get("id") or "")
            if not clip_id:
                continue

            b_name = str(clip.get("broadcaster_name") or "streamer")
            stream_name = str(clip.get("title") or "untitled")
            views = int(clip.get("view_count", 0))
            url = str(clip.get("url") or "")
            if not url:
                continue

            if gaming_only and b_name != "direct_url":
                if not has_gaming_keyword(stream_name, b_name, gaming_keywords):
                    if views < 2500:
                        db.mark_clip(
                            clip_id, b_name, stream_name, views, "skipped_non_gaming_title"
                        )
                        continue

            base_name = (
                f"{sanitize(b_name)}_{views}views_{sanitize(stream_name)}_{sanitize(clip_id[:8])}"
            )
            filename = f"{base_name}.mp4"
            out_path = os.path.join(CLIPS_DIR, filename)
            srt_filename = f"{base_name}.srt"
            srt_path = os.path.join(CLIPS_DIR, srt_filename)

            print(f"Processing [{b_name}] ({views} views): {stream_name}", flush=True)

            try:
                ok, duration = download_and_normalize_mp4(
                    clip_url=url,
                    final_mp4_path=out_path,
                    fmt=fmt,
                    video_crf=video_crf,
                    audio_bitrate=audio_bitrate,
                    max_seconds=max_clip_seconds,
                )
                if not ok:
                    if os.path.exists(out_path):
                        os.remove(out_path)
                    db.mark_clip(clip_id, b_name, stream_name, views, "skipped_download")
                    print(f"  [!] Skipped download/encode: {clip_id}", flush=True)
                    continue

                if gemini_enabled:
                    keep, score, reason = evaluate_clip_with_gemini(
                        video_path=out_path,
                        title=stream_name,
                        broadcaster=b_name,
                        view_count=views,
                        duration_seconds=duration,
                        model_name=gemini_model,
                        min_confidence=min_confidence,
                        sample_frames=sample_frames,
                        gaming_only=gaming_only,
                    )
                else:
                    keep, score, reason = True, 10.0, "gemini_disabled"

                if keep:
                    created_srt = None
                    if srt_enabled:
                        srt_ok = generate_srt_for_clip(
                            video_path=out_path,
                            srt_path=srt_path,
                            model_size=whisper_model,
                            device=whisper_device,
                            compute_type=whisper_compute,
                            beam_size=whisper_beam_size,
                            initial_prompt=whisper_prompt,
                            max_chars_per_line=max_chars,
                            max_lines_per_block=max_lines,
                            cpu_threads=whisper_threads,
                        )
                        if srt_ok:
                            created_srt = srt_filename

                    selected_at = datetime.now(timezone.utc).isoformat()
                    approved_count += 1
                    db.mark_clip(clip_id, b_name, stream_name, views, "approved", score)
                    approved_metadata.append(
                        {
                            "clip_id": clip_id,
                            "clip_file": filename,
                            "subtitle_file": created_srt,
                            "streamer_name": b_name,
                            "stream_name": stream_name,
                            "selection_timestamp": selected_at,
                            "clip_window_seconds": {
                                "start": 0.0,
                                "end": round(duration, 2),
                                "duration": round(duration, 2),
                            },
                            "view_count": views,
                            "gemini_score": round(score, 2),
                            "reason": reason,
                        }
                    )
                    print(
                        f"  [+] APPROVED ({duration:.1f}s, score={score:.1f}, srt={created_srt or 'none'}): {filename}",
                        flush=True,
                    )
                else:
                    if os.path.exists(out_path):
                        os.remove(out_path)
                    db.mark_clip(clip_id, b_name, stream_name, views, "rejected", score)
                    print(f"  [-] REJECTED (score={score:.1f}): {reason}", flush=True)

            except Exception as exc:
                for p in (out_path, srt_path):
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except Exception:
                            pass
                db.mark_clip(clip_id, b_name, stream_name, views, "skipped_error")
                print(f"  [!] Skipping clip {clip_id}: {type(exc).__name__}", flush=True)
                continue

        write_metadata_json(approved_metadata)
        print(
            f"Done. Approved {approved_count} gaming MP4 clips + SRTs + clips_metadata.json.",
            flush=True,
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
