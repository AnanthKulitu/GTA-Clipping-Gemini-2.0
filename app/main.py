from datetime import datetime, timezone
import json
import os
import re
import subprocess
import time
import yaml

from app.clip_finder import (
    build_direct_clip_candidates,
    fetch_streamer_clips_no_key,
    resolve_source_stream_info,
)
from app.gemini_editor import evaluate_clip_with_gemini
from app.state import StateDB
from app.subtitles import generate_srt_for_clip

CLIPS_DIR = "data/clips"
DB_PATH = "data/state.sqlite3"
METADATA_PATH = os.path.join(CLIPS_DIR, "clips_metadata.json")

NON_GAMING_CATEGORIES = {
    "just chatting",
    "irl",
    "music",
    "sports",
    "pools, hot tubs, and beaches",
    "talk shows & podcasts",
    "art",
    "asmr",
    "non-gaming",
}


def get_run_metadata() -> tuple[str, int | None, str | None]:
    raw_num = os.getenv("GITHUB_RUN_NUMBER", "").strip()
    run_id = os.getenv("GITHUB_RUN_ID", "").strip() or None
    if raw_num.isdigit():
        num = int(raw_num)
        return f"Clipper Run #{num}", num, run_id
    return "Local Run", None, run_id


def sanitize(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip()).strip("_")
    return cleaned[:50] if cleaned else "clip"


def remove_file_safe(path: str | None) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass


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


def slice_from_source_stream(
    source_info: dict,
    fallback_clip_url: str,
    final_mp4_path: str,
    fmt: str,
    video_crf: int,
    audio_bitrate: str,
    max_seconds: int,
    source_window_seconds: int,
) -> tuple[bool, float, str]:
    """Slices directly from the original stream (VOD) when available; writes atomically."""
    vod_url = str(source_info.get("vod_url") or "").strip()
    offset = source_info.get("vod_offset_seconds")

    raw_path = f"{final_mp4_path}.raw.mp4"
    tmp_out_path = f"{final_mp4_path}.tmp.mp4"
    try:
        if vod_url and offset is not None:
            start_sec = max(0.0, float(offset) - 5.0)
            slice_len = min(max_seconds, max(10, int(source_window_seconds)))
            end_sec = start_sec + slice_len

            dl_cmd = [
                "yt-dlp",
                "--no-playlist",
                "--no-warnings",
                "--socket-timeout",
                "20",
                "--download-sections",
                f"*{start_sec:.2f}-{end_sec:.2f}",
                "-f",
                fmt,
                "--merge-output-format",
                "mp4",
                "-o",
                raw_path,
                vod_url,
            ]
            dl_res = subprocess.run(
                dl_cmd, capture_output=True, text=True, timeout=110, check=False
            )
            if dl_res.returncode == 0 and os.path.exists(raw_path):
                source_label = "sliced_from_original_stream"
            else:
                remove_file_safe(raw_path)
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
                    fallback_clip_url,
                ]
                dl_res = subprocess.run(
                    dl_cmd, capture_output=True, text=True, timeout=80, check=False
                )
                if dl_res.returncode != 0 or not os.path.exists(raw_path):
                    return False, 0.0, "download_failed"
                source_label = "fallback_clip_url"
        else:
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
                fallback_clip_url,
            ]
            dl_res = subprocess.run(
                dl_cmd, capture_output=True, text=True, timeout=80, check=False
            )
            if dl_res.returncode != 0 or not os.path.exists(raw_path):
                return False, 0.0, "download_failed"
            source_label = "direct_clip_url"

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
            tmp_out_path,
        ]
        ff_res = subprocess.run(
            ff_cmd, capture_output=True, text=True, timeout=110, check=False
        )
        if ff_res.returncode != 0:
            return False, 0.0, "ffmpeg_encode_failed"

        has_audio, duration = get_media_info(tmp_out_path)
        if not has_audio or duration <= 0:
            return False, 0.0, "missing_audio_or_zero_duration"

        os.replace(tmp_out_path, final_mp4_path)
        return True, duration, source_label
    except Exception as exc:
        return False, 0.0, f"slice_error_{type(exc).__name__}"
    finally:
        remove_file_safe(raw_path)
        remove_file_safe(tmp_out_path)


def write_metadata_json(records: list[dict]) -> None:
    os.makedirs(CLIPS_DIR, exist_ok=True)
    tmp_meta = f"{METADATA_PATH}.tmp"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    os.replace(tmp_meta, METADATA_PATH)


def main() -> None:
    start_monotonic = time.monotonic()
    os.makedirs(CLIPS_DIR, exist_ok=True)
    clipper_run_label, run_number, run_id = get_run_metadata()
    print(f"Starting {clipper_run_label}...", flush=True)

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"[!] Failed reading config.yaml ({exc}), using defaults.", flush=True)
        cfg = {}

    streamers = [str(s).strip() for s in (cfg.get("streamers") or []) if s and str(s).strip()]
    direct_urls = [str(u).strip() for u in (cfg.get("direct_clip_urls") or []) if u and str(u).strip()]

    game_cfg = cfg.get("gaming_filter", {})
    gaming_only = bool(game_cfg.get("enabled", True))
    require_known_game = bool(game_cfg.get("require_known_game", True))

    disc = cfg.get("discovery", {})
    dl_cfg = cfg.get("download", {})
    det_cfg = cfg.get("detector", {})
    sub_cfg = cfg.get("subtitles", {})

    env_budget = os.getenv("MAX_RUN_MINUTES", "").strip()
    budget_minutes = float(env_budget) if env_budget else float(disc.get("max_run_minutes", 25))
    deadline = start_monotonic + max(120.0, budget_minutes * 60.0 - 60.0)

    def time_left() -> bool:
        return time.monotonic() < deadline

    clip_range = str(disc.get("clip_range", "last_day"))
    clips_per_streamer = int(disc.get("clips_checked_per_streamer", 8))
    min_clip_views = int(disc.get("min_clip_views", 300))
    min_clips_target = max(1, int(disc.get("min_clips_per_run", 7)))
    max_approved = max(min_clips_target, int(disc.get("max_approved_clips_per_run", 10)))
    max_clip_seconds = min(180, max(1, int(disc.get("max_clip_seconds", 120))))
    source_window_seconds = min(max_clip_seconds, max(10, int(disc.get("source_window_seconds", 35))))

    db = StateDB(DB_PATH)
    print(f"[*] Loaded SQLite deduplication DB ({db.count_clips()} previously seen clips).", flush=True)

    approved_metadata: list[dict] = []
    fallback_pool: list[dict] = []

    try:
        candidates: list[dict] = []
        seen_ids: set[str] = set()

        for item in build_direct_clip_candidates(direct_urls):
            cid = str(item.get("id", ""))
            url = str(item.get("url", ""))
            creator = str(item.get("creator_name", ""))
            title = str(item.get("stream_name", ""))
            if cid and cid not in seen_ids and not db.is_clip_processed(cid, url, creator, title):
                seen_ids.add(cid)
                candidates.append(item)

        print(f"Scanning {len(streamers)} streamers (budget={budget_minutes:.0f}m, target min {min_clips_target} clips)...", flush=True)
        for streamer in streamers:
            if not time_left():
                print("[*] Approaching 25-min budget during discovery; stopping scan.", flush=True)
                break
            try:
                clips = fetch_streamer_clips_no_key(
                    streamer=streamer,
                    clip_range=clip_range,
                    limit=clips_per_streamer,
                )
                for clip in clips:
                    clip_id = str(clip.get("id", ""))
                    url = str(clip.get("url", ""))
                    creator = str(clip.get("creator_name", ""))
                    title = str(clip.get("stream_name", ""))
                    if not clip_id or clip_id in seen_ids or db.is_clip_processed(clip_id, url, creator, title):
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
        print(f"Found {len(candidates)} new candidate leads.", flush=True)

        approved_count = 0
        fmt = str(dl_cfg.get("format", "bv*[vcodec^=avc1]+ba[acodec^=mp4a]/b[vcodec^=avc1]/bv*+ba/b"))
        video_crf = int(dl_cfg.get("video_crf", 20))
        audio_bitrate = str(dl_cfg.get("audio_bitrate", "192k"))

        gemini_enabled = bool(det_cfg.get("gemini_enabled", True))
        gemini_model = str(det_cfg.get("gemini_model", "gemini-3.5-flash-lite"))
        min_confidence = float(det_cfg.get("gemini_min_confidence", 7.5))
        min_hook = float(det_cfg.get("min_hook_strength", 6.8))
        min_action = float(det_cfg.get("min_action_density", 6.2))
        sample_frames = int(det_cfg.get("sample_frames", 6))
        max_retries = int(det_cfg.get("max_retries", 3))

        srt_enabled = bool(sub_cfg.get("enabled", True))
        whisper_model = str(sub_cfg.get("whisper_model", "base"))
        whisper_device = str(sub_cfg.get("device", "cpu"))
        whisper_compute = str(sub_cfg.get("compute_type", "int8"))
        whisper_beam_size = int(sub_cfg.get("beam_size", 1))
        whisper_threads = int(sub_cfg.get("cpu_threads", 2))
        whisper_prompt = sub_cfg.get("initial_prompt")
        max_chars = int(sub_cfg.get("max_chars_per_line", 26))
        max_lines = int(sub_cfg.get("max_lines_per_block", 2))
        pause_gap = float(sub_cfg.get("pause_gap_seconds", 0.45))
        no_speech_th = float(sub_cfg.get("no_speech_threshold", 0.60))
        logprob_th = float(sub_cfg.get("logprob_threshold", -1.10))

        def finalize_approved_clip(entry: dict, approval_tier: str) -> bool:
            nonlocal approved_count
            out_path = entry["out_path"]
            srt_path = entry["srt_path"]
            srt_filename = entry["srt_filename"]

            if not os.path.exists(out_path):
                return False

            created_srt = None
            if srt_enabled and time_left():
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
                    pause_gap_seconds=pause_gap,
                    no_speech_threshold=no_speech_th,
                    logprob_threshold=logprob_th,
                )
                if srt_ok:
                    created_srt = srt_filename

            selected_at = datetime.now(timezone.utc).isoformat()
            approved_count += 1
            db.mark_clip(
                entry["clip_id"],
                entry["creator_name"],
                entry["stream_name"],
                entry["views"],
                approval_tier,
                entry["score"],
                url=entry["url"],
            )
            approved_metadata.append(
                {
                    "clipper_run": clipper_run_label,
                    "run_number": run_number,
                    "run_id": run_id,
                    "approval_tier": approval_tier,
                    "clip_id": entry["clip_id"],
                    "clip_file": entry["filename"],
                    "subtitle_file": created_srt,
                    "creator_name": entry["creator_name"],
                    "stream_name": entry["stream_name"],
                    "stream_link": entry["stream_link"],
                    "game_name": entry["resolved_game"],
                    "source_type": entry["slice_status"],
                    "selection_timestamp": selected_at,
                    "vod_timestamp": {
                        "vod_offset_seconds": entry["source_info"].get("vod_offset_seconds"),
                        "vod_time_hms": entry["source_info"].get("vod_time_hms"),
                    },
                    "clip_window_seconds": {
                        "start": 0.0,
                        "end": round(entry["duration"], 2),
                        "duration": round(entry["duration"], 2),
                    },
                    "view_count": entry["views"],
                    "gemini_score": round(entry["score"], 2),
                    "reason": entry["reason"],
                }
            )
            print(
                f"  [+] APPROVED ({approval_tier}) [{entry['resolved_game']}] "
                f"({entry['duration']:.1f}s, score={entry['score']:.1f}): {entry['filename']}",
                flush=True,
            )
            return True

        for clip in candidates:
            if approved_count >= max_approved or not time_left():
                if not time_left():
                    print("[*] Reached 25-min safety cutoff; moving to fallback/metadata.", flush=True)
                break

            clip_id = str(clip.get("id") or "")
            if not clip_id:
                continue

            creator_name = str(clip.get("creator_name") or "streamer").strip()
            stream_name = str(clip.get("stream_name") or "untitled_stream").strip()
            game_name = str(clip.get("game_name") or "").strip()
            views = int(clip.get("view_count", 0))
            url = str(clip.get("url") or "")
            if not url:
                continue

            print(f"Checking [{creator_name}] -> '{stream_name}' ({views} views)", flush=True)
            out_path = ""
            srt_path = ""

            try:
                source_info = resolve_source_stream_info(url, fallback_streamer=creator_name)
                if source_info.get("creator_name"):
                    creator_name = str(source_info["creator_name"])
                if source_info.get("stream_name"):
                    stream_name = str(source_info["stream_name"])
                if source_info.get("game_name"):
                    game_name = str(source_info["game_name"])
                stream_link = source_info.get("stream_link")

                if db.is_clip_processed(clip_id, url, creator_name, stream_name):
                    print(f"  [-] Already seen after metadata resolution; skipping {clip_id}.", flush=True)
                    continue

                if gaming_only and game_name.strip().lower() in NON_GAMING_CATEGORIES:
                    db.mark_clip(clip_id, creator_name, stream_name, views, "skipped_non_gaming_category", url=url)
                    print(f"  [-] Skipped: non-gaming category '{game_name}'.", flush=True)
                    continue

                base_name = f"{sanitize(creator_name)}_{views}views_{sanitize(stream_name)}_{sanitize(clip_id[:8])}"
                filename = f"{base_name}.mp4"
                out_path = os.path.join(CLIPS_DIR, filename)
                srt_filename = f"{base_name}.srt"
                srt_path = os.path.join(CLIPS_DIR, srt_filename)

                ok, duration, slice_status = slice_from_source_stream(
                    source_info=source_info,
                    fallback_clip_url=url,
                    final_mp4_path=out_path,
                    fmt=fmt,
                    video_crf=video_crf,
                    audio_bitrate=audio_bitrate,
                    max_seconds=max_clip_seconds,
                    source_window_seconds=source_window_seconds,
                )
                if not ok:
                    remove_file_safe(out_path)
                    db.mark_clip(clip_id, creator_name, stream_name, views, slice_status, url=url)
                    print(f"  [!] Skipped ({slice_status}): {clip_id}", flush=True)
                    continue

                resolved_game = game_name or "Unknown Game"
                transient_error = False
                if gemini_enabled:
                    keep, score, reason, resolved_game, transient_error = evaluate_clip_with_gemini(
                        video_path=out_path,
                        stream_name=stream_name,
                        creator_name=creator_name,
                        game_name=game_name,
                        view_count=views,
                        duration_seconds=duration,
                        model_name=gemini_model,
                        min_confidence=min_confidence,
                        min_hook_strength=min_hook,
                        min_action_density=min_action,
                        sample_frames=sample_frames,
                        gaming_only=gaming_only,
                        require_known_game=require_known_game,
                        max_retries=max_retries,
                    )
                else:
                    keep = (not gaming_only) or (resolved_game != "Unknown Game")
                    score, reason = (10.0, "gemini_disabled") if keep else (0.0, "unknown_game_rejected")

                entry = {
                    "clip_id": clip_id,
                    "url": url,
                    "filename": filename,
                    "out_path": out_path,
                    "srt_filename": srt_filename,
                    "srt_path": srt_path,
                    "creator_name": creator_name,
                    "stream_name": stream_name,
                    "stream_link": stream_link,
                    "resolved_game": resolved_game,
                    "slice_status": slice_status,
                    "source_info": source_info,
                    "duration": duration,
                    "views": views,
                    "score": score,
                    "reason": reason,
                }

                if keep:
                    finalize_approved_clip(entry, approval_tier="approved")
                elif transient_error:
                    remove_file_safe(out_path)
                    remove_file_safe(srt_path)
                    print(f"  [~] Transient Gemini error; leaving uncached for retry: {clip_id}", flush=True)
                else:
                    is_gaming_verified = "gaming=True" in reason and resolved_game != "Unknown Game"
                    if is_gaming_verified and score >= 6.0:
                        fallback_pool.append(entry)
                        print(f"  [~] Held in gaming fallback pool (score={score:.1f}): {reason}", flush=True)
                    else:
                        remove_file_safe(out_path)
                        remove_file_safe(srt_path)
                        db.mark_clip(clip_id, creator_name, stream_name, views, "rejected", score, url=url)
                        print(f"  [-] REJECTED (score={score:.1f}): {reason}", flush=True)

            except Exception as exc:
                remove_file_safe(out_path)
                remove_file_safe(srt_path)
                db.mark_clip(clip_id, creator_name, stream_name, views, "skipped_error", url=url)
                print(f"  [!] Skipping clip {clip_id}: {type(exc).__name__}", flush=True)
                continue

        if approved_count < min_clips_target and fallback_pool:
            needed = min_clips_target - approved_count
            print(
                f"[*] Strict pass got {approved_count}/{min_clips_target}. "
                f"Promoting top {min(needed, len(fallback_pool))} gaming-verified fallback clips...",
                flush=True,
            )
            fallback_pool.sort(key=lambda item: (item["score"], item["views"]), reverse=True)
            for fb_entry in fallback_pool:
                if approved_count < min_clips_target:
                    finalize_approved_clip(fb_entry, approval_tier="approved_fallback")
                else:
                    remove_file_safe(fb_entry["out_path"])
                    remove_file_safe(fb_entry["srt_path"])
                    db.mark_clip(
                        fb_entry["clip_id"],
                        fb_entry["creator_name"],
                        fb_entry["stream_name"],
                        fb_entry["views"],
                        "rejected",
                        fb_entry["score"],
                        url=fb_entry["url"],
                    )
        else:
            for fb_entry in fallback_pool:
                remove_file_safe(fb_entry["out_path"])
                remove_file_safe(fb_entry["srt_path"])
                db.mark_clip(
                    fb_entry["clip_id"],
                    fb_entry["creator_name"],
                    fb_entry["stream_name"],
                    fb_entry["views"],
                    "rejected",
                    fb_entry["score"],
                    url=fb_entry["url"],
                )

        write_metadata_json(approved_metadata)
        elapsed = (time.monotonic() - start_monotonic) / 60.0
        print(
            f"Done ({clipper_run_label}, {elapsed:.1f}m). Approved {approved_count} gaming stream clips. "
            f"Total DB rows: {db.count_clips()}.",
            flush=True,
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
