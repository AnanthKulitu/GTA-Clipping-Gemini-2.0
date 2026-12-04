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

CLIPS_DIR = "data/clips"
DB_PATH = "data/state.sqlite3"


def sanitize(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip()).strip("_")
    return cleaned[:50] if cleaned else "clip"


def has_audio_stream(filepath: str) -> bool:
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return False
    cmd = [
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
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return "audio" in (res.stdout or "").lower()


def download_high_quality_clip(
    clip_url: str, output_path: str, fmt: str, audio_bitrate: str
) -> bool:
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-warnings",
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "--postprocessor-args",
        f"Merger:-c:v copy -c:a aac -b:a {audio_bitrate}",
        "-o",
        output_path,
        clip_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not os.path.exists(output_path):
        err_tail = (res.stderr or res.stdout or "").strip()[-250:]
        print(f"  [!] Download failed for {clip_url}: {err_tail}")
        if os.path.exists(output_path):
            os.remove(output_path)
        return False

    if not has_audio_stream(output_path):
        print(f"  [!] Rejected (no valid audio stream): {output_path}")
        os.remove(output_path)
        return False

    return True


def main() -> None:
    os.makedirs(CLIPS_DIR, exist_ok=True)

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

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

    disc = cfg.get("discovery", {})
    dl_cfg = cfg.get("download", {})
    det_cfg = cfg.get("detector", {})

    clip_range = str(disc.get("clip_range", "last_day"))
    clips_per_streamer = int(disc.get("clips_checked_per_streamer", 8))
    min_clip_views = int(disc.get("min_clip_views", 500))
    max_approved = int(disc.get("max_approved_clips_per_run", 15))

    db = StateDB(DB_PATH)
    try:
        candidates: list[dict] = []
        seen_ids: set[str] = set()

        for item in build_direct_clip_candidates(direct_urls):
            cid = str(item["id"])
            if cid and cid not in seen_ids and not db.is_clip_processed(cid):
                seen_ids.add(cid)
                candidates.append(item)

        print(f"Scanning {len(streamers)} Twitch streamers without API keys...")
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
                print(f"  [!] Error fetching clips for {streamer}: {exc}")

        candidates.sort(key=lambda item: int(item.get("view_count", 0)), reverse=True)
        print(f"Found {len(candidates)} new candidate clips.")

        approved_count = 0
        fmt = str(dl_cfg.get("format", "bestvideo+bestaudio/best"))
        audio_bitrate = str(dl_cfg.get("audio_bitrate", "192k"))

        gemini_enabled = bool(det_cfg.get("gemini_enabled", True))
        gemini_model = str(det_cfg.get("gemini_model", "gemini-2.5-flash"))
        min_confidence = float(det_cfg.get("gemini_min_confidence", 6.5))
        sample_frames = int(det_cfg.get("sample_frames", 3))

        for clip in candidates:
            if approved_count >= max_approved:
                break

            clip_id = str(clip["id"])
            b_name = str(clip.get("broadcaster_name") or "streamer")
            title = str(clip.get("title") or "untitled")
            views = int(clip.get("view_count", 0))
            url = str(clip.get("url") or "")
            if not url:
                continue

            filename = (
                f"{sanitize(b_name)}_{views}views_{sanitize(title)}_{sanitize(clip_id[:8])}.mp4"
            )
            out_path = os.path.join(CLIPS_DIR, filename)

            print(f"Processing [{b_name}] ({views} views): {title}")
            downloaded = download_high_quality_clip(
                clip_url=url,
                output_path=out_path,
                fmt=fmt,
                audio_bitrate=audio_bitrate,
            )
            if not downloaded:
                db.mark_clip(clip_id, b_name, title, views, "download_failed")
                continue

            if gemini_enabled:
                keep, score, reason = evaluate_clip_with_gemini(
                    video_path=out_path,
                    title=title,
                    broadcaster=b_name,
                    view_count=views,
                    model_name=gemini_model,
                    min_confidence=min_confidence,
                    sample_frames=sample_frames,
                )
            else:
                keep, score, reason = True, 10.0, "gemini_disabled"

            if keep:
                approved_count += 1
                db.mark_clip(clip_id, b_name, title, views, "approved", score)
                print(f"  [+] APPROVED (score={score:.1f}): {reason}")
            else:
                if os.path.exists(out_path):
                    os.remove(out_path)
                db.mark_clip(clip_id, b_name, title, views, "rejected", score)
                print(f"  [-] REJECTED (score={score:.1f}): {reason}")

        print(f"Finished run. Approved clips ready for ZIP artifact: {approved_count}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
