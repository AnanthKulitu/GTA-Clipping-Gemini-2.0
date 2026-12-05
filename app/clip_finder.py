import re
from typing import Any
from yt_dlp import YoutubeDL


def _build_clips_url(streamer: str, clip_range: str = "last_day") -> str:
    slug = streamer.strip().lower().lstrip("@")
    range_map = {
        "last_day": "24h",
        "last_week": "7d",
        "last_month": "30d",
        "all_time": "all",
    }
    param_range = range_map.get(clip_range, "24h")
    return f"https://www.twitch.tv/{slug}/clips?filter=clips&range={param_range}"


def _extract_clip_id_from_url(url: str) -> str:
    match = re.search(r"(?:clips\.twitch\.tv/|/clip/)([A-Za-z0-9_-]+)", url)
    if match:
        return match.group(1)
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", url.strip()).strip("_")
    return cleaned[-32:] if cleaned else "direct_clip"


def fetch_streamer_clips_no_key(
    streamer: str,
    clip_range: str = "last_day",
    limit: int = 6,
) -> list[dict[str, Any]]:
    url = _build_clips_url(streamer, clip_range=clip_range)
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "playlistend": max(1, min(int(limit), 30)),
        "skip_download": True,
        "socket_timeout": 15,
    }

    results: list[dict[str, Any]] = []
    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if not info:
                return results

            entries = info.get("entries") or [info]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                clip_id = str(entry.get("id") or "").strip()
                clip_url = str(
                    entry.get("url") or entry.get("webpage_url") or ""
                ).strip()
                if clip_url and not clip_url.startswith("http"):
                    clip_url = f"https://clips.twitch.tv/{clip_id}" if clip_id else ""
                if not clip_id or not clip_url:
                    continue

                views_raw = entry.get("view_count")
                try:
                    views = int(views_raw) if views_raw is not None else 0
                except (TypeError, ValueError):
                    views = 0

                broadcaster = str(
                    entry.get("uploader")
                    or entry.get("channel")
                    or streamer.strip()
                )
                title = str(entry.get("title") or "untitled")

                results.append(
                    {
                        "id": clip_id,
                        "broadcaster_name": broadcaster,
                        "title": title,
                        "view_count": views,
                        "url": clip_url,
                    }
                )
    except Exception:
        return results

    return results


def build_direct_clip_candidates(clip_urls: list[str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for raw_url in clip_urls or []:
        url = str(raw_url or "").strip()
        if not url:
            continue
        clip_id = _extract_clip_id_from_url(url)
        candidates.append(
            {
                "id": clip_id,
                "broadcaster_name": "direct_url",
                "title": f"direct_{clip_id}",
                "view_count": 999999,
                "url": url,
            }
        )
    return candidates
