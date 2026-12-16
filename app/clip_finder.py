import re
from typing import Any
from yt_dlp import YoutubeDL

CLIPPER_NOISE_PATTERNS = (
    "compilation",
    "clip dump",
    "best clips",
    "top clips",
    "highlights",
    "tiktok",
    "yt shorts",
    "youtube shorts",
    "reupload",
    "clip channel",
    "clips channel",
)


def is_likely_third_party_clipper(title: str, creator: str) -> bool:
    haystack = f"{title} {creator}".lower()
    return any(pat in haystack for pat in CLIPPER_NOISE_PATTERNS)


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


def _format_hms(seconds: float) -> str:
    total = max(0, int(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def resolve_source_stream_info(clip_url: str, fallback_streamer: str = "") -> dict[str, Any]:
    """Extracts broadcaster name, original stream/VOD link, timestamp offset, and game info."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "socket_timeout": 15,
    }
    info: dict[str, Any] = {}
    try:
        with YoutubeDL(ydl_opts) as ydl:
            extracted = ydl.extract_info(clip_url, download=False)
            if isinstance(extracted, dict):
                info = extracted
    except Exception:
        info = {}

    vod_id = str(
        info.get("vod_id")
        or info.get("stream_id")
        or info.get("broadcast_id")
        or ""
    ).strip()
    vod_url = str(info.get("vod_url") or "").strip()
    if not vod_url and vod_id:
        vod_url = f"https://www.twitch.tv/videos/{vod_id}"

    offset_sec: float | None = None
    for key in ("vod_offset", "start_time", "offset", "timestamp"):
        val = info.get(key)
        if val is not None:
            try:
                num = float(val)
                if num >= 0:
                    offset_sec = round(num, 2)
                    break
            except (TypeError, ValueError):
                pass

    # Prioritize broadcaster (channel / creator / fallback_streamer) over clip uploader
    broadcaster = str(
        info.get("channel")
        or info.get("creator")
        or fallback_streamer
        or info.get("uploader_id")
        or info.get("uploader")
        or ""
    ).strip()

    channel_slug = str(
        info.get("channel_id")
        or fallback_streamer
        or broadcaster
        or ""
    ).strip().lower().lstrip("@")

    stream_link = vod_url or (
        f"https://www.twitch.tv/{channel_slug}" if channel_slug else None
    )

    stream_name = str(
        info.get("stream_title")
        or info.get("series_title")
        or info.get("title")
        or "untitled_stream"
    ).strip()

    game_name = str(
        info.get("game")
        or info.get("category")
        or info.get("series")
        or ""
    ).strip()

    return {
        "creator_name": broadcaster or "unknown_creator",
        "stream_name": stream_name,
        "stream_link": stream_link,
        "game_name": game_name,
        "vod_url": vod_url,
        "vod_offset_seconds": offset_sec,
        "vod_time_hms": _format_hms(offset_sec) if offset_sec is not None else None,
        "clip_url": str(info.get("webpage_url") or info.get("url") or clip_url).strip(),
    }


def fetch_streamer_clips_no_key(
    streamer: str,
    clip_range: str = "last_day",
    limit: int = 10,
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

                # Use the streamer slug / channel rather than the clip uploader
                creator = str(
                    entry.get("channel")
                    or streamer.strip()
                    or entry.get("uploader")
                ).strip()
                stream_title = str(
                    entry.get("stream_title") or entry.get("title") or "untitled_stream"
                ).strip()
                game_name = str(
                    entry.get("game") or entry.get("category") or ""
                ).strip()

                if is_likely_third_party_clipper(stream_title, creator):
                    continue

                results.append(
                    {
                        "id": clip_id,
                        "creator_name": creator,
                        "stream_name": stream_title,
                        "game_name": game_name,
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
                "creator_name": "creator",
                "stream_name": f"stream_{clip_id}",
                "game_name": "",
                "view_count": 999999,
                "url": url,
            }
        )
    return candidates
