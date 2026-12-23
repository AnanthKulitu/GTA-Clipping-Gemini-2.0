import os
import time
import cv2
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class ClipVerdict(BaseModel):
    is_gaming: bool
    detected_game: str
    confidence: float = Field(ge=0.0, le=10.0)
    hook_strength: float = Field(ge=0.0, le=10.0)
    action_density: float = Field(ge=0.0, le=10.0)
    category: str
    keep: bool
    reason: str


def extract_sample_frames(video_path: str, num_frames: int = 6) -> list[bytes]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []

        count = max(1, min(int(num_frames), 8))
        frames_bytes: list[bytes] = []

        for i in range(count):
            frame_idx = min(
                total_frames - 1,
                max(0, int(total_frames * (i + 1) / (count + 1))),
            )
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            height, width = frame.shape[:2]
            if width > 854 and height > 0:
                new_height = max(1, int(height * 854 / width))
                frame = cv2.resize(frame, (854, new_height))

            ok_jpg, encoded = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            if ok_jpg:
                frames_bytes.append(encoded.tobytes())

        return frames_bytes
    except Exception:
        return []
    finally:
        cap.release()


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__} {exc}".lower()
    return any(
        token in msg
        for token in (
            "503",
            "unavailable",
            "429",
            "resource_exhausted",
            "servererror",
            "deadline",
            "timeout",
            "connection",
        )
    )


def evaluate_clip_with_gemini(
    video_path: str,
    stream_name: str,
    creator_name: str,
    game_name: str,
    view_count: int,
    duration_seconds: float,
    model_name: str = "gemini-3.5-flash-lite",
    min_confidence: float = 7.5,
    min_hook_strength: float = 6.8,
    min_action_density: float = 6.2,
    sample_frames: int = 6,
    gaming_only: bool = True,
    require_known_game: bool = True,
    max_retries: int = 3,
) -> tuple[bool, float, str, str, bool]:
    """Returns (keep, score, reason, detected_game, transient_error)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return False, 0.0, "missing_gemini_api_key_strict_reject", game_name or "Unknown Game", False

    frames = extract_sample_frames(video_path, num_frames=sample_frames)
    if not frames:
        return False, 0.0, "unreadable_frames", game_name or "Unknown Game", False

    gaming_rule = (
        "STRICT GAMING-ONLY ENFORCEMENT:\n"
        "- Set is_gaming=true ONLY if active video game gameplay is clearly visible across the frames "
        "(e.g., GTA 6, GTA 5, GTA 4, Minecraft, Red Dead Redemption, VALORANT, Fortnite, Call of Duty, "
        "World of Warcraft, Resident Evil, Marvel Rivals, etc.).\n"
        "- Any Just Chatting, IRL, webcam-only reaction/talking, music, sports, mobile/web browsing, "
        "loading screens, lobbies, menus, or non-gaming content MUST have is_gaming=false and keep=false.\n"
        "- Put the exact game title in detected_game. If it is not a clear video game, set detected_game='Non-Gaming'.\n"
        if gaming_only
        else ""
    )

    prompt = (
        f"You are a selective gaming highlight curator. Prioritize entertaining, high-energy moments.\n"
        f"{gaming_rule}"
        f"Creator: {creator_name} | Stream Name: '{stream_name}' | Metadata Game: '{game_name or 'unknown'}' | "
        f"Views: {view_count} | Duration: {duration_seconds:.1f}s\n"
        f"Inspect these {len(frames)} sequential frames.\n"
        f"Score confidence (0-10), hook_strength (0-10), and action_density (0-10).\n"
        f"Approve entertaining, high-energy gaming clips: clutches, outplays, chaotic fights/chases, "
        f"funny wipes/fails, major surprises, or strong streamer reactions during gameplay.\n"
        f"Reject genuinely dull clips: slow walking/travel with no action, sitting in menus/lobbies/chatting, "
        f"or dead air.\n"
        f"Set keep=true when is_gaming=true (if gaming_only=true), confidence >= {min_confidence}, "
        f"hook_strength >= {min_hook_strength}, and action_density >= {min_action_density}."
    )

    contents: list = [prompt] + [
        types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg")
        for frame_bytes in frames
    ]

    client = genai.Client(api_key=api_key)
    retries = max(1, int(max_retries))

    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ClipVerdict,
                    temperature=0.1,
                ),
            )
            verdict = response.parsed
            if isinstance(verdict, ClipVerdict):
                score = float(verdict.confidence)
                hook = float(verdict.hook_strength)
                action = float(verdict.action_density)
                raw_detected = (verdict.detected_game or "").strip()
                resolved_game = (
                    game_name
                    or (raw_detected if raw_detected.lower() not in {"", "unknown", "none", "n/a"} else "")
                    or "Unknown Game"
                )

                gaming_ok = True
                if gaming_only:
                    gaming_ok = bool(verdict.is_gaming) and (
                        raw_detected.lower() not in {"non-gaming", "non gaming", "irl", "just chatting"}
                    )
                    if require_known_game and resolved_game == "Unknown Game":
                        gaming_ok = False

                strong_standout = (
                    hook >= float(min_hook_strength) + 0.7
                    and action >= float(min_action_density) + 0.8
                )
                keep = (
                    gaming_ok
                    and score >= float(min_confidence)
                    and hook >= float(min_hook_strength)
                    and action >= float(min_action_density)
                    and (bool(verdict.keep) or strong_standout)
                )
                reason = (
                    f"game={resolved_game} | gaming={verdict.is_gaming} | {verdict.category} "
                    f"(conf={score:.1f}, hook={hook:.1f}, action={action:.1f}): {verdict.reason}"
                ).strip(": ")
                return keep, score, reason, resolved_game, False

            return False, 0.0, "gemini_unstructured_reject", game_name or "Unknown Game", False
        except Exception as exc:
            err_msg = str(exc).replace("\n", " ")[:220]
            transient = _is_transient_gemini_error(exc)
            print(
                f"  [!] Gemini {type(exc).__name__} (attempt {attempt}/{retries}): {err_msg}",
                flush=True,
            )
            if transient and attempt < retries:
                time.sleep(1.5 * (2 ** (attempt - 1)))
                continue
            return False, 0.0, f"gemini_error_reject ({type(exc).__name__})", game_name or "Unknown Game", transient

    return False, 0.0, "gemini_retry_exhausted", game_name or "Unknown Game", True
