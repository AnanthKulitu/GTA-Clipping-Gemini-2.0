import os
import cv2
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class ClipVerdict(BaseModel):
    is_gaming: bool
    detected_game: str
    confidence: float = Field(ge=0.0, le=10.0)
    hook_strength: float = Field(ge=0.0, le=10.0)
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


def evaluate_clip_with_gemini(
    video_path: str,
    stream_name: str,
    creator_name: str,
    game_name: str,
    view_count: int,
    duration_seconds: float,
    model_name: str = "gemini-2.5-flash",
    min_confidence: float = 7.8,
    min_hook_strength: float = 7.2,
    sample_frames: int = 6,
    gaming_only: bool = True,
) -> tuple[bool, float, str, str]:
    """Returns (keep, score, reason, detected_game)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("  [!] GEMINI_API_KEY is empty; passing clip by default.", flush=True)
        return True, float(min_confidence), "missing_gemini_api_key_pass", game_name

    frames = extract_sample_frames(video_path, num_frames=sample_frames)
    if not frames:
        return False, 0.0, "unreadable_frames", game_name

    gaming_rule = (
        "STRICT GAMING RULE: Set is_gaming=true ONLY when active video game gameplay is clearly visible "
        "(e.g. GTA 6, GTA 5, Minecraft, Red Dead Redemption, VALORANT, Fortnite, Call of Duty, etc.). "
        "Just Chatting, IRL, webcam talking, music, sports, menus, or static screens MUST have is_gaming=false and keep=false.\n"
        if gaming_only
        else ""
    )

    prompt = (
        f"You are a ruthless highlight-reel gaming producer. Reject anything dull or average.\n"
        f"{gaming_rule}"
        f"Creator: {creator_name} | Stream Name: '{stream_name}' | Metadata Game: '{game_name or 'unknown'}' | "
        f"Views: {view_count} | Duration: {duration_seconds:.1f}s\n"
        f"Examine these {len(frames)} sequential frames.\n"
        f"Identify the exact game title in detected_game (or 'Non-Gaming' if not a game).\n"
        f"Keep ONLY high-energy highlights: clutches, insane plays, chaotic chases/fights, big fails, "
        f"major surprises, or peak comedic reactions.\n"
        f"Reject boring clips: slow movement, routine driving/walking, sitting in lobbies/menus/chatting, "
        f"or low-stakes filler.\n"
        f"Set keep=true ONLY if is_gaming=true (when gaming_only=true), confidence >= {min_confidence}, "
        f"and hook_strength >= {min_hook_strength}."
    )

    contents: list = [prompt] + [
        types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg")
        for frame_bytes in frames
    ]

    try:
        client = genai.Client(api_key=api_key)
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
            resolved_game = (
                game_name
                or (verdict.detected_game or "").strip()
                or "Unknown Game"
            )
            gaming_ok = (not gaming_only) or bool(verdict.is_gaming)
            keep = (
                gaming_ok
                and bool(verdict.keep)
                and score >= float(min_confidence)
                and hook >= float(min_hook_strength)
            )
            reason = (
                f"game={resolved_game} | gaming={verdict.is_gaming} | {verdict.category} "
                f"(conf={score:.1f}, hook={hook:.1f}): {verdict.reason}"
            ).strip(": ")
            return keep, score, reason, resolved_game

        print("  [!] Gemini returned unstructured response; passing clip.", flush=True)
        return True, float(min_confidence), "gemini_unstructured_pass", game_name or "Unknown Game"
    except Exception as exc:
        err_msg = str(exc).replace("\n", " ")[:220]
        print(f"  [!] Gemini {type(exc).__name__}: {err_msg}", flush=True)
        return True, float(min_confidence), f"gemini_error_pass ({type(exc).__name__})", game_name or "Unknown Game"
