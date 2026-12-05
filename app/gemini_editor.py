import os
import cv2
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class ClipVerdict(BaseModel):
    is_gaming: bool
    confidence: float = Field(ge=0.0, le=10.0)
    category: str
    hook_strength: float = Field(ge=0.0, le=10.0)
    keep: bool
    reason: str


def extract_sample_frames(video_path: str, num_frames: int = 4) -> list[bytes]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []

        count = max(1, min(int(num_frames), 6))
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
    title: str,
    broadcaster: str,
    view_count: int,
    duration_seconds: float,
    model_name: str = "gemini-2.5-flash",
    min_confidence: float = 6.5,
    sample_frames: int = 4,
    gaming_only: bool = True,
) -> tuple[bool, float, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return True, 7.0, "gemini_key_missing_pass"

    frames = extract_sample_frames(video_path, num_frames=sample_frames)
    if not frames:
        return False, 0.0, "unreadable_frames"

    gaming_rule = (
        "STRICT GAMING RULE: Set is_gaming=true ONLY if the frames clearly show video game gameplay "
        "(such as GTA 6, GTA 5, Minecraft, Red Dead, shooters, RPGs, esports, etc.). "
        "If it is Just Chatting, IRL, webcam-only talking, music, sports, or non-gaming content, "
        "set is_gaming=false and keep=false.\n"
        if gaming_only
        else ""
    )

    prompt = (
        f"You are a strict gaming highlight clip curator.\n"
        f"{gaming_rule}"
        f"Streamer: {broadcaster} | Stream/Clip Title: '{title}' | Views: {view_count} | Duration: {duration_seconds:.1f}s\n"
        f"Examine these {len(frames)} sequential frames across the clip.\n"
        f"Score confidence (0.0-10.0) and hook_strength (0.0-10.0) based on exciting gameplay action, "
        f"clutches, fails, rage, police chases, or funny moments.\n"
        f"Set keep=true only if is_gaming=true (when gaming_only is active), confidence >= {min_confidence}, and hook_strength >= 5.5."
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
                temperature=0.15,
            ),
        )
        verdict = response.parsed
        if isinstance(verdict, ClipVerdict):
            score = float(verdict.confidence)
            hook = float(verdict.hook_strength)
            gaming_ok = (not gaming_only) or bool(verdict.is_gaming)
            keep = (
                gaming_ok
                and bool(verdict.keep)
                and score >= float(min_confidence)
                and hook >= 5.5
            )
            reason = (
                f"gaming={verdict.is_gaming} | {verdict.category} (hook={hook:.1f}): {verdict.reason}"
            ).strip(": ")
            return keep, score, reason

        return True, float(min_confidence), "gemini_fallback_pass"
    except Exception as exc:
        return True, float(min_confidence), f"gemini_skip_error ({type(exc).__name__})"
