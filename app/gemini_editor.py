import os
import cv2
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class ClipVerdict(BaseModel):
    confidence: float = Field(ge=0.0, le=10.0)
    category: str
    keep: bool
    reason: str


def extract_sample_frames(video_path: str, num_frames: int = 3) -> list[bytes]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []

        count = max(1, int(num_frames))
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
            if width > 720 and height > 0:
                new_height = max(1, int(height * 720 / width))
                frame = cv2.resize(frame, (720, new_height))

            ok_jpg, encoded = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )
            if ok_jpg:
                frames_bytes.append(encoded.tobytes())

        return frames_bytes
    finally:
        cap.release()


def evaluate_clip_with_gemini(
    video_path: str,
    title: str,
    broadcaster: str,
    view_count: int,
    model_name: str = "gemini-2.5-flash",
    min_confidence: float = 6.5,
    sample_frames: int = 3,
) -> tuple[bool, float, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return True, 7.0, "gemini_api_key_missing_view_velocity_pass"

    frames = extract_sample_frames(video_path, num_frames=sample_frames)
    if not frames:
        return False, 0.0, "unreadable_video_frames"

    prompt = (
        f"You are a viral gaming and livestream clip editor.\n"
        f"Streamer: {broadcaster} | Clip Title: '{title}' | Views: {view_count}\n"
        f"Inspect these {len(frames)} sequential frames from the Twitch clip. "
        f"Score from 0.0 to 10.0 how exciting, funny, dramatic, or viral-worthy this moment is "
        f"(clutches, fails, rage, crazy reactions, hilarious moments = high score; "
        f"AFK screens, menus, sponsor reads, boring walking/talking = low score). "
        f"Set keep=true only if confidence >= {min_confidence}."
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
                temperature=0.2,
            ),
        )
        verdict = response.parsed
        if isinstance(verdict, ClipVerdict):
            score = float(verdict.confidence)
            keep = bool(verdict.keep) and score >= float(min_confidence)
            reason = f"{verdict.category}: {verdict.reason}".strip(": ")
            return keep, score, reason

        return True, float(min_confidence), "gemini_unstructured_fallback"
    except Exception as exc:
        return True, float(min_confidence), f"gemini_error_fallback ({exc})"
