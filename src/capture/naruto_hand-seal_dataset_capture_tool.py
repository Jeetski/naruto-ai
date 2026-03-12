#!/usr/bin/env python3
"""
Naruto / Boruto hand-seal dataset capture tool

What it does:
- Prompts the user with a seal to perform
- Supports canonical seals plus per-seal variants / styles
- Captures webcam video frames
- Optionally uses MediaPipe to crop around one or two hands
- Resizes and saves compact JPGs
- Organizes files into class/variant folders
- Writes metadata CSV + JSONL for later training
- Supports a `none` / `not_here` class

Recommended setup:
    py -3.11 -m venv naruto-ai
    .\naruto-ai\Scripts\activate
    pip install opencv-python mediapipe numpy

Run:
    python naruto_handseal_capture.py

Controls while capturing:
    SPACE  -> start / pause active capture for the current prompt
    N      -> next prompt
    R      -> reshuffle remaining prompts
    V      -> cycle variant for current seal
    C      -> toggle crop mode on/off
    F      -> toggle horizontal flip on/off
    H      -> show/hide help overlay
    ESC/Q  -> quit

Dataset structure:
    dataset/
      images/
        rat/
          standard/
          tilted/
        clone/
          standard/
          one_handed/
        none/
          hands_offscreen/
          random_motion/
      metadata/
        captures.csv
        captures.jsonl
        session.json

Notes:
- This tool is for dataset collection, not training.
- Variants are style buckets for the same canonical class.
- For training, you can either:
  (a) treat variants as subfolders of the same class, or
  (b) flatten to canonical labels only via metadata.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except Exception:
    HAS_MEDIAPIPE = False


# =========================
# Configurable seal catalog
# =========================
# Canonical classes are what the model should ultimately predict.
# Variants are style/angle/execution buckets that still map to the same label.
SEAL_CATALOG: Dict[str, List[str]] = {
    # 12 basic zodiac seals
    "rat": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "ox": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "tiger": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "hare": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "dragon": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "snake": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "horse": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "ram": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "monkey": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "bird": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "dog": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],
    "boar": ["standard", "tilted_left", "tilted_right", "high", "low", "close", "far"],

    # Practical / iconic specials for a game
    "clone": ["standard", "one_handed", "close", "far", "tilted_left", "tilted_right"],
    "confrontation": ["standard", "high", "low", "tilted_left", "tilted_right"],
    "reconciliation": ["standard"],
    "crossed_tiger": ["standard", "tilted_left", "tilted_right"],
    "mirrored_ram": ["standard", "tilted_left", "tilted_right"],
    "jin": ["standard", "tilted_left", "tilted_right"],

    # A few anime / specialty buckets worth testing if your game includes them
    "haku_one_handed": ["standard", "tilted_left", "tilted_right"],
    "sasuke_snake": ["standard", "tilted_left", "tilted_right"],
    "byakugan_variant": ["standard", "sequence_pose_1", "sequence_pose_2"],

    # Negative class
    "none": [
        "hands_offscreen",
        "one_hand_only",
        "random_motion",
        "talking_idle",
        "background_only",
        "wrong_pose",
    ],
}

# Seal descriptions shown on screen to help with collection discipline.
SEAL_HINTS: Dict[str, str] = {
    "rat": "Basic zodiac seal. Hold clearly with both hands visible.",
    "ox": "Basic zodiac seal. Keep fingers separated enough for silhouette.",
    "tiger": "Basic zodiac seal. One of the most important end-seals.",
    "hare": "Basic zodiac seal.",
    "dragon": "Basic zodiac seal.",
    "snake": "Basic zodiac seal. Very common in elemental techniques.",
    "horse": "Basic zodiac seal.",
    "ram": "Basic zodiac seal.",
    "monkey": "Basic zodiac seal.",
    "bird": "Basic zodiac seal.",
    "dog": "Basic zodiac seal. Common in water techniques.",
    "boar": "Basic zodiac seal.",
    "clone": "Cross of both index + middle fingers. Shadow Clone style.",
    "confrontation": "Half tiger / spar sign. Universal combat sign.",
    "reconciliation": "Comrade / post-spar sign. Rare in battle.",
    "crossed_tiger": "Special tiger variant with fingers crossed.",
    "mirrored_ram": "Ram mirrored orientation.",
    "jin": "Yang Water special seal, often treated as separate from the 12.",
    "haku_one_handed": "One-handed Haku-specific seal style.",
    "sasuke_snake": "Special snake-like seal variant associated with Sasuke.",
    "byakugan_variant": "Anime-style Byakugan activation related variant.",
    "none": "Anything that is NOT a valid target seal for the current model.",
}


@dataclass
class CaptureRecord:
    timestamp: float
    rel_path: str
    seal: str
    variant: str
    session_id: str
    camera_index: int
    frame_width: int
    frame_height: int
    saved_width: int
    saved_height: int
    crop_mode: bool
    hand_count_detected: int
    prompt_index: int
    capture_index_for_prompt: int
    jpeg_quality: int
    flipped: bool


class HandCropper:
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.enabled = HAS_MEDIAPIPE
        self.hands = None
        self.mp_hands = None
        self.mp_draw = None
        if self.enabled:
            self.mp_hands = mp.solutions.hands
            self.mp_draw = mp.solutions.drawing_utils
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def detect_and_crop(self, frame_bgr: np.ndarray, pad_ratio: float = 0.2) -> Tuple[np.ndarray, int, Optional[Tuple[int, int, int, int]], Optional[object]]:
        """Return (cropped_frame, hand_count, bbox, results). If no hands found, returns original frame."""
        if not self.enabled or self.hands is None:
            return frame_bgr, 0, None, None

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        if not results.multi_hand_landmarks:
            return frame_bgr, 0, None, results

        x_min, y_min, x_max, y_max = 1.0, 1.0, 0.0, 0.0
        hand_count = 0
        for hand_landmarks in results.multi_hand_landmarks:
            hand_count += 1
            xs = [lm.x for lm in hand_landmarks.landmark]
            ys = [lm.y for lm in hand_landmarks.landmark]
            x_min = min(x_min, min(xs))
            y_min = min(y_min, min(ys))
            x_max = max(x_max, max(xs))
            y_max = max(y_max, max(ys))

        # Expand box a little to include both hands together and context around fingers
        bx1 = max(0, int((x_min - pad_ratio) * w))
        by1 = max(0, int((y_min - pad_ratio) * h))
        bx2 = min(w, int((x_max + pad_ratio) * w))
        by2 = min(h, int((y_max + pad_ratio) * h))

        if bx2 <= bx1 or by2 <= by1:
            return frame_bgr, hand_count, None, results

        crop = frame_bgr[by1:by2, bx1:bx2]
        return crop, hand_count, (bx1, by1, bx2, by2), results


class PromptPlanner:
    def __init__(self, seal_catalog: Dict[str, List[str]], captures_per_variant: int = 120, shuffle: bool = True):
        self.captures_per_variant = captures_per_variant
        self.prompts: List[Tuple[str, str]] = []
        for seal, variants in seal_catalog.items():
            for variant in variants:
                self.prompts.append((seal, variant))
        if shuffle:
            random.shuffle(self.prompts)
        self.index = 0

    def current(self) -> Tuple[str, str]:
        return self.prompts[self.index]

    def next(self) -> None:
        self.index = min(self.index + 1, len(self.prompts) - 1)

    def prev(self) -> None:
        self.index = max(self.index - 1, 0)

    def reshuffle_remaining(self) -> None:
        if self.index >= len(self.prompts) - 1:
            return
        head = self.prompts[:self.index]
        current = [self.prompts[self.index]]
        tail = self.prompts[self.index + 1:]
        random.shuffle(tail)
        self.prompts = head + current + tail

    def cycle_variant(self) -> None:
        seal, variant = self.current()
        variants = SEAL_CATALOG[seal]
        idx = variants.index(variant)
        next_variant = variants[(idx + 1) % len(variants)]
        self.prompts[self.index] = (seal, next_variant)

    def progress_string(self) -> str:
        return f"{self.index + 1}/{len(self.prompts)}"


class DatasetWriter:
    def __init__(self, root: Path, session_id: str, jpeg_quality: int = 82):
        self.root = root
        self.images_dir = root / "images"
        self.meta_dir = root / "metadata"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.meta_dir / "captures.csv"
        self.jsonl_path = self.meta_dir / "captures.jsonl"
        self.session_id = session_id
        self.jpeg_quality = jpeg_quality

        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "rel_path",
                    "seal",
                    "variant",
                    "session_id",
                    "camera_index",
                    "frame_width",
                    "frame_height",
                    "saved_width",
                    "saved_height",
                    "crop_mode",
                    "hand_count_detected",
                    "prompt_index",
                    "capture_index_for_prompt",
                    "jpeg_quality",
                    "flipped",
                ])

    def save_image(self, image_bgr: np.ndarray, record: CaptureRecord) -> None:
        out_path = self.root / record.rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(out_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError(f"Failed to save image to {out_path}")

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                record.timestamp,
                record.rel_path,
                record.seal,
                record.variant,
                record.session_id,
                record.camera_index,
                record.frame_width,
                record.frame_height,
                record.saved_width,
                record.saved_height,
                int(record.crop_mode),
                record.hand_count_detected,
                record.prompt_index,
                record.capture_index_for_prompt,
                record.jpeg_quality,
                int(record.flipped),
            ])

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def save_session_manifest(self, session_data: dict) -> None:
        path = self.meta_dir / "session.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)


# =========================
# Utility functions
# =========================
def square_pad_resize(image_bgr: np.ndarray, target_size: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Cannot resize empty image")

    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x = (target_size - new_w) // 2
    y = (target_size - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def overlay_text(frame: np.ndarray, lines: List[str], x: int = 10, y: int = 24, line_h: int = 24,
                 color: Tuple[int, int, int] = (0, 255, 0)) -> None:
    for i, line in enumerate(lines):
        yy = y + i * line_h
        cv2.putText(frame, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv2.LINE_AA)


def maybe_augment_preview_text(seal: str, variant: str) -> List[str]:
    prompts = {
        "tilted_left": "Rotate hands slightly left",
        "tilted_right": "Rotate hands slightly right",
        "high": "Raise hands slightly higher",
        "low": "Lower hands slightly",
        "close": "Move hands closer to camera",
        "far": "Move hands farther from camera",
        "one_handed": "Use one-handed version if canonically valid",
        "hands_offscreen": "Keep hands out of frame",
        "one_hand_only": "Show one hand only",
        "random_motion": "Wave / move randomly, not a seal",
        "talking_idle": "Idle movement / talking posture",
        "background_only": "No hands in frame",
        "wrong_pose": "Deliberately wrong hand pose",
        "sequence_pose_1": "Use first variant pose seen in the activation sequence",
        "sequence_pose_2": "Use second variant pose seen in the activation sequence",
        "standard": "Hold the canonical version clearly",
    }
    base = prompts.get(variant, "Perform the requested variant")
    return [f"Prompt: {seal} / {variant}", base]


# =========================
# Pre-launch settings menu
# =========================
def configure_settings(defaults: dict) -> dict:
    """
    Show a numbered list of settings, let the user edit any of them
    before capture starts. Type  key=value  to change a setting,
    or press Enter with no input to accept all defaults.
    """
    TYPES = {
        "camera_index": int,
        "dataset_root": str,
        "target_size": int,
        "jpeg_quality": int,
        "capture_every_n_frames": int,
        "captures_per_prompt": int,
        "countdown_seconds": int,
        "start_with_crop": bool,
        "start_flipped": bool,
        "draw_bbox": bool,
        "save_full_frame_copy": bool,
        "max_total_images": int,
        "min_free_gb": float,
    }

    cfg = dict(defaults)
    keys = list(TYPES.keys())

    print("\n" + "=" * 54)
    print("  Naruto Hand Seal Capture  —  Session Settings")
    print("=" * 54)
    for i, k in enumerate(keys):
        print(f"  {i+1:>2}. {k:<26} = {cfg[k]}")
    print("-" * 54)
    print("  Type  key=value  to change a setting.")
    print("  Press Enter with no input to start.")
    print("=" * 54)

    while True:
        try:
            line = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        if "=" not in line:
            print("  Unrecognised input. Use  key=value  format.")
            continue
        key, _, raw = line.partition("=")
        key = key.strip()
        raw = raw.strip()
        if key not in TYPES:
            print(f"  Unknown setting '{key}'. Valid keys: {', '.join(TYPES)}")
            continue
        try:
            t = TYPES[key]
            if t is bool:
                if raw.lower() in ("true", "1", "yes"):
                    cfg[key] = True
                elif raw.lower() in ("false", "0", "no"):
                    cfg[key] = False
                else:
                    raise ValueError(f"Expected true/false, got {raw!r}")
            else:
                cfg[key] = t(raw)
            print(f"  ✓ {key} = {cfg[key]}")
        except ValueError as e:
            print(f"  ✗ Bad value: {e}")

    print("\n  Settings confirmed. Starting capture...\n")
    return cfg


# =========================
# Main app
# =========================
def main() -> None:
    # ---------- User-adjustable capture settings ----------
    camera_index = 0
    dataset_root = Path("data/raw")
    target_size = 224
    jpeg_quality = 82
    capture_every_n_frames = 3
    captures_per_prompt = 120
    start_with_crop = True
    start_flipped = True
    draw_bbox = True
    save_full_frame_copy = False
    countdown_seconds = 3
    session_id = time.strftime("%Y%m%d_%H%M%S")
    # ---------- Safety limits ----------
    max_total_images = 20_000  # hard cap: stop all capture after this many images this session
    min_free_gb = 2.0          # stop capture if free disk space drops below this (GB)
    # -----------------------------------

    # Run interactive settings menu
    cfg = configure_settings({
        "camera_index": camera_index,
        "dataset_root": str(dataset_root),
        "target_size": target_size,
        "jpeg_quality": jpeg_quality,
        "capture_every_n_frames": capture_every_n_frames,
        "captures_per_prompt": captures_per_prompt,
        "countdown_seconds": countdown_seconds,
        "start_with_crop": start_with_crop,
        "start_flipped": start_flipped,
        "draw_bbox": draw_bbox,
        "save_full_frame_copy": save_full_frame_copy,
        "max_total_images": max_total_images,
        "min_free_gb": min_free_gb,
    })
    camera_index          = cfg["camera_index"]
    dataset_root          = Path(cfg["dataset_root"])
    target_size           = cfg["target_size"]
    jpeg_quality          = cfg["jpeg_quality"]
    capture_every_n_frames = cfg["capture_every_n_frames"]
    captures_per_prompt   = cfg["captures_per_prompt"]
    countdown_seconds     = cfg["countdown_seconds"]
    start_with_crop       = cfg["start_with_crop"]
    start_flipped         = cfg["start_flipped"]
    draw_bbox             = cfg["draw_bbox"]
    save_full_frame_copy  = cfg["save_full_frame_copy"]
    max_total_images      = cfg["max_total_images"]
    min_free_gb           = cfg["min_free_gb"]

    dataset_root.mkdir(parents=True, exist_ok=True)
    planner = PromptPlanner(SEAL_CATALOG, captures_per_variant=captures_per_prompt, shuffle=True)
    writer = DatasetWriter(dataset_root, session_id=session_id, jpeg_quality=jpeg_quality)
    cropper = HandCropper()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    # Try sensible defaults
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    crop_mode = start_with_crop and HAS_MEDIAPIPE
    flip_frame = start_flipped
    show_help = True
    active_capture = False
    frame_idx = 0
    saved_for_current = 0
    total_saved = 0
    safety_halt = False          # set True when a safety limit is hit
    countdown_start: Optional[float] = None

    session_manifest = {
        "session_id": session_id,
        "camera_index": camera_index,
        "target_size": target_size,
        "jpeg_quality": jpeg_quality,
        "capture_every_n_frames": capture_every_n_frames,
        "captures_per_prompt": captures_per_prompt,
        "crop_mode_initial": crop_mode,
        "flip_frame_initial": flip_frame,
        "mediapipe_available": HAS_MEDIAPIPE,
        "seal_catalog": SEAL_CATALOG,
    }
    writer.save_session_manifest(session_manifest)

    print("Controls: SPACE=start/pause, N=next, V=cycle variant, R=reshuffle, C=crop, F=flip, H=help, ESC/Q=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Webcam read failed.")
            break

        if flip_frame:
            frame = cv2.flip(frame, 1)

        display = frame.copy()
        seal, variant = planner.current()
        frame_h, frame_w = frame.shape[:2]

        hand_count = 0
        bbox = None
        mp_results = None

        processed_frame = frame
        if crop_mode:
            processed_frame, hand_count, bbox, mp_results = cropper.detect_and_crop(frame)
            if draw_bbox and bbox is not None:
                bx1, by1, bx2, by2 = bbox
                cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 255, 255), 2)

        preview = square_pad_resize(processed_frame, target_size)
        preview_big = cv2.resize(preview, (target_size * 2, target_size * 2), interpolation=cv2.INTER_NEAREST)
        ph, pw = preview_big.shape[:2]
        display[10:10 + ph, frame_w - pw - 10:frame_w - 10] = preview_big
        cv2.rectangle(display, (frame_w - pw - 10, 10), (frame_w - 10, 10 + ph), (255, 255, 255), 2)

        # Countdown logic
        countdown_text = None
        if active_capture and countdown_start is not None:
            elapsed = time.time() - countdown_start
            remaining = countdown_seconds - int(elapsed)
            if elapsed < countdown_seconds:
                countdown_text = f"Starting in {max(1, remaining)}..."
            else:
                countdown_start = None

        # Save logic
        if active_capture and countdown_start is None:
            # --- Safety checks before every save attempt ---
            if total_saved >= max_total_images:
                if not safety_halt:
                    safety_halt = True
                    active_capture = False
                    print(f"[SAFETY] Session image cap reached ({max_total_images}). Capture halted.")
            else:
                free_gb = shutil.disk_usage(dataset_root).free / (1024 ** 3)
                if free_gb < min_free_gb:
                    if not safety_halt:
                        safety_halt = True
                        active_capture = False
                        print(f"[SAFETY] Low disk space ({free_gb:.2f} GB free < {min_free_gb} GB limit). Capture halted.")

            if active_capture and frame_idx % capture_every_n_frames == 0 and saved_for_current < captures_per_prompt:
                rel_dir = Path("images") / seal / variant
                rel_name = f"{seal}__{variant}__{session_id}__{saved_for_current:04d}.jpg"
                rel_path = rel_dir / rel_name
                save_img = preview.copy()
                writer.save_image(
                    save_img,
                    CaptureRecord(
                        timestamp=time.time(),
                        rel_path=str(rel_path).replace("\\", "/"),
                        seal=seal,
                        variant=variant,
                        session_id=session_id,
                        camera_index=camera_index,
                        frame_width=frame_w,
                        frame_height=frame_h,
                        saved_width=target_size,
                        saved_height=target_size,
                        crop_mode=crop_mode,
                        hand_count_detected=hand_count,
                        prompt_index=planner.index,
                        capture_index_for_prompt=saved_for_current,
                        jpeg_quality=jpeg_quality,
                        flipped=flip_frame,
                    ),
                )

                if save_full_frame_copy:
                    full_rel_dir = Path("images_full") / seal / variant
                    full_rel_name = f"{seal}__{variant}__{session_id}__{saved_for_current:04d}.jpg"
                    full_rel_path = dataset_root / full_rel_dir / full_rel_name
                    full_rel_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(full_rel_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

                saved_for_current += 1
                total_saved += 1

            if saved_for_current >= captures_per_prompt:
                active_capture = False
                countdown_start = None
                planner.next()
                if planner.index >= len(planner.prompts) - 1 and saved_for_current >= captures_per_prompt:
                    # Keep last prompt but reset counter below for visibility
                    pass
                saved_for_current = 0

        free_gb = shutil.disk_usage(dataset_root).free / (1024 ** 3)
        help_lines = [
            f"Session: {session_id}",
            f"Progress: {planner.progress_string()}",
            f"Seal: {seal}",
            f"Variant: {variant}",
            f"Saved current: {saved_for_current}/{captures_per_prompt}  |  Total: {total_saved}/{max_total_images}",
            f"Crop mode: {'ON' if crop_mode else 'OFF'} (MediaPipe {'OK' if HAS_MEDIAPIPE else 'MISSING'})",
            f"Flip: {'ON' if flip_frame else 'OFF'}",
            f"Hands detected: {hand_count}",
            f"Capture: {'ACTIVE' if active_capture else ('!! SAFETY HALT !!' if safety_halt else 'PAUSED')}",
            f"Disk free: {free_gb:.1f} GB",
        ]
        overlay_text(display, help_lines, x=10, y=28)

        hint_lines = maybe_augment_preview_text(seal, variant)
        hint_lines.append(f"Hint: {SEAL_HINTS.get(seal, '')}")
        overlay_text(display, hint_lines, x=10, y=280, color=(255, 255, 0))

        if countdown_text:
            overlay_text(display, [countdown_text], x=10, y=430, color=(0, 165, 255))

        if show_help:
            controls = [
                "SPACE start/pause capture",
                "N next prompt",
                "V cycle variant",
                "R reshuffle remaining prompts",
                "C toggle crop mode",
                "F toggle mirror/flip",
                "H hide/show this help",
                "ESC or Q quit",
            ]
            overlay_text(display, controls, x=10, y=500, color=(255, 200, 200))

        cv2.imshow("Naruto Hand Seal Capture", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q")):
            break
        elif key == ord("h"):
            show_help = not show_help
        elif key == ord("c"):
            crop_mode = not crop_mode if HAS_MEDIAPIPE else False
        elif key == ord("f"):
            flip_frame = not flip_frame
        elif key == ord("r"):
            planner.reshuffle_remaining()
        elif key == ord("v"):
            planner.cycle_variant()
            saved_for_current = 0
            active_capture = False
            countdown_start = None
        elif key == ord("n"):
            planner.next()
            saved_for_current = 0
            active_capture = False
            countdown_start = None
        elif key == 32:  # SPACE
            if not active_capture:
                active_capture = True
                countdown_start = time.time()
            else:
                active_capture = False
                countdown_start = None

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    writer.save_session_manifest(session_manifest)
    print("Capture session ended.")


if __name__ == "__main__":
    main()
