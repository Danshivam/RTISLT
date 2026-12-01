#!/usr/bin/env python3
"""Visualize MediaPipe 1.0.1 Holistic Landmarker detections on a video.

Outputs (next to the input video, unless --output-dir is supplied):
  - <video_stem>_mediapipe_annotated.mp4
  - <video_stem>_frame_detection_log.csv

Uses the MediaPipe Tasks API (mp.tasks.vision.HolisticLandmarker), not
mp.solutions.holistic.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import mediapipe as mp


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
)
MODEL_FILENAME = "holistic_landmarker.task"

# Pose landmark connections (MediaPipe Pose landmark indices).
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

# Hand landmark connections for the 21-point hand topology.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
]


def ensure_model(model_path: Path) -> Path:
    """Download the official Holistic Landmarker task bundle if absent."""
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Holistic Landmarker model to: {model_path}")
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "MediaPipe-Holistic-Video-Visualizer/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            with model_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 / total
                        print(f"\rModel download: {pct:5.1f}%", end="", flush=True)
        print()
    except Exception:
        model_path.unlink(missing_ok=True)
        raise

    if not model_path.exists() or model_path.stat().st_size < 1_000_000:
        raise RuntimeError("Downloaded model file is missing or unexpectedly small.")
    print(f"Model downloaded ({model_path.stat().st_size / (1024 * 1024):.1f} MB).")
    return model_path


def get_points(landmarks: Sequence) -> list:
    """Convert MediaPipe landmark objects to a normal Python list."""
    return list(landmarks) if landmarks else []


def xy(point, width: int, height: int) -> tuple[int, int]:
    """Convert normalized coordinates to pixel coordinates."""
    x = int(round(float(point.x) * width))
    y = int(round(float(point.y) * height))
    return x, y


def draw_group(
    frame,
    landmarks: Sequence,
    connections: Iterable[tuple[int, int]],
    color: tuple[int, int, int],
    point_radius: int = 3,
    line_thickness: int = 2,
) -> None:
    """Draw landmark points and the supplied connections."""
    if not landmarks:
        return

    height, width = frame.shape[:2]
    points = [xy(p, width, height) for p in landmarks]

    for start, end in connections:
        if start < len(points) and end < len(points):
            cv2.line(frame, points[start], points[end], color, line_thickness, cv2.LINE_AA)

    for point in points:
        cv2.circle(frame, point, point_radius, color, -1, cv2.LINE_AA)


def draw_face(frame, landmarks: Sequence) -> None:
    """Draw face landmarks as small points; iris points are highlighted."""
    if not landmarks:
        return
    height, width = frame.shape[:2]
    for index, point in enumerate(landmarks):
        center = xy(point, width, height)
        # MediaPipe 1.x Holistic face output has 478 points; the last 10
        # are iris landmarks in the current model bundle.
        color = (0, 220, 255) if index >= 468 else (190, 120, 255)
        radius = 2 if index >= 468 else 1
        cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)


def draw_status(frame, status_lines: list[str]) -> None:
    """Draw a readable status panel in the top-left corner."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56
    thickness = 1
    line_height = 23
    panel_width = 330
    panel_height = 12 + line_height * len(status_lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_width, 8 + panel_height), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    for index, line in enumerate(status_lines):
        y = 29 + index * line_height
        cv2.putText(frame, line, (18, y), font, scale, (245, 245, 245), thickness, cv2.LINE_AA)


def build_landmarker(model_path: Path):
    """Create the MediaPipe Tasks Holistic Landmarker in VIDEO mode."""
    try:
        vision = mp.tasks.vision
        options = vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5,
            min_hand_landmarks_confidence=0.5,
        )
        return vision.HolisticLandmarker.create_from_options(options)
    except AttributeError as exc:
        raise RuntimeError(
            "This MediaPipe install does not expose the Tasks HolisticLandmarker API. "
            f"Detected MediaPipe version: {getattr(mp, '__version__', 'unknown')}. "
            "Confirm that the active environment is using mediapipe==1.0.1."
        ) from exc


def process_video(
    video_path: Path,
    output_dir: Path,
    model_path: Path,
    show_preview: bool = True,
    log_every: int = 100,
) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / f"{video_path.stem}_mediapipe_annotated.mp4"
    csv_path = output_dir / f"{video_path.stem}_frame_detection_log.csv"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open the video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not fps or fps <= 0 or fps != fps:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read video dimensions.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {annotated_path}")

    print(f"MediaPipe version : {mp.__version__}")
    print(f"Python executable : {sys.executable}")
    print(f"Input video       : {video_path}")
    print(f"Video properties  : {width}x{height} at {fps:.3f} FPS")
    print(f"Reported frames   : {reported_frames if reported_frames > 0 else 'unknown'}")
    print("Starting holistic landmark detection. Press Q in the preview to stop early.")

    landmarker = None
    processed = 0
    stopped_early = False
    start_time = time.perf_counter()

    csv_fields = [
        "frame_index",
        "timestamp_ms",
        "timestamp_seconds",
        "inference_ms",
        "pose_detected",
        "pose_landmark_count",
        "face_detected",
        "face_landmark_count",
        "left_hand_detected",
        "left_hand_landmark_count",
        "right_hand_detected",
        "right_hand_landmark_count",
        "total_landmark_count",
        "frame_width",
        "frame_height",
    ]

    try:
        landmarker = build_landmarker(model_path)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
            csv_writer.writeheader()

            frame_index = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                # Use monotonic timestamps derived from frame order. This keeps
                # detect_for_video timestamps increasing even if source metadata
                # contains a rounded or inaccurate FPS value.
                timestamp_ms = int(round(frame_index * 1000.0 / fps))
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                infer_start = time.perf_counter()
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                inference_ms = (time.perf_counter() - infer_start) * 1000.0

                pose = get_points(result.pose_landmarks)
                face = get_points(result.face_landmarks)
                left_hand = get_points(result.left_hand_landmarks)
                right_hand = get_points(result.right_hand_landmarks)

                # Draw body and hand skeletons, then face points.
                draw_group(frame_bgr, pose, POSE_CONNECTIONS, (80, 220, 80), 3, 2)
                draw_group(frame_bgr, left_hand, HAND_CONNECTIONS, (255, 160, 40), 4, 2)
                draw_group(frame_bgr, right_hand, HAND_CONNECTIONS, (40, 180, 255), 4, 2)
                draw_face(frame_bgr, face)

                total_landmarks = len(pose) + len(face) + len(left_hand) + len(right_hand)
                status = [
                    f"Pose: {'YES' if pose else 'NO'} ({len(pose)}/33)",
                    f"Face: {'YES' if face else 'NO'} ({len(face)}/478)",
                    f"Left hand: {'YES' if left_hand else 'NO'} ({len(left_hand)}/21)",
                    f"Right hand: {'YES' if right_hand else 'NO'} ({len(right_hand)}/21)",
                    f"Total landmarks: {total_landmarks}/553",
                    f"Frame: {frame_index + 1} | Inference: {inference_ms:.1f} ms",
                ]
                draw_status(frame_bgr, status)
                writer.write(frame_bgr)

                csv_writer.writerow({
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "timestamp_seconds": round(timestamp_ms / 1000.0, 3),
                    "inference_ms": round(inference_ms, 3),
                    "pose_detected": bool(pose),
                    "pose_landmark_count": len(pose),
                    "face_detected": bool(face),
                    "face_landmark_count": len(face),
                    "left_hand_detected": bool(left_hand),
                    "left_hand_landmark_count": len(left_hand),
                    "right_hand_detected": bool(right_hand),
                    "right_hand_landmark_count": len(right_hand),
                    "total_landmark_count": total_landmarks,
                    "frame_width": width,
                    "frame_height": height,
                })

                processed += 1
                frame_index += 1

                if show_preview:
                    cv2.imshow("MediaPipe 1.0.1 Holistic Landmarker", frame_bgr)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        stopped_early = True
                        break

                if log_every > 0 and processed % log_every == 0:
                    elapsed = time.perf_counter() - start_time
                    rate = processed / elapsed if elapsed > 0 else 0.0
                    if reported_frames > 0:
                        print(f"Processed {processed}/{reported_frames} frames ({rate:.2f} FPS)")
                    else:
                        print(f"Processed {processed} frames ({rate:.2f} FPS)")

    finally:
        cap.release()
        writer.release()
        if landmarker is not None:
            landmarker.close()
        if show_preview:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    print("\nFinished." if not stopped_early else "\nStopped early by user.")
    print(f"Frames processed : {processed}")
    print(f"Elapsed time     : {elapsed:.2f} seconds")
    print(f"Annotated video  : {annotated_path}")
    print(f"Detection CSV    : {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize MediaPipe 1.0.1 Holistic Landmarker detections on a video."
    )
    parser.add_argument("video", type=Path, help="Path to the input video file")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <video folder>/mediapipe_1_0_1_preview)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models") / MODEL_FILENAME,
        help=f"Path to the .task model (default: models/{MODEL_FILENAME})",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Process the video without opening a live preview window",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
        help="Print progress every N frames (0 disables progress messages)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        model_path = ensure_model(args.model.resolve())
        output_dir = args.output_dir or (args.video.resolve().parent / "mediapipe_1_0_1_preview")
        process_video(
            video_path=args.video.resolve(),
            output_dir=output_dir.resolve(),
            model_path=model_path,
            show_preview=not args.no_preview,
            log_every=max(0, args.log_every),
        )
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
