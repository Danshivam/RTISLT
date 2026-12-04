#!/usr/bin/env python3
"""MediaPipe 1.0.1 Holistic video visualizer with landmark-quality diagnostics.

This is an inspection tool, not an automatic dataset-cleaning or ground-truth tool.
It records detector outputs, coordinate bounds, optional visibility/presence scores,
per-finger availability, face framing, possible hand/face overlap, temporal jumps,
and a simple image-blur indicator.

It does NOT claim that an in-frame landmark is truly visible or anatomically correct.
Occlusion and anatomical completeness still require visual review.

Usage:
  python visualize_mediapipe_holistic_quality.py input.mp4
  python visualize_mediapipe_holistic_quality.py input.mp4 --no-preview
  python visualize_mediapipe_holistic_quality.py input.mp4 --model models/holistic_landmarker.task
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
)
DEFAULT_MODEL = Path("models") / "holistic_landmarker.task"

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
]

# MediaPipe 21-point hand topology: wrist + four points per digit.
FINGER_GROUPS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model_path: Path) -> Path:
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Holistic Landmarker model to: {model_path}")
    request = urllib.request.Request(
        MODEL_URL, headers={"User-Agent": "ISL-Holistic-Quality-Visualizer/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response, model_path.open("wb") as out:
            total = int(response.headers.get("Content-Length", "0") or 0)
            done = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\rDownloaded {100 * done / total:5.1f}%", end="", flush=True)
        print()
    except Exception:
        model_path.unlink(missing_ok=True)
        raise
    if not model_path.exists() or model_path.stat().st_size < 1_000_000:
        raise RuntimeError("Model download failed or produced an unexpectedly small file.")
    return model_path


def build_landmarker(model_path: Path, args: argparse.Namespace):
    try:
        vision = mp.tasks.vision
        opts = vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=args.face_detection_confidence,
            # These are the same effective 0.5 thresholds used by the main
            # INCLUDE extractor. In newer MediaPipe docs they are also named
            # min_face_presence_confidence and min_pose_presence_confidence.
            min_face_landmarks_confidence=args.face_presence_confidence,
            min_pose_detection_confidence=args.pose_detection_confidence,
            min_pose_landmarks_confidence=args.pose_presence_confidence,
            min_hand_landmarks_confidence=args.hand_landmarks_confidence,
        )
        return vision.HolisticLandmarker.create_from_options(opts)
    except Exception as exc:
        raise RuntimeError(
            "Could not create HolisticLandmarker. Check that this environment uses "
            f"the intended MediaPipe version and model asset. Version={getattr(mp, '__version__', 'unknown')}; "
            f"model={model_path}"
        ) from exc


def as_points(group: Any) -> list:
    return list(group) if group else []


def point_arrays(points: Sequence) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return xyz, finite, in-frame, and near-border arrays."""
    if not points:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, np.zeros(0, bool), np.zeros(0, bool), np.zeros(0, bool)
    xyz = np.array(
        [[getattr(p, "x", np.nan), getattr(p, "y", np.nan), getattr(p, "z", np.nan)] for p in points],
        dtype=np.float64,
    )
    finite = np.isfinite(xyz[:, :2]).all(axis=1)
    in_frame = finite & (xyz[:, 0] >= 0.0) & (xyz[:, 0] <= 1.0) & (xyz[:, 1] >= 0.0) & (xyz[:, 1] <= 1.0)
    near_border = in_frame & (
        (xyz[:, 0] <= 0.02) | (xyz[:, 0] >= 0.98) |
        (xyz[:, 1] <= 0.02) | (xyz[:, 1] >= 0.98)
    )
    return xyz, finite, in_frame, near_border


def safe_pct(n: int | float, d: int | float) -> float | None:
    return round(100.0 * float(n) / float(d), 3) if d else None


def optional_score_metrics(points: Sequence, attr: str, threshold: float) -> dict[str, Any]:
    vals = []
    for p in points:
        value = getattr(p, attr, None)
        if value is not None:
            try:
                v = float(value)
                if math.isfinite(v):
                    vals.append(v)
            except (TypeError, ValueError):
                pass
    return {
        f"{attr}_available_count": len(vals),
        f"{attr}_mean": round(float(np.mean(vals)), 4) if vals else None,
        f"{attr}_below_threshold_pct": safe_pct(sum(v < threshold for v in vals), len(vals)),
    }


def group_metrics(points: Sequence, expected: int, prefix: str, score_threshold: float) -> dict[str, Any]:
    xyz, finite, in_frame, near = point_arrays(points)
    count = len(points)
    metrics: dict[str, Any] = {
        f"{prefix}_returned": bool(count),
        f"{prefix}_count": count,
        f"{prefix}_expected": expected,
        f"{prefix}_count_pct": safe_pct(count, expected),
        f"{prefix}_finite_count": int(finite.sum()),
        f"{prefix}_in_frame_count": int(in_frame.sum()),
        f"{prefix}_in_frame_pct": safe_pct(in_frame.sum(), expected),
        f"{prefix}_out_of_frame_count": int((finite & ~in_frame).sum()),
        f"{prefix}_out_of_frame_pct": safe_pct((finite & ~in_frame).sum(), max(count, 0)),
        f"{prefix}_near_border_count": int(near.sum()),
        f"{prefix}_near_border_pct": safe_pct(near.sum(), max(count, 0)),
    }
    metrics.update(optional_score_metrics(points, "visibility", score_threshold))
    metrics.update(optional_score_metrics(points, "presence", score_threshold))

    # Use all finite predicted coordinates for the bbox. This is deliberate:
    # out-of-frame predictions are evidence of possible clipping and must not
    # disappear from the bbox calculation.
    if finite.any():
        xy = xyz[finite, :2]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        metrics.update({
            f"{prefix}_bbox_xmin": round(float(xmin), 5),
            f"{prefix}_bbox_ymin": round(float(ymin), 5),
            f"{prefix}_bbox_xmax": round(float(xmax), 5),
            f"{prefix}_bbox_ymax": round(float(ymax), 5),
            f"{prefix}_bbox_width_pct": round(float((xmax - xmin) * 100), 3),
            f"{prefix}_bbox_height_pct": round(float((ymax - ymin) * 100), 3),
            f"{prefix}_touches_border": bool(
                xmin <= 0.02 or ymin <= 0.02 or xmax >= 0.98 or ymax >= 0.98
            ),
            f"{prefix}_center_x": round(float((xmin + xmax) / 2), 5),
            f"{prefix}_center_y": round(float((ymin + ymax) / 2), 5),
        })
    else:
        for key in ["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax", "bbox_width_pct", "bbox_height_pct", "center_x", "center_y"]:
            metrics[f"{prefix}_{key}"] = None
        metrics[f"{prefix}_touches_border"] = None
    return metrics


def finger_metrics(points: Sequence, prefix: str) -> dict[str, Any]:
    _, _, in_frame, _ = point_arrays(points)
    out: dict[str, Any] = {}
    for finger, indices in FINGER_GROUPS.items():
        valid = sum(1 for i in indices if i < len(in_frame) and in_frame[i])
        out[f"{prefix}_{finger}_in_frame_count"] = valid
        out[f"{prefix}_{finger}_in_frame_pct"] = safe_pct(valid, len(indices))
    return out


def face_grid_coverage(points: Sequence, grid_size: int = 4) -> tuple[int, float | None]:
    """Spatial coverage proxy over face landmark bbox; not a semantic face-region detector."""
    xyz, _, in_frame, _ = point_arrays(points)
    finite = np.isfinite(xyz[:, :2]).all(axis=1)
    if not finite.any():
        return 0, None
    xy = xyz[finite, :2]
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-8)
    cells: set[tuple[int, int]] = set()
    for x, y in xy:
        gx = min(grid_size - 1, max(0, int((x - lo[0]) / span[0] * grid_size)))
        gy = min(grid_size - 1, max(0, int((y - lo[1]) / span[1] * grid_size)))
        cells.add((gx, gy))
    total = grid_size * grid_size
    return len(cells), safe_pct(len(cells), total)


def bbox_overlap_pct(a: Sequence, b: Sequence) -> float | None:
    """Intersection area of hand bbox over face bbox; a possible-overlap cue only."""
    ax, _, aok, _ = point_arrays(a)
    bx, _, bok, _ = point_arrays(b)
    afinite = np.isfinite(ax[:, :2]).all(axis=1)
    bfinite = np.isfinite(bx[:, :2]).all(axis=1)
    if not afinite.any() or not bfinite.any():
        return None
    aa, bb = ax[afinite, :2], bx[bfinite, :2]
    ax0, ay0 = aa.min(axis=0); ax1, ay1 = aa.max(axis=0)
    bx0, by0 = bb.min(axis=0); bx1, by1 = bb.max(axis=0)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    face_area = max(0.0, (bx1 - bx0) * (by1 - by0))
    return round(100.0 * inter / face_area, 3) if face_area > 1e-9 else 0.0


POSE_LABELS = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
HAND_LABELS = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]


def make_point_records(frame_index: int, timestamp_ms: int, groups: dict[str, list]) -> list[dict[str, Any]]:
    """One row per expected landmark slot, including explicit missing slots."""
    expected = {"pose": 33, "face": 478, "left_hand": 21, "right_hand": 21}
    records: list[dict[str, Any]] = []
    for group_name, total in expected.items():
        points = groups[group_name]
        for idx in range(total):
            found = idx < len(points)
            p = points[idx] if found else None
            x = float(p.x) if p is not None and getattr(p, "x", None) is not None else None
            y = float(p.y) if p is not None and getattr(p, "y", None) is not None else None
            z = float(p.z) if p is not None and getattr(p, "z", None) is not None else None
            finite = x is not None and y is not None and math.isfinite(x) and math.isfinite(y)
            in_frame = bool(finite and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
            vis = getattr(p, "visibility", None) if p is not None else None
            pres = getattr(p, "presence", None) if p is not None else None
            if group_name == "pose":
                label = POSE_LABELS[idx]
            elif group_name in ("left_hand", "right_hand"):
                label = HAND_LABELS[idx]
            else:
                label = f"face_{idx:03d}"
            records.append({
                "frame_index": frame_index,
                "timestamp_ms": timestamp_ms,
                "group": group_name,
                "landmark_index": idx,
                "landmark_label": label,
                "returned_by_model": found,
                "x": round(x, 7) if finite else None,
                "y": round(y, 7) if finite else None,
                "z": round(z, 7) if z is not None and math.isfinite(z) else None,
                "finite_xy": bool(finite),
                "inside_frame": in_frame,
                "near_frame_border": bool(in_frame and (x <= 0.02 or x >= 0.98 or y <= 0.02 or y >= 0.98)),
                "selected_isign_manual_upper_body": bool(group_name == "pose" and 11 <= idx <= 16),
                "selected_isign_non_manual_head_pose": bool(group_name == "pose" and 0 <= idx <= 10),
                "visibility": float(vis) if vis is not None else None,
                "presence": float(pres) if pres is not None else None,
            })
    return records


def landmark_jump_metrics(current_points: Sequence, previous_points: Sequence, threshold: float) -> dict[str, Any]:
    """Frame-to-frame displacement diagnostics for matching landmark indices."""
    distances: list[float] = []
    for cur, prev in zip(current_points, previous_points):
        try:
            vals = [float(cur.x), float(cur.y), float(prev.x), float(prev.y)]
            if not all(math.isfinite(v) for v in vals):
                continue
            # Ignore points outside the image for this stability statistic.
            if not (0 <= vals[0] <= 1 and 0 <= vals[1] <= 1 and 0 <= vals[2] <= 1 and 0 <= vals[3] <= 1):
                continue
            distances.append(math.hypot(vals[0] - vals[2], vals[1] - vals[3]))
        except (AttributeError, TypeError, ValueError):
            continue
    return {
        "matched_points": len(distances),
        "jump_median": round(float(np.median(distances)), 5) if distances else None,
        "jump_p95": round(float(np.percentile(distances, 95)), 5) if distances else None,
        "jump_over_threshold_pct": safe_pct(sum(d > threshold for d in distances), len(distances)),
        "jump_max": round(max(distances), 5) if distances else None,
    }


def center_jump(current: dict, previous: dict, key: str) -> float | None:
    cx, cy = current.get(f"{key}_center_x"), current.get(f"{key}_center_y")
    px, py = previous.get(f"{key}_center_x"), previous.get(f"{key}_center_y")
    if None in (cx, cy, px, py):
        return None
    return round(math.hypot(cx - px, cy - py), 5)


def draw_connections(frame, points: Sequence, connections: Iterable[tuple[int, int]], color: tuple[int, int, int], thickness: int = 2) -> None:
    if not points:
        return
    h, w = frame.shape[:2]
    coords = []
    for p in points:
        x, y = float(p.x), float(p.y)
        coords.append((int(round(x * w)), int(round(y * h))))
    for a, b in connections:
        if a < len(coords) and b < len(coords):
            cv2.line(frame, coords[a], coords[b], color, thickness, cv2.LINE_AA)


def draw_points(frame, points: Sequence, color: tuple[int, int, int], radius: int = 2) -> None:
    if not points:
        return
    h, w = frame.shape[:2]
    _, _, in_frame, _ = point_arrays(points)
    for i, p in enumerate(points):
        x, y = int(round(float(p.x) * w)), int(round(float(p.y) * h))
        point_color = color if i < len(in_frame) and in_frame[i] else (0, 0, 255)
        cv2.circle(frame, (x, y), radius, point_color, -1, cv2.LINE_AA)


def draw_group(frame, points: Sequence, connections: Iterable[tuple[int, int]], color: tuple[int, int, int], radius: int = 3) -> None:
    draw_connections(frame, points, connections, color)
    draw_points(frame, points, color, radius)


def draw_bbox(frame, metrics: dict, prefix: str, color: tuple[int, int, int]) -> None:
    vals = [metrics.get(f"{prefix}_{k}") for k in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")]
    if any(v is None for v in vals):
        return
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = vals
    p0 = (int(x0 * w), int(y0 * h))
    p1 = (int(x1 * w), int(y1 * h))
    cv2.rectangle(frame, p0, p1, color, 1, cv2.LINE_AA)


def draw_panel(frame, lines: list[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    frame_w = frame.shape[1]
    scale = 0.34 if frame_w < 480 else (0.44 if frame_w < 900 else 0.56)
    line_h = 18 if frame_w < 480 else (22 if frame_w < 900 else 27)
    panel_w = max(120, frame_w - 16)
    max_text_width = panel_w - 20

    # Wrap long diagnostic lines so the overlay remains readable on small
    # iSign clips (many are only a few hundred pixels wide).
    wrapped: list[str] = []
    for line in lines:
        words = line.split()
        current = ""
        for word in words:
            candidate = word if not current else current + " " + word
            width_px = cv2.getTextSize(candidate, font, scale, 1)[0][0]
            if width_px <= max_text_width or not current:
                current = candidate
            else:
                wrapped.append(current)
                current = word
        if current:
            wrapped.append(current)

    panel_h = 12 + line_h * len(wrapped)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, min(frame.shape[0] - 4, 8 + panel_h)), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    y = 8 + line_h
    for line in wrapped:
        if y >= frame.shape[0] - 2:
            break
        cv2.putText(frame, line, (18, y), font, scale, (245, 245, 245), 1, cv2.LINE_AA)
        y += line_h


def as_bool_text(v: Any) -> str:
    return "YES" if bool(v) else "NO"


def build_landmark_row(points: dict[str, list], width: int, height: int, args: argparse.Namespace) -> dict[str, Any]:
    expected = {"pose": 33, "face": 478, "left_hand": 21, "right_hand": 21}
    row: dict[str, Any] = {"frame_width": width, "frame_height": height}
    for name, pts in points.items():
        row.update(group_metrics(pts, expected[name], name, args.score_threshold))
    row.update(finger_metrics(points["left_hand"], "left_hand"))
    row.update(finger_metrics(points["right_hand"], "right_hand"))

    # Stream-level measurements that mirror the landmark groups selected by
    # the iSign selector: pose 11-16 + both hands (48 total), and pose 0-10
    # + the first 468 face points (479 total). This is a comparison proxy;
    # the video may have been extracted with a different model/version.
    pose_xyz, _, pose_in, _ = point_arrays(points["pose"])
    left_xyz, _, left_in, _ = point_arrays(points["left_hand"])
    right_xyz, _, right_in, _ = point_arrays(points["right_hand"])
    face_xyz, _, face_in, _ = point_arrays(points["face"][:468])
    upper_count = int(pose_in[11:17].sum()) if len(pose_in) > 11 else 0
    head_count = int(pose_in[0:11].sum())
    left_count = int(left_in.sum())
    right_count = int(right_in.sum())
    face468_count = int(face_in.sum())
    manual_valid = upper_count + left_count + right_count
    nonmanual_valid = head_count + face468_count
    row.update({
        "isign_manual_valid_in_frame_count": manual_valid,
        "isign_manual_expected_count": 48,
        "isign_manual_in_frame_pct": safe_pct(manual_valid, 48),
        "isign_non_manual_valid_in_frame_count": nonmanual_valid,
        "isign_non_manual_expected_count": 479,
        "isign_non_manual_in_frame_pct": safe_pct(nonmanual_valid, 479),
        "isign_face468_in_frame_count": face468_count,
        "isign_face468_expected_count": 468,
        "isign_face468_in_frame_pct": safe_pct(face468_count, 468),
    })

    grid_cells, grid_pct = face_grid_coverage(points["face"])
    row["face_grid_cells_occupied_4x4"] = grid_cells
    row["face_grid_coverage_pct"] = grid_pct
    row["left_hand_face_bbox_overlap_pct"] = bbox_overlap_pct(points["left_hand"], points["face"])
    row["right_hand_face_bbox_overlap_pct"] = bbox_overlap_pct(points["right_hand"], points["face"])

    gray = cv2.cvtColor(args.current_frame, cv2.COLOR_BGR2GRAY)
    row["frame_laplacian_variance"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)
    return row


def summarize_rows(rows: list[dict[str, Any]], fps: float, width: int, height: int, stopped_early: bool) -> dict[str, Any]:
    n = len(rows)
    def mean_col(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 3) if vals else None
    def median_col(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(float(np.median(vals)), 3) if vals else None
    summary = {
        "frames_processed": n,
        "duration_processed_seconds": round(n / fps, 3) if fps > 0 else None,
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "stopped_early": stopped_early,
        "pose_detection_rate_pct": mean_col("pose_returned") if False else safe_pct(sum(bool(r["pose_returned"]) for r in rows), n),
        "face_detection_rate_pct": safe_pct(sum(bool(r["face_returned"]) for r in rows), n),
        "left_hand_detection_rate_pct": safe_pct(sum(bool(r["left_hand_returned"]) for r in rows), n),
        "right_hand_detection_rate_pct": safe_pct(sum(bool(r["right_hand_returned"]) for r in rows), n),
        "pose_mean_in_frame_points_pct": mean_col("pose_in_frame_pct"),
        "face_mean_in_frame_points_pct": mean_col("face_in_frame_pct"),
        "left_hand_mean_in_frame_points_pct": mean_col("left_hand_in_frame_pct"),
        "right_hand_mean_in_frame_points_pct": mean_col("right_hand_in_frame_pct"),
        "isign_manual_mean_in_frame_pct": mean_col("isign_manual_in_frame_pct"),
        "isign_non_manual_mean_in_frame_pct": mean_col("isign_non_manual_in_frame_pct"),
        "isign_face468_mean_in_frame_pct": mean_col("isign_face468_in_frame_pct"),
        "left_thumb_mean_in_frame_pct": mean_col("left_hand_thumb_in_frame_pct"),
        "left_index_mean_in_frame_pct": mean_col("left_hand_index_in_frame_pct"),
        "left_middle_mean_in_frame_pct": mean_col("left_hand_middle_in_frame_pct"),
        "left_ring_mean_in_frame_pct": mean_col("left_hand_ring_in_frame_pct"),
        "left_pinky_mean_in_frame_pct": mean_col("left_hand_pinky_in_frame_pct"),
        "right_thumb_mean_in_frame_pct": mean_col("right_hand_thumb_in_frame_pct"),
        "right_index_mean_in_frame_pct": mean_col("right_hand_index_in_frame_pct"),
        "right_middle_mean_in_frame_pct": mean_col("right_hand_middle_in_frame_pct"),
        "right_ring_mean_in_frame_pct": mean_col("right_hand_ring_in_frame_pct"),
        "right_pinky_mean_in_frame_pct": mean_col("right_hand_pinky_in_frame_pct"),
        "face_border_touch_rate_pct": safe_pct(sum(bool(r["face_touches_border"]) for r in rows if r.get("face_touches_border") is not None), sum(r.get("face_touches_border") is not None for r in rows)),
        "face_grid_coverage_mean_pct": mean_col("face_grid_coverage_pct"),
        "left_hand_face_bbox_overlap_mean_pct": mean_col("left_hand_face_bbox_overlap_pct"),
        "right_hand_face_bbox_overlap_mean_pct": mean_col("right_hand_face_bbox_overlap_pct"),
        "face_center_jump_p95": round(float(np.percentile([r["face_center_jump"] for r in rows if r.get("face_center_jump") is not None], 95)), 5) if any(r.get("face_center_jump") is not None for r in rows) else None,
        "left_hand_center_jump_p95": round(float(np.percentile([r["left_hand_center_jump"] for r in rows if r.get("left_hand_center_jump") is not None], 95)), 5) if any(r.get("left_hand_center_jump") is not None for r in rows) else None,
        "right_hand_center_jump_p95": round(float(np.percentile([r["right_hand_center_jump"] for r in rows if r.get("right_hand_center_jump") is not None], 95)), 5) if any(r.get("right_hand_center_jump") is not None for r in rows) else None,
        "median_frame_laplacian_variance": median_col("frame_laplacian_variance"),
        "mean_inference_ms": mean_col("inference_ms"),
    }
    return summary


def process_video(video_path: Path, output_dir: Path, model_path: Path, args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not determine video dimensions.")

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / f"{video_path.stem}_quality_annotated.mp4"
    frame_csv_path = output_dir / f"{video_path.stem}_frame_quality.csv"
    summary_csv_path = output_dir / f"{video_path.stem}_quality_summary.csv"
    summary_json_path = output_dir / f"{video_path.stem}_quality_summary.json"
    point_csv_path = output_dir / f"{video_path.stem}_landmark_points.csv"

    writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {annotated_path}")

    landmarker = None
    rows: list[dict[str, Any]] = []
    previous: dict[str, Any] = {}
    previous_points: dict[str, list] = {}
    point_csv_file = None
    point_writer = None
    frame_index = 0
    last_timestamp = -1
    stopped_early = False
    start = time.perf_counter()
    print(f"MediaPipe: {mp.__version__}")
    print(f"Python: {sys.executable}")
    print(f"Model asset: {model_path}")
    print(f"Model SHA256: {sha256_file(model_path)}")
    print(f"Video: {width}x{height}, {fps:.3f} FPS, reported frames={reported_frames}")
    print("Note: in-frame coordinates are a geometric proxy, not proof of visibility.")

    try:
        landmarker = build_landmarker(model_path, args)
        if args.save_point_details:
            point_csv_file = point_csv_path.open("w", newline="", encoding="utf-8-sig")
            point_fields = [
                "frame_index", "timestamp_ms", "group", "landmark_index", "landmark_label",
                "returned_by_model", "x", "y", "z", "finite_xy", "inside_frame",
                "near_frame_border", "selected_isign_manual_upper_body",
                "selected_isign_non_manual_head_pose", "visibility", "presence",
            ]
            point_writer = csv.DictWriter(point_csv_file, fieldnames=point_fields)
            point_writer.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = max(last_timestamp + 1, int(round(frame_index * 1000.0 / fps)))
            last_timestamp = timestamp
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            t0 = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, timestamp)
            inference_ms = (time.perf_counter() - t0) * 1000.0

            points = {
                "pose": as_points(result.pose_landmarks),
                "face": as_points(result.face_landmarks),
                "left_hand": as_points(result.left_hand_landmarks),
                "right_hand": as_points(result.right_hand_landmarks),
            }
            args.current_frame = frame
            row = build_landmark_row(points, width, height, args)
            row.update({
                "frame_index": frame_index,
                "timestamp_ms": timestamp,
                "timestamp_seconds": round(timestamp / 1000.0, 4),
                "inference_ms": round(inference_ms, 3),
            })
            for group in ("face", "left_hand", "right_hand"):
                row[f"{group}_center_jump"] = center_jump(row, previous, group)
                jump_stats = landmark_jump_metrics(points[group], previous_points.get(group, []), args.jump_threshold) if previous_points.get(group) else {
                    "matched_points": 0, "jump_median": None, "jump_p95": None,
                    "jump_over_threshold_pct": None, "jump_max": None,
                }
                for stat_name, stat_value in jump_stats.items():
                    row[f"{group}_{stat_name}"] = stat_value
            previous = row.copy()
            previous_points = {k: v[:] for k, v in points.items()}
            rows.append(row)
            if point_writer is not None:
                point_writer.writerows(make_point_records(frame_index, timestamp, points))

            draw_group(frame, points["pose"], POSE_CONNECTIONS, (70, 220, 70), 3)
            draw_group(frame, points["left_hand"], HAND_CONNECTIONS, (0, 165, 255), 4)
            draw_group(frame, points["right_hand"], HAND_CONNECTIONS, (255, 150, 20), 4)
            draw_points(frame, points["face"], (210, 100, 220), 1)
            draw_bbox(frame, row, "face", (0, 210, 255) if row["face_touches_border"] else (190, 100, 220))

            def group_line(label: str, key: str) -> str:
                return (
                    f"{label}: returned {row[f'{key}_count']}/{row[f'{key}_expected']} | "
                    f"in-frame {row[f'{key}_in_frame_count']}/{row[f'{key}_expected']}"
                )

            lines = [
                f"Frame {frame_index + 1} | {width}x{height} | inference {inference_ms:.1f} ms",
                group_line("Pose", "pose"),
                group_line("Face", "face"),
                group_line("Left hand", "left_hand"),
                group_line("Right hand", "right_hand"),
                "L fingers T/I/M/R/P: " + "/".join(str(row[f"left_hand_{f}_in_frame_count"]) for f in FINGER_GROUPS),
                "R fingers T/I/M/R/P: " + "/".join(str(row[f"right_hand_{f}_in_frame_count"]) for f in FINGER_GROUPS),
                f"Face edge risk: {row['face_touches_border']} | 4x4 grid coverage: {row['face_grid_cells_occupied_4x4']}/16",
                f"Possible hand/face bbox overlap L/R: {row['left_hand_face_bbox_overlap_pct']}/{row['right_hand_face_bbox_overlap_pct']}%",
                f"Laplacian sharpness proxy: {row['frame_laplacian_variance']} | Hand-point jumps over threshold L/R: {row.get('left_hand_jump_over_threshold_pct')}/{row.get('right_hand_jump_over_threshold_pct')}%",
                "WARNING: counts/in-frame checks do not prove anatomical visibility.",
            ]
            draw_panel(frame, lines)
            writer.write(frame)

            if not args.no_preview:
                cv2.imshow("MediaPipe Holistic - Landmark Quality Inspector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    stopped_early = True
                    break

            frame_index += 1
            if args.log_every > 0 and frame_index % args.log_every == 0:
                elapsed = time.perf_counter() - start
                print(f"Processed {frame_index} frames ({frame_index / max(elapsed, 1e-6):.2f} FPS)")
    finally:
        cap.release()
        writer.release()
        if landmarker is not None:
            landmarker.close()
        if point_csv_file is not None:
            point_csv_file.close()
        if not args.no_preview:
            cv2.destroyAllWindows()

    if not rows:
        raise RuntimeError("No video frames were processed.")

    # Stable, wide frame-level diagnostic schema.
    fields: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with frame_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = summarize_rows(rows, fps, width, height, stopped_early)
    summary["input_video"] = str(video_path)
    summary["model_asset"] = str(model_path)
    summary["model_sha256"] = sha256_file(model_path)
    summary["mediapipe_version"] = getattr(mp, "__version__", "unknown")
    summary["interpretation_note"] = (
        "Detection counts and in-frame coordinate ratios are diagnostic proxies. "
        "They do not prove that a point is visually unobstructed or anatomically correct. "
        "Review annotated frames for occlusion and partial visibility."
    )
    with summary_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nCompleted quality inspection.")
    print(f"Frames processed : {len(rows)}")
    print(f"Duration         : {len(rows) / fps:.3f} seconds")
    print(f"Annotated video  : {annotated_path}")
    print(f"Frame report     : {frame_csv_path}")
    print(f"Summary CSV      : {summary_csv_path}")
    print(f"Summary JSON     : {summary_json_path}")
    if args.save_point_details:
        print(f"Landmark points  : {point_csv_path}")
    if stopped_early:
        print("WARNING: Preview was stopped early; reports cover only processed frames.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MediaPipe 1.0.1 Holistic landmark-quality visualizer")
    parser.add_argument("video", type=Path, help="Input video path")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Holistic .task model path")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--no-preview", action="store_true", help="Do not open a preview window")
    parser.add_argument("--log-every", type=int, default=100, help="Progress print interval; 0 disables")
    parser.add_argument("--score-threshold", type=float, default=0.5, help="Threshold for optional visibility/presence scores")
    parser.add_argument("--face-detection-confidence", type=float, default=0.5)
    parser.add_argument("--face-presence-confidence", type=float, default=0.5)
    parser.add_argument("--pose-detection-confidence", type=float, default=0.5)
    parser.add_argument("--pose-presence-confidence", type=float, default=0.5)
    parser.add_argument("--hand-landmarks-confidence", type=float, default=0.5)
    parser.add_argument("--jump-threshold", type=float, default=0.12, help="Normalized XY jump threshold for stability flags; diagnostic only")
    parser.add_argument("--save-point-details", action=argparse.BooleanOptionalAction, default=True, help="Write one row per landmark per frame (default: enabled)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for name in (
        "score_threshold", "face_detection_confidence", "face_presence_confidence",
        "pose_detection_confidence", "pose_presence_confidence", "hand_landmarks_confidence",
    ):
        if not 0.0 <= getattr(args, name) <= 1.0:
            print(f"ERROR: --{name.replace('_', '-')} must be between 0 and 1", file=sys.stderr)
            return 2
    try:
        video = args.video.resolve()
        model = ensure_model(args.model.resolve())
        output_dir = args.output_dir.resolve() if args.output_dir else video.parent / f"{video.stem}_quality_review"
        process_video(video, output_dir, model, args)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
