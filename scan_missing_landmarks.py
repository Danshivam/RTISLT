"""Scan every iSign pose segment and report missing-landmark percentages.

Outputs:
  1. all_source_videos_missing_landmarks.csv
     One row per source video_id, aggregated across all its segments.
  2. all_segments_missing_landmarks.csv
     One row per manifest segment (UID).
  3. pose_scan_errors.csv
     Pose files that were missing or could not be decoded/processed.

Run this script from anywhere; update the paths below if your folders differ.
"""

from __future__ import annotations

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from pose_format import Pose


# ---------------------------------------------------------------------------
# PATHS — edit these only if your iSign folders are in different locations.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(r"D:\ISLR_DATA\iSign")
MANIFEST_PATH = DATA_ROOT / "metadata" / "isign_translation_manifest.csv"
POSE_ROOT = DATA_ROOT / "iSign-poses_v1.1" / "iSign-poses_v1.1"
OUTPUT_DIR = DATA_ROOT / "metadata" / "quality_control"

# The selector's coordinate masks are treated as True = missing/masked.
# If your landmark_selector.py defines True = valid/present, change this to False.
MASK_TRUE_MEANS_MISSING = True

# Print progress after this many manifest rows.
PROGRESS_EVERY = 500

# Make the project's src/ package importable even when running this script
# from a different working directory.
sys.path.insert(0, str(PROJECT_ROOT))
from msrc.preprocessing.landmark_selector import select_landmarks  # noqa: E402


def resolve_pose_path(raw_path: object) -> Path:
    """Resolve a manifest pose_path whether it is absolute or relative."""
    if pd.isna(raw_path) or not str(raw_path).strip():
        raise FileNotFoundError("Empty pose_path in manifest")

    path = Path(str(raw_path).strip())
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [
            DATA_ROOT / path,
            POSE_ROOT / path,
            POSE_ROOT / path.name,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    tried = " | ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Pose file not found. Tried: {tried}")


def count_missing(mask: object) -> tuple[int, int]:
    """Return (missing observations, total observations) from a T x L mask."""
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.ndim != 2:
        raise ValueError(
            f"Expected a 2-D frame-by-landmark mask; got shape {mask_array.shape}"
        )

    if MASK_TRUE_MEANS_MISSING:
        missing = int(np.count_nonzero(mask_array))
    else:
        missing = int(mask_array.size - np.count_nonzero(mask_array))

    return missing, int(mask_array.size)


def percentage(missing: int, total: int) -> float:
    """Calculate a percentage; return NaN when no observations were processed."""
    if total == 0:
        return float("nan")
    return round((missing / total) * 100.0, 2)


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {"uid", "video_id", "pose_path", "split"}
    missing_columns = required_columns - set(manifest.columns)
    if missing_columns:
        raise ValueError(f"Manifest is missing columns: {sorted(missing_columns)}")

    # One accumulator per source video. Percentages are calculated from total
    # missing observations / total observations, not by averaging segment %s.
    video_stats = {}
    for video_id, group in manifest.groupby("video_id", dropna=False):
        key = str(video_id)
        video_stats[key] = {
            "video_id": key,
            "split_values": sorted({str(x) for x in group["split"].dropna()}),
            "segments_in_manifest": int(len(group)),
            "segments_scanned": 0,
            "segments_failed": 0,
            "total_frames": 0,
            "manual_missing": 0,
            "manual_total": 0,
            "non_manual_missing": 0,
            "non_manual_total": 0,
        }

    segment_rows = []
    error_rows = []
    total_rows = len(manifest)

    for row_number, row in enumerate(manifest.itertuples(index=False), start=1):
        uid = str(getattr(row, "uid"))
        video_id = str(getattr(row, "video_id"))
        raw_pose_path = getattr(row, "pose_path")
        split = str(getattr(row, "split"))

        stats = video_stats[video_id]

        try:
            pose_path = resolve_pose_path(raw_pose_path)
            pose = Pose.read(pose_path.read_bytes())
            selected = select_landmarks(pose)

            manual_missing, manual_total = count_missing(
                selected.manual_coordinate_mask
            )
            non_manual_missing, non_manual_total = count_missing(
                selected.non_manual_coordinate_mask
            )

            frames = int(selected.num_frames)
            manual_pct = percentage(manual_missing, manual_total)
            non_manual_pct = percentage(non_manual_missing, non_manual_total)
            overall_pct = percentage(
                manual_missing + non_manual_missing,
                manual_total + non_manual_total,
            )

            segment_rows.append({
                "uid": uid,
                "video_id": video_id,
                "split": split,
                "frames": frames,
                "manual_missing_pct": manual_pct,
                "non_manual_missing_pct": non_manual_pct,
                "overall_missing_pct": overall_pct,
                "manual_missing_observations": manual_missing,
                "manual_total_observations": manual_total,
                "non_manual_missing_observations": non_manual_missing,
                "non_manual_total_observations": non_manual_total,
            })

            stats["segments_scanned"] += 1
            stats["total_frames"] += frames
            stats["manual_missing"] += manual_missing
            stats["manual_total"] += manual_total
            stats["non_manual_missing"] += non_manual_missing
            stats["non_manual_total"] += non_manual_total

        except Exception as exc:
            stats["segments_failed"] += 1
            error_rows.append({
                "uid": uid,
                "video_id": video_id,
                "split": split,
                "pose_path": str(raw_pose_path),
                "error": f"{type(exc).__name__}: {exc}",
            })

        if row_number % PROGRESS_EVERY == 0 or row_number == total_rows:
            print(f"Processed {row_number:,}/{total_rows:,} manifest rows...")

    # Build one output row for every source video in the manifest. If all of a
    # video's segments failed, its percentages stay blank (NaN), not 0%.
    source_video_rows = []
    for stats in video_stats.values():
        manual_missing = stats["manual_missing"]
        manual_total = stats["manual_total"]
        non_manual_missing = stats["non_manual_missing"]
        non_manual_total = stats["non_manual_total"]

        source_video_rows.append({
            "video_id": stats["video_id"],
            "split": ";".join(stats["split_values"]),
            "segments_in_manifest": stats["segments_in_manifest"],
            "segments_scanned": stats["segments_scanned"],
            "segments_failed": stats["segments_failed"],
            "total_frames": stats["total_frames"],
            "manual_missing_pct": percentage(manual_missing, manual_total),
            "non_manual_missing_pct": percentage(
                non_manual_missing, non_manual_total
            ),
            "overall_missing_pct": percentage(
                manual_missing + non_manual_missing,
                manual_total + non_manual_total,
            ),
            "manual_missing_observations": manual_missing,
            "manual_total_observations": manual_total,
            "non_manual_missing_observations": non_manual_missing,
            "non_manual_total_observations": non_manual_total,
        })

    source_video_df = pd.DataFrame(source_video_rows)
    segment_df = pd.DataFrame(segment_rows)
    error_df = pd.DataFrame(error_rows)

    # Sort worst overall missing-landmark percentage to the top.
    source_video_df = source_video_df.sort_values(
        "overall_missing_pct", ascending=False, na_position="last"
    )
    if not segment_df.empty:
        segment_df = segment_df.sort_values(
            "overall_missing_pct", ascending=False, na_position="last"
        )

    source_video_path = OUTPUT_DIR / "all_source_videos_missing_landmarks.csv"
    segment_path = OUTPUT_DIR / "all_segments_missing_landmarks.csv"
    error_path = OUTPUT_DIR / "pose_scan_errors.csv"

    source_video_df.to_csv(source_video_path, index=False)
    segment_df.to_csv(segment_path, index=False)
    error_df.to_csv(error_path, index=False)

    print("\nScan complete.")
    print(f"Source videos in manifest: {len(source_video_df):,}")
    print(f"Segments processed: {len(segment_df):,}")
    print(f"Segments with errors: {len(error_df):,}")
    print(f"\nSource-video report: {source_video_path}")
    print(f"Per-segment report:  {segment_path}")
    print(f"Error report:        {error_path}")


if __name__ == "__main__":
    main()
