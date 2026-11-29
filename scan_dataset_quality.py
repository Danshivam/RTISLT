
from pathlib import Path

import numpy as np
import pandas as pd
from pose_format import Pose

from msrc.preprocessing.landmark_selector import select_landmarks


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MANIFEST_PATH = Path(
    r"D:\ISLR_DATA\iSign\metadata\isign_translation_manifest.csv"
)

OUTPUT_DIR = Path(
    r"D:\ISLR_DATA\iSign\metadata\quality_control"
)

THRESHOLD = 80.0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

df = pd.read_csv(MANIFEST_PATH)

print("iSign DATASET QUALITY SCAN")
print("=" * 60)
print("Manifest samples:", len(df))
print("Missing landmark threshold:", THRESHOLD, "%")


flagged_samples = []
errors = []

# --------------------------------------------------
# INSPECT EVERY POSE FILE
# --------------------------------------------------

for index, row in df.iterrows():

    uid = row["uid"]
    pose_path = Path(row["pose_path"])

    try:
        # Load pose file
        with open(pose_path, "rb") as f:
            pose = Pose.read(f.read())

        # Extract manual and non-manual streams
        selected = select_landmarks(pose)

        # Calculate missing observation percentages
        manual_missing = (
            np.asarray(selected.manual_coordinate_mask)
            .mean() * 100
        )

        non_manual_missing = (
            np.asarray(selected.non_manual_coordinate_mask)
            .mean() * 100
        )

        # Flag if either stream crosses threshold
        if (
            manual_missing >= THRESHOLD
            or non_manual_missing >= THRESHOLD
        ):

            reasons = []

            if manual_missing >= THRESHOLD:
                reasons.append("MANUAL")

            if non_manual_missing >= THRESHOLD:
                reasons.append("NON_MANUAL")

            flagged_samples.append({
                "uid": uid,
                "video_id": row["video_id"],
                "segment_index": row["segment_index"],
                "split": row["split"],
                "text": row["text"],
                "pose_path": str(pose_path),
                "frames": selected.num_frames,
                "manual_missing_pct": round(
                    float(manual_missing), 2
                ),
                "non_manual_missing_pct": round(
                    float(non_manual_missing), 2
                ),
                "flagged_stream": "+".join(reasons)
            })

    except Exception as e:

        errors.append({
            "uid": uid,
            "pose_path": str(pose_path),
            "error": str(e)
        })

    # Progress update
    if (index + 1) % 500 == 0:
        print(
            f"Processed {index + 1:,}/{len(df):,} "
            f"| Flagged: {len(flagged_samples):,} "
            f"| Errors: {len(errors):,}"
        )


# --------------------------------------------------
# SAVE FLAGGED SAMPLES
# --------------------------------------------------

flagged_df = pd.DataFrame(flagged_samples)

flagged_path = OUTPUT_DIR / "flagged_pose_samples_80pct.csv"

flagged_df.to_csv(flagged_path, index=False)


# --------------------------------------------------
# AGGREGATE BY SOURCE VIDEO
# --------------------------------------------------

if not flagged_df.empty:

    video_summary = (
        flagged_df
        .groupby("video_id")
        .agg(
            flagged_segments=("uid", "count"),
            max_manual_missing=("manual_missing_pct", "max"),
            max_non_manual_missing=("non_manual_missing_pct", "max"),
            affected_splits=("split", lambda x: ", ".join(sorted(set(x))))
        )
        .reset_index()
        .sort_values(
            "flagged_segments",
            ascending=False
        )
    )

else:
    video_summary = pd.DataFrame(
        columns=[
            "video_id",
            "flagged_segments",
            "max_manual_missing",
            "max_non_manual_missing",
            "affected_splits"
        ]
    )

video_path = OUTPUT_DIR / "flagged_source_videos_80pct.csv"

video_summary.to_csv(video_path, index=False)


# --------------------------------------------------
# SAVE ERRORS
# --------------------------------------------------

errors_df = pd.DataFrame(errors)

error_path = OUTPUT_DIR / "pose_scan_errors.csv"

errors_df.to_csv(error_path, index=False)


# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 60)
print("SCAN COMPLETED")
print("=" * 60)

print("Total manifest samples:", len(df))
print("Flagged pose samples:", len(flagged_df))
print("Unique flagged source videos:", len(video_summary))
print("Pose loading/processing errors:", len(errors_df))

if not flagged_df.empty:

    print("\nFlagged stream breakdown:")
    print(flagged_df["flagged_stream"].value_counts().to_string())

    print("\nTop 10 flagged source videos:")
    print(video_summary.head(10).to_string(index=False))

print("\nReports saved:")
print(flagged_path)
print(video_path)
print(error_path)
