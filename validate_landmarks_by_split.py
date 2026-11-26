import pandas as pd
import numpy as np
from pose_format import Pose

MANIFEST = (
    r"D:\ISLR_DATA\iSign\metadata"
    r"\isign_translation_manifest.csv"
)

df = pd.read_csv(MANIFEST)

names = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE",
    "LEFT_EYE_OUTER", "RIGHT_EYE_INNER",
    "RIGHT_EYE", "RIGHT_EYE_OUTER",
    "LEFT_EAR", "RIGHT_EAR",
    "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX",
    "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE",
    "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"
]

for split in ["train", "validation", "test"]:

    print(f"\n{'=' * 55}")
    print(f"SPLIT: {split.upper()}")
    print("=" * 55)

    # Sample 50 different source videos
    subset = (
        df[df["split"] == split]
        .drop_duplicates("video_id")
    )

    samples = subset.sample(
        n=min(50, len(subset)),
        random_state=42
    )

    observations = [[] for _ in range(33)]

    for _, row in samples.iterrows():

        with open(row["pose_path"], "rb") as f:
            pose = Pose.read(f.read())

        confidence = pose.body.confidence[:, 0, 0:33]

        for i in range(33):
            observations[i].append(confidence[:, i])

    print("Videos inspected:", len(samples))

    print("\nLandmark confidence summary")

    for i in range(33):

        values = np.concatenate(observations[i])

        mean = values.mean()
        low = np.mean(values < 0.5) * 100

        print(
            f"{i:2} | {names[i]:20} | "
            f"Mean: {mean:.3f} | "
            f"Below 0.5: {low:.2f}%"
        )