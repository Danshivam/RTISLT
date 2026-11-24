import pandas as pd
import numpy as np
from pose_format import Pose

MANIFEST = (
    r"D:\ISLR_DATA\iSign\metadata"
    r"\isign_translation_manifest.csv"
)

df = pd.read_csv(MANIFEST)

# Select one segment from each of 100 different source videos
samples = (
    df.drop_duplicates("video_id")
      .sample(n=100, random_state=42)
      .reset_index(drop=True)
)

# Store confidence observations for every body landmark
body_confidence = [[] for _ in range(33)]

world_confidence_matches = 0
successful_files = 0

for _, row in samples.iterrows():

    try:
        with open(row["pose_path"], "rb") as f:
            pose = Pose.read(f.read())

        confidence = pose.body.confidence[:, 0, :]

        body = confidence[:, 0:33]
        world = confidence[:, 543:576]

        if np.array_equal(body, world):
            world_confidence_matches += 1

        for i in range(33):
            body_confidence[i].append(body[:, i])

        successful_files += 1

    except Exception as e:
        print("Failed:", row["uid"], e)

print("\nSUCCESSFUL FILES:", successful_files)

print("\nBODY LANDMARK CONFIDENCE ACROSS DATASET")
print("=" * 75)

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

for i, observations in enumerate(body_confidence):

    values = np.concatenate(observations)

    mean_conf = values.mean()
    low_percentage = np.mean(values < 0.5) * 100

    print(
        f"{i:2} | {names[i]:20} | "
        f"Mean: {mean_conf:.3f} | "
        f"Below 0.5: {low_percentage:.2f}%"
    )

print("\nBODY/WORLD CONFIDENCE MATCHES:",
      world_confidence_matches, "/", successful_files)