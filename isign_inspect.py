import pandas as pd
import numpy as np
from pose_format import Pose

manifest_path = r"E:\ISLR_DATA\iSign\metadata\isign_translation_manifest.csv"

df = pd.read_csv(manifest_path)

# Select samples from different source videos
samples = df.sample(5, random_state=42)

for _, row in samples.iterrows():
    with open(row["pose_path"], "rb") as f:
        pose = Pose.read(f.read())

    data = pose.body.data
    confidence = pose.body.confidence

    print("\nUID:", row["uid"])
    print("Text:", row["text"])
    print("Pose shape:", data.shape)
    print("Confidence shape:", confidence.shape)
    print("Data type:", data.dtype)
    print("NaN values:", np.isnan(data).sum())
    print("Infinite values:", np.isinf(data).sum())