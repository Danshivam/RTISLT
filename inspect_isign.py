import pandas as pd
import numpy as np
from pose_format import Pose

manifest_path = r"D:\ISLR_DATA\iSign\metadata\isign_translation_manifest.csv"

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


pose_path = r"D:\ISLR_DATA\iSign\iSign-poses_v1.1\iSign-poses_v1.1\ovYYEWMtW9M--101.pose"

with open(pose_path, "rb") as f:
    pose = Pose.read(f.read())

data = pose.body.data
confidence = pose.body.confidence

print("Coordinate statistics")
print("Minimum:", np.min(data))
print("Maximum:", np.max(data))
print("Mean:", np.mean(data))
print("Standard deviation:", np.std(data))

print("\nConfidence statistics")
print("Minimum:", np.min(confidence))
print("Maximum:", np.max(confidence))
print("Mean:", np.mean(confidence))
print("Median:", np.median(confidence))

print("\nConfidence distribution")
for threshold in [0.25, 0.50, 0.75, 0.90]:
    percentage = np.mean(confidence < threshold) * 100
    print(f"Below {threshold}: {percentage:.2f}%")