import pandas as pd
import numpy as np
from pose_format import Pose

manifest_path = r"E:\ISLR_DATA\iSign\metadata\isign_translation_manifest.csv"

df = pd.read_csv(manifest_path)
row = df.sample(1, random_state=42).iloc[0]

with open(row["pose_path"], "rb") as f:
    pose = Pose.read(f.read())

confidence = pose.body.confidence

print("UID:", row["uid"])
print("Confidence shape:", confidence.shape)

print("\nConfidence statistics:")
print("Minimum:", np.min(confidence))
print("Maximum:", np.max(confidence))
print("Mean:", np.mean(confidence))
print("Median:", np.median(confidence))

print("\nConfidence distribution:")
print("Below 0.25:", np.mean(confidence < 0.25) * 100, "%")
print("Below 0.50:", np.mean(confidence < 0.50) * 100, "%")
print("Above or equal to 0.50:", np.mean(confidence >= 0.50) * 100, "%")