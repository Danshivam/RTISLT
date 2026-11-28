import numpy as np
from pose_format import Pose

pose_path = (
    r"D:\ISLR_DATA\iSign\iSign-poses_v1.1"
    r"\iSign-poses_v1.1\ovYYEWMtW9M--101.pose"
)

# Load pose
with open(pose_path, "rb") as f:
    pose = Pose.read(f.read())

data = pose.body.data[:, 0, :, :]
confidence = pose.body.confidence[:, 0, :]

# Reshape coordinates into rows of X, Y, Z
coordinates = data.reshape(-1, 3)

print("Coordinate shape:", coordinates.shape)

# Examine each coordinate axis independently
for i, axis in enumerate(["X", "Y", "Z"]):
    values = coordinates[:, i]

    print(f"\n{axis} Coordinate Statistics")
    print("Minimum:", values.min())
    print("Maximum:", values.max())
    print("Mean:", values.mean())
    print("Standard deviation:", values.std())

# Examine confidence distribution
print("\nConfidence Distribution")

unique_values, counts = np.unique(
    confidence, return_counts=True
)

print("Number of unique confidence values:", len(unique_values))

for value, count in zip(unique_values[:20], counts[:20]):
    print(f"Confidence {value:.4f}: {count} observations")

print("\nConfidence threshold counts")

for threshold in [0.25, 0.50, 0.75, 0.90]:
    count = np.sum(confidence < threshold)
    print(f"Below {threshold}: {count}")