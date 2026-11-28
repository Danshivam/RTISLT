import pandas as pd
import numpy as np
from pose_format import Pose

MANIFEST = (
    r"D:\ISLR_DATA\iSign\metadata"
    r"\isign_translation_manifest.csv"
)

df = pd.read_csv(MANIFEST)

sample_uids = [
    "n0NK56rfbZU--0",
    "tbhXjoH9sDw--0",
    "24UL6rotiL0--0"
]

components = {
    "Upper body": (0, 23),
    "Face": (33, 501),
    "Left hand": (501, 522),
    "Right hand": (522, 543)
}

for uid in sample_uids:

    row = df.loc[df["uid"] == uid].iloc[0]

    with open(row["pose_path"], "rb") as f:
        pose = Pose.read(f.read())

    data = pose.body.data[:, 0, :, :]
    confidence = pose.body.confidence[:, 0, :]

    width = pose.header.dimensions.width
    height = pose.header.dimensions.height

    print("\n" + "=" * 60)
    print("UID:", uid)
    print("Split:", row["split"])
    print("Dimensions:", width, "x", height)

    for name, (start, end) in components.items():

        values = data[:, start:end, :]
        conf = confidence[:, start:end]

        # Masked coordinates, independently of confidence
        coordinate_mask = np.ma.getmaskarray(values).any(axis=2)

        # Confidence-based reliability
        low_confidence = conf < 0.5

        print(f"\n{name}")

        print(
            "Masked landmarks:",
            f"{coordinate_mask.mean() * 100:.2f}%"
        )

        print(
            "Low-confidence landmarks:",
            f"{low_confidence.mean() * 100:.2f}%"
        )

        print(
            "Both masked and low-confidence:",
            f"{np.mean(coordinate_mask & low_confidence) * 100:.2f}%"
        )

        print(
            "Masked but high-confidence:",
            f"{np.mean(coordinate_mask & ~low_confidence) * 100:.2f}%"
        )

        # Examine each coordinate axis
        for axis, index in zip(["X", "Y", "Z"], range(3)):

            v = values[:, :, index]
            valid = np.ma.compressed(v)
            valid = valid[np.isfinite(valid)].copy()

            if len(valid) == 0:
                continue

            if axis == "X":
                valid = valid / width
            elif axis == "Y":
                valid = valid / height

            print(
                f"{axis}: "
                f"p1={np.percentile(valid, 1):.4f}, "
                f"median={np.median(valid):.4f}, "
                f"p99={np.percentile(valid, 99):.4f}"
            )