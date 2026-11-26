import pandas as pd
import numpy as np
from pose_format import Pose

MANIFEST = (
    r"D:\ISLR_DATA\iSign\metadata"
    r"\isign_translation_manifest.csv"
)

df = pd.read_csv(MANIFEST)

components = {
    "Body pose": (0, 33),
    "Face": (33, 501),
    "Left hand": (501, 522),
    "Right hand": (522, 543),
    "World pose": (543, 576)
}

for split in ["train", "validation", "test"]:

    subset = (
        df[df["split"] == split]
        .drop_duplicates("video_id")
        .sample(n=5, random_state=42)
    )

    print(f"\n{'=' * 55}")
    print("SPLIT:", split.upper())
    print("=" * 55)

    for _, row in subset.iterrows():

        with open(row["pose_path"], "rb") as f:
            pose = Pose.read(f.read())

        data = pose.body.data[:, 0, :, :]

        print("\nUID:", row["uid"])
        print("Header dimensions:", pose.header.dimensions)

        for name, (start, end) in components.items():

            print(f"\n{name}")

            for axis, i in zip(["X", "Y", "Z"], range(3)):

                # Preserve the MaskedArray
                v = data[:, start:end, i]

                # Identify masked observations
                mask = np.ma.getmaskarray(v)

                masked_percentage = mask.mean() * 100

                # Extract only unmasked values
                valid = np.ma.compressed(v)

                # Remove any remaining NaN or infinity
                valid = valid[np.isfinite(valid)]

                if len(valid) == 0:
                    print(f"{axis}: No valid coordinates")
                    continue

                # Make a writable copy for NumPy operations
                valid = valid.copy()

                print(
                    f"{axis}: "
                    f"min={valid.min():.2f}, "
                    f"p1={np.percentile(valid, 1):.2f}, "
                    f"median={np.median(valid):.2f}, "
                    f"p99={np.percentile(valid, 99):.2f}, "
                    f"max={valid.max():.2f}, "
                    f"masked={masked_percentage:.2f}%"
                )