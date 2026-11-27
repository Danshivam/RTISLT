import pandas as pd
import numpy as np
from pose_format import Pose

MANIFEST = (
    r"D:\ISLR_DATA\iSign\metadata"
    r"\isign_translation_manifest.csv"
)

df = pd.read_csv(MANIFEST)

components = {
    "Upper body": (0, 23),
    "Face": (33, 501),
    "Left hand": (501, 522),
    "Right hand": (522, 543)
}

axes = {
    "X": 0,
    "Y": 1
}

for split in ["train", "validation", "test"]:

    samples = (
        df[df["split"] == split]
        .drop_duplicates("video_id")
        .sample(n=20, random_state=42)
    )

    print("\n" + "=" * 60)
    print("SPLIT:", split.upper())
    print("=" * 60)

    for name, (start, end) in components.items():

        outliers = []

        for _, row in samples.iterrows():

            with open(row["pose_path"], "rb") as f:
                pose = Pose.read(f.read())

            data = pose.body.data[:, 0, start:end, :]

            dimensions = pose.header.dimensions

            for axis, coordinate_index in axes.items():

                values = data[:, :, coordinate_index]

                normalized = values / (
                    dimensions.width if axis == "X"
                    else dimensions.height
                )

                for frame, landmark in zip(
                    *np.where(
                        (np.ma.filled(normalized, 0) < -0.2)
                        | (np.ma.filled(normalized, 0) > 1.2)
                    )
                ):

                    if np.ma.getmaskarray(normalized)[frame, landmark]:
                        continue

                    outliers.append({
                        "uid": row["uid"],
                        "axis": axis,
                        "frame": int(frame),
                        "landmark": int(start + landmark),
                        "value": float(normalized[frame, landmark])
                    })

        print(f"\n{name}: {len(outliers)} outliers")

        for item in sorted(
            outliers,
            key=lambda x: abs(x["value"]),
            reverse=True
        )[:5]:
            print(item)