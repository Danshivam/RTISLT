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

axes = ["X", "Y", "Z"]

for split in ["train", "validation", "test"]:

    samples = (
        df[df["split"] == split]
        .drop_duplicates("video_id")
        .sample(n=20, random_state=42)
    )

    print("\n" + "=" * 65)
    print("SPLIT:", split.upper())
    print("=" * 65)

    for name, (start, end) in components.items():

        values_by_axis = {axis: [] for axis in axes}
        mask_rates = []
        confidence_rates = []
        mismatch_rates = []

        for _, row in samples.iterrows():

            with open(row["pose_path"], "rb") as f:
                pose = Pose.read(f.read())

            data = pose.body.data[:, 0, start:end, :]
            conf = pose.body.confidence[:, 0, start:end]

            width = pose.header.dimensions.width
            height = pose.header.dimensions.height

            # Compare coordinate masks and confidence
            coord_mask = np.ma.getmaskarray(data).any(axis=2)
            low_conf = conf < 0.5

            mask_rates.append(coord_mask.mean() * 100)
            confidence_rates.append(low_conf.mean() * 100)

            mismatch_rates.append(
                np.mean(coord_mask != low_conf) * 100
            )

            # Normalize X and Y; retain raw Z for analysis
            for i, axis in enumerate(axes):

                v = data[:, :, i]
                valid = np.ma.compressed(v)

                valid = valid[np.isfinite(valid)].copy()

                if axis == "X":
                    valid /= width
                elif axis == "Y":
                    valid /= height

                values_by_axis[axis].append(valid)

        print(f"\n{name}")

        for axis in axes:

            all_values = np.concatenate(
                values_by_axis[axis]
            )

            print(
                f"{axis}: "
                f"p1={np.percentile(all_values, 1):.4f}, "
                f"median={np.median(all_values):.4f}, "
                f"p99={np.percentile(all_values, 99):.4f}"
            )

        print(
            "Masked coordinates:",
            f"{np.mean(mask_rates):.2f}%"
        )

        print(
            "Low confidence:",
            f"{np.mean(confidence_rates):.2f}%"
        )

        print(
            "Mask-confidence mismatch:",
            f"{np.mean(mismatch_rates):.2f}%"
        )