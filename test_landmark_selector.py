import pandas as pd
import numpy as np

from pose_format import Pose
from msrc.preprocessing.landmark_selector import select_landmarks

MANIFEST = (
    r"D:\ISLR_DATA\iSign\metadata"
    r"\isign_translation_manifest.csv"
)

TEST_UIDS = [
    "exqm_484F14--105",
    "EUwbNKeZKvY--13",
    "_1tafiQHMEs--0",
    "-JX1mDhfPeo--0",
]

df = pd.read_csv(MANIFEST)

for uid in TEST_UIDS:

    print("\n" + "=" * 60)
    print("TEST UID:", uid)
    print("=" * 60)

    row = df.loc[df["uid"] == uid]

    if row.empty:
        print("UID not found!")
        continue

    pose_path = row.iloc[0]["pose_path"]

    with open(pose_path, "rb") as f:
        pose = Pose.read(f.read())

    selected = select_landmarks(pose)

    print("Frames:", selected.num_frames)

    for name, data, confidence, coord_mask in [
        (
            "Manual",
            selected.manual_data,
            selected.manual_confidence,
            selected.manual_coordinate_mask
        ),
        (
            "Non-manual",
            selected.non_manual_data,
            selected.non_manual_confidence,
            selected.non_manual_coordinate_mask
        )
    ]:

        conf = np.asarray(
            np.ma.filled(confidence, np.nan)
        )

        conf_valid = (
            ~np.ma.getmaskarray(confidence)
            & np.isfinite(conf)
        )

        low_conf = (
            conf_valid & (conf < 0.5)
        )

        low_conf_with_valid_coordinates = (
            low_conf & ~coord_mask
        )

        print(f"\n{name} stream")
        print("Coordinate shape:", data.shape)
        print(
            "Masked coordinates:",
            f"{coord_mask.mean() * 100:.2f}%"
        )
        print(
            "Low-confidence observations:",
            f"{low_conf.mean() * 100:.2f}%"
        )
        print(
            "Low confidence with available coordinates:",
            f"{low_conf_with_valid_coordinates.mean() * 100:.2f}%"
        )
        print(
            "Mean confidence:",
            f"{conf[conf_valid].mean():.4f}"
            if conf_valid.any() else "Unavailable"
        )

    assert selected.manual_data.shape[1:] == (48, 3)
    assert selected.non_manual_data.shape[1:] == (479, 3)

    print("\nPASS: Correct feature dimensions")

print("\nAll available selector tests completed.")