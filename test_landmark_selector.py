"""Small smoke test for the iSign landmark selector.

Run this from the ISLR project root after placing landmark_selector.py at:
    src/preprocessing/landmark_selector.py
"""

import numpy as np
from pose_format import Pose

from msrc.preprocessing.landmark_selector import select_landmarks

POSE_PATH = (
    r"D:\ISLR_DATA\iSign\iSign-poses_v1.1"
    r"\iSign-poses_v1.1\ovYYEWMtW9M--101.pose"
)


def report_stream(name, data, confidence, coordinate_mask, confidence_mask):
    print(f"\n{name}")
    print("Coordinate shape:", data.shape)
    print("Confidence shape:", confidence.shape)
    print("Masked landmark observations:", f"{coordinate_mask.mean() * 100:.2f}%")

    valid_confidence = np.ma.compressed(confidence)
    if valid_confidence.size:
        print("Mean confidence:", f"{valid_confidence.mean():.4f}")
        print(
            "Confidence below 0.5:",
            f"{np.mean(valid_confidence < 0.5) * 100:.2f}%",
        )
    else:
        print("Mean confidence: unavailable (all confidence values masked)")

    print("Masked confidence observations:", f"{confidence_mask.mean() * 100:.2f}%")


if __name__ == "__main__":
    with open(POSE_PATH, "rb") as pose_file:
        pose = Pose.read(pose_file.read())

    selected = select_landmarks(pose)

    print("LANDMARK SELECTOR TEST")
    print("======================")
    print("Frames:", selected.num_frames)
    print("Manual landmark count:", len(selected.manual_indices))
    print("Non-manual landmark count:", len(selected.non_manual_indices))
    print("Total selected landmarks:", len(selected.manual_indices) + len(selected.non_manual_indices))

    report_stream(
        "MANUAL STREAM",
        selected.manual_data,
        selected.manual_confidence,
        selected.manual_coordinate_mask,
        selected.manual_confidence_mask,
    )

    report_stream(
        "NON-MANUAL STREAM",
        selected.non_manual_data,
        selected.non_manual_confidence,
        selected.non_manual_coordinate_mask,
        selected.non_manual_confidence_mask,
    )

    print("\nFirst 10 manual labels:")
    print(selected.manual_labels[:10])

    print("\nFirst 10 non-manual labels:")
    print(selected.non_manual_labels[:10])

    print("\nSelector test completed successfully.")
