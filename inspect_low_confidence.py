import numpy as np
from pose_format import Pose

pose_path = (
    r"D:\ISLR_DATA\iSign\iSign-poses_v1.1"
    r"\iSign-poses_v1.1\ovYYEWMtW9M--101.pose"
)

with open(pose_path, "rb") as f:
    pose = Pose.read(f.read())

confidence = pose.body.confidence[:, 0, :]

components = {
    "Body pose": (0, 33),
    "Face": (33, 501),
    "Left hand": (501, 522),
    "Right hand": (522, 543),
    "World pose": (543, 576),
}

for name, (start, end) in components.items():

    component = confidence[:, start:end]

    # Fraction of frames with low confidence per landmark
    per_landmark = np.mean(component < 0.5, axis=0)

    # Fraction of landmarks with low confidence per frame
    per_frame = np.mean(component < 0.5, axis=1)

    print(f"\n{'=' * 40}")
    print(name)
    print(f"{'=' * 40}")

    print(
        "Frames containing at least one low-confidence landmark:",
        np.sum(np.any(component < 0.5, axis=1))
    )

    print(
        "Maximum low-confidence landmarks in one frame:",
        np.max(np.sum(component < 0.5, axis=1))
    )

    worst = np.argsort(per_landmark)[::-1][:5]

    print("\nFive least reliable landmark positions:")

    for index in worst:
        print(
            f"Landmark index {start + index}: "
            f"{per_landmark[index] * 100:.2f}% low confidence"
        )