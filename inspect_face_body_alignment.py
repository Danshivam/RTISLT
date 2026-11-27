import numpy as np
from pose_format import Pose

pose_path = (
    r"D:\ISLR_DATA\iSign\iSign-poses_v1.1"
    r"\iSign-poses_v1.1\-JX1mDhfPeo--0.pose"
)

with open(pose_path, "rb") as f:
    pose = Pose.read(f.read())

data = pose.body.data[:, 0, :, :]
confidence = pose.body.confidence[:, 0, :]

width = pose.header.dimensions.width
height = pose.header.dimensions.height

body_names = pose.header.components[0].points

for frame in range(455, 459):

    print("\n" + "=" * 55)
    print("FRAME:", frame)
    print("=" * 55)

    # Coarse head landmarks
    print("\nBODY HEAD LANDMARKS")

    for i in range(11):

        coords = data[frame, i, :]
        mask = np.ma.getmaskarray(coords).any()

        if mask:
            print(body_names[i], "MASKED")
            continue

        values = np.ma.filled(coords, np.nan)

        print(
            body_names[i],
            "X:", round(values[0] / width, 3),
            "Y:", round(values[1] / height, 3),
            "Confidence:", round(float(confidence[frame, i]), 3)
        )

    # Detailed facial landmarks
    face = data[frame, 33:501, :]
    face_conf = confidence[frame, 33:501]

    face_mask = np.ma.getmaskarray(face).any(axis=1)

    face_values = np.asarray(
        np.ma.filled(face, np.nan)
    )

    valid = (
        ~face_mask
        & np.isfinite(face_values).all(axis=1)
    )

    print("\nFACE LANDMARK SUMMARY")
    print("Valid landmarks:", valid.sum(), "/ 468")

    if valid.any():

        x = face_values[valid, 0] / width
        y = face_values[valid, 1] / height

        print("X range:", x.min(), "to", x.max())
        print("Y range:", y.min(), "to", y.max())

        print("X median:", np.median(x))
        print("Y median:", np.median(y))

        print("Confidence mean:", face_conf.mean())

        print(
            "Landmarks outside image:",
            np.sum(
                (x < 0) | (x > 1) |
                (y < 0) | (y > 1)
            )
        )