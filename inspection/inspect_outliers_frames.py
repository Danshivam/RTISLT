import pandas as pd
import numpy as np
from pose_format import Pose

MANIFEST = (
    r"D:\ISLR_DATA\iSign\metadata"
    r"\isign_translation_manifest.csv"
)

df = pd.read_csv(MANIFEST)

# UID, event frame, landmark indices
cases = [
    ("GpEfFpJYd1k--0", 47, [12]),
    ("rSH-5QGYMww--0", 15, [17]),
    ("-JX1mDhfPeo--0", 415, [17, 19]),
    ("-JX1mDhfPeo--0", 457, [54, 67, 170, 195, 260]),
    ("-JX1mDhfPeo--0", 190, [501]),
    ("-JX1mDhfPeo--0", 322, [522])
]

for uid, event_frame, landmarks in cases:

    row = df.loc[df["uid"] == uid]

    if row.empty:
        print("UID not found:", uid)
        continue

    row = row.iloc[0]

    with open(row["pose_path"], "rb") as f:
        pose = Pose.read(f.read())

    data = pose.body.data[:, 0, :, :]
    confidence = pose.body.confidence[:, 0, :]

    width = pose.header.dimensions.width
    height = pose.header.dimensions.height

    print("\n" + "=" * 70)
    print("UID:", uid)
    print("Event frame:", event_frame)
    print("=" * 70)

    # Inspect five frames before and after the event
    start = max(0, event_frame - 5)
    end = min(data.shape[0], event_frame + 6)

    for frame in range(start, end):

        print(f"\nFRAME {frame}")

        for landmark in landmarks:

            coords = data[frame, landmark, :]

            masked = np.ma.getmaskarray(coords).any()

            values = np.ma.filled(coords, np.nan)

            x = values[0] / width
            y = values[1] / height

            conf = confidence[frame, landmark]

            print(
                f"Landmark {landmark:3} | "
                f"X={x:7.3f} | "
                f"Y={y:7.3f} | "
                f"Confidence={conf:.3f} | "
                f"Masked={masked}"
            )

    # Additional face-level analysis
    if 54 in landmarks:

        print("\nFACE-WIDE SUMMARY")

        for frame in range(start, end):

            face = data[frame, 33:501, :]
            face_conf = confidence[frame, 33:501]

            # One mask value per facial landmark
            face_mask = (
                np.ma.getmaskarray(face).any(axis=1)
            )

            # Convert masked entries into NaN
            face_values = np.asarray(
                np.ma.filled(face, np.nan)
            )

            # A usable landmark must have all coordinates
            # present and finite.
            valid = (
                ~face_mask
                & np.isfinite(face_values).all(axis=1)
            )

            if valid.sum() == 0:
                print(f"Frame {frame}: No valid face landmarks")
                continue

            x_values = face_values[valid, 0] / width
            y_values = face_values[valid, 1] / height

            print(
                f"Frame {frame}: "
                f"Valid landmarks={valid.sum()}/468, "
                f"X median={np.median(x_values):.3f}, "
                f"Y median={np.median(y_values):.3f}, "
                f"Confidence={face_conf.mean():.3f}, "
                f"Masked={face_mask.mean() * 100:.2f}%, "
                f"Low confidence="
                f"{np.mean(face_conf < 0.5) * 100:.2f}%"
            )