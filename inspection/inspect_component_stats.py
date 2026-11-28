import numpy as np
from pose_format import Pose

pose_path = (
    r"D:\ISLR_DATA\iSign\iSign-poses_v1.1"
    r"\iSign-poses_v1.1\ovYYEWMtW9M--101.pose"
)

with open(pose_path, "rb") as f:
    pose = Pose.read(f.read())

# Remove the single-person dimension
data = pose.body.data[:, 0, :, :]
confidence = pose.body.confidence[:, 0, :]

components = {
    "Body pose": (0, 33),
    "Face": (33, 501),
    "Left hand": (501, 522),
    "Right hand": (522, 543),
    "World pose": (543, 576),
}

for name, (start, end) in components.items():

    component_data = data[:, start:end, :]
    component_conf = confidence[:, start:end]

    print(f"\n{'=' * 35}")
    print(name)
    print(f"{'=' * 35}")

    print("Shape:", component_data.shape)

    for axis, index in zip(["X", "Y", "Z"], range(3)):
        values = component_data[:, :, index]

        print(
            f"{axis}: min={values.min():.3f}, "
            f"max={values.max():.3f}, "
            f"mean={values.mean():.3f}, "
            f"std={values.std():.3f}"
        )

    low_conf = np.mean(component_conf < 0.5) * 100

    print("Confidence mean:", component_conf.mean())
    print("Confidence below 0.5:", f"{low_conf:.2f}%")