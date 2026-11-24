from pose_format import Pose

pose_path = (
    r"D:\ISLR_DATA\iSign\iSign-poses_v1.1"
    r"\iSign-poses_v1.1\ovYYEWMtW9M--101.pose"
)

with open(pose_path, "rb") as f:
    pose = Pose.read(f.read())

header = pose.header

print("POSE HEADER INFORMATION")
print("========================")

print("\nCanvas dimensions:")
print(header.dimensions)

print("\nLandmark components:")

offset = 0

for component in header.components:
    count = len(component.points)

    print(f"\nComponent: {component.name}")
    print("Landmarks:", count)
    print("Start index:", offset)
    print("End index:", offset + count - 1)
    print("First five points:", component.points[:5])

    offset += count

print("\nTotal landmarks:", offset)