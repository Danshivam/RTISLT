"""Select manual and non-manual landmark streams from an iSign Pose object.

Expected iSign landmark order (576 landmarks):
    0:33    POSE_LANDMARKS
    33:501  FACE_LANDMARKS
    501:522 LEFT_HAND_LANDMARKS
    522:543 RIGHT_HAND_LANDMARKS
    543:576 POSE_WORLD_LANDMARKS

This module only selects landmarks. It does NOT normalize coordinates,
threshold confidence, interpolate missing values, or clip out-of-frame points.
Those operations are deliberately kept for later preprocessing stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np


# Six upper-body anchor points: shoulders, elbows, and wrists.
UPPER_BODY_INDICES = np.arange(11, 17, dtype=np.int64)

# Detailed hand landmarks: 21 left + 21 right.
LEFT_HAND_INDICES = np.arange(501, 522, dtype=np.int64)
RIGHT_HAND_INDICES = np.arange(522, 543, dtype=np.int64)

# Manual stream: 6 upper-body anchors + 42 detailed hand landmarks = 48.
MANUAL_INDICES = np.concatenate(
    [UPPER_BODY_INDICES, LEFT_HAND_INDICES, RIGHT_HAND_INDICES]
)

# Non-manual stream: 11 coarse head landmarks + 468 detailed facial landmarks.
HEAD_INDICES = np.arange(0, 11, dtype=np.int64)
FACE_INDICES = np.arange(33, 501, dtype=np.int64)
NON_MANUAL_INDICES = np.concatenate([HEAD_INDICES, FACE_INDICES])

EXPECTED_COMPONENT_SIZES = (33, 468, 21, 21, 33)
EXPECTED_TOTAL_LANDMARKS = 576


@dataclass(frozen=True)
class SelectedLandmarks:
    """Selected landmark streams and their quality information.

    Coordinate arrays have shape (frames, selected_landmarks, 3).
    Confidence arrays and masks have shape (frames, selected_landmarks).

    The coordinate arrays are NumPy masked arrays. If any coordinate (X, Y,
    or Z) for a landmark is masked or non-finite, all three coordinates for
    that landmark are masked. The original values are otherwise preserved.
    """

    manual_data: np.ma.MaskedArray
    manual_confidence: np.ma.MaskedArray
    manual_coordinate_mask: np.ndarray
    manual_confidence_mask: np.ndarray
    manual_indices: np.ndarray
    manual_labels: Tuple[str, ...]

    non_manual_data: np.ma.MaskedArray
    non_manual_confidence: np.ma.MaskedArray
    non_manual_coordinate_mask: np.ndarray
    non_manual_confidence_mask: np.ndarray
    non_manual_indices: np.ndarray
    non_manual_labels: Tuple[str, ...]

    @property
    def num_frames(self) -> int:
        """Number of frames in this pose sequence."""
        return int(self.manual_data.shape[0])


def _validate_pose_structure(pose: Any) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    """Check that the input follows the inspected iSign 576-point layout."""
    if not hasattr(pose, "body") or not hasattr(pose, "header"):
        raise TypeError("pose must be a pose-format Pose object with body and header attributes")

    data = np.ma.asarray(pose.body.data)
    confidence = np.ma.asarray(pose.body.confidence)

    if data.ndim != 4:
        raise ValueError(
            f"Expected pose.body.data with 4 dimensions "
            f"(frames, people, landmarks, coordinates); got shape {data.shape}"
        )

    if data.shape[1] != 1:
        raise ValueError(
            f"This selector currently expects exactly one person per frame; "
            f"got {data.shape[1]} people"
        )

    if data.shape[2:] != (EXPECTED_TOTAL_LANDMARKS, 3):
        raise ValueError(
            f"Expected data shape (frames, 1, 576, 3); got {data.shape}"
        )

    if confidence.shape != data.shape[:3]:
        raise ValueError(
            f"Confidence shape {confidence.shape} does not match "
            f"(frames, people, landmarks) {data.shape[:3]}"
        )

    components = getattr(pose.header, "components", None)
    if components is None:
        raise ValueError("Pose header does not expose landmark components")

    component_sizes = tuple(len(component.points) for component in components)
    if component_sizes != EXPECTED_COMPONENT_SIZES:
        raise ValueError(
            "Unexpected iSign component layout. "
            f"Expected {EXPECTED_COMPONENT_SIZES}, got {component_sizes}"
        )

    if sum(component_sizes) != EXPECTED_TOTAL_LANDMARKS:
        raise ValueError("Pose header component sizes do not add up to 576 landmarks")

    return data, confidence


def _build_labels(pose: Any) -> tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Build readable labels using names stored in the pose header."""
    components = pose.header.components

    pose_names = list(components[0].points)
    face_names = list(components[1].points)
    left_hand_names = list(components[2].points)
    right_hand_names = list(components[3].points)

    manual_labels = tuple(
        [f"POSE:{pose_names[i]}" for i in UPPER_BODY_INDICES]
        + [f"LEFT_HAND:{name}" for name in left_hand_names]
        + [f"RIGHT_HAND:{name}" for name in right_hand_names]
    )

    non_manual_labels = tuple(
        [f"HEAD:{pose_names[i]}" for i in HEAD_INDICES]
        + [f"FACE:{name}" for name in face_names]
    )

    return manual_labels, non_manual_labels


def _select_stream(
    data: np.ma.MaskedArray,
    confidence: np.ma.MaskedArray,
    indices: np.ndarray,
) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray, np.ndarray, np.ndarray]:
    """Extract one stream and construct explicit coordinate/confidence masks."""
    # Remove the single-person axis, then select the requested landmark indices.
    selected_data = np.ma.asarray(data[:, 0, indices, :]).copy()
    selected_confidence = np.ma.asarray(confidence[:, 0, indices]).copy()

    # A landmark is coordinate-invalid if any XYZ value is masked or non-finite.
    coordinate_mask = np.ma.getmaskarray(selected_data).any(axis=-1)
    raw_coordinates = np.asarray(
        np.ma.filled(selected_data, np.nan), dtype=np.float32
    )
    coordinate_mask |= ~np.isfinite(raw_coordinates).all(axis=-1)

    # If one coordinate is invalid, mask the entire XYZ triplet for that point.
    coordinate_element_mask = np.ma.getmaskarray(selected_data)
    coordinate_element_mask |= coordinate_mask[..., np.newaxis]
    selected_data = np.ma.array(
        raw_coordinates,
        mask=coordinate_element_mask,
        copy=False,
    )

    # Confidence validity is kept separately from coordinate validity.
    confidence_values = np.asarray(
        np.ma.filled(selected_confidence, np.nan), dtype=np.float32
    )
    confidence_mask = (
        np.ma.getmaskarray(selected_confidence)
        | ~np.isfinite(confidence_values)
    )
    selected_confidence = np.ma.array(
        confidence_values,
        mask=confidence_mask,
        copy=False,
    )

    return (
        selected_data,
        selected_confidence,
        coordinate_mask.astype(bool, copy=False),
        confidence_mask.astype(bool, copy=False),
    )


def select_landmarks(pose: Any) -> SelectedLandmarks:
    """Select the proposed manual and non-manual streams from one iSign pose.

    Manual stream (48 landmarks):
        POSE_LANDMARKS indices 11-16: shoulders, elbows, wrists (6)
        LEFT_HAND_LANDMARKS indices 501-521 (21)
        RIGHT_HAND_LANDMARKS indices 522-542 (21)

    Non-manual stream (479 landmarks):
        POSE_LANDMARKS indices 0-10: coarse head landmarks (11)
        FACE_LANDMARKS indices 33-500: detailed face mesh (468)

    World-pose landmarks (543-575), hips, knees, ankles, heels, foot points,
    and the coarse hand/finger points in pose indices 17-22 are not selected.

    This function preserves coordinate values, confidence values and their
    masks. It deliberately does not normalize, clip, threshold, or impute.
    """
    data, confidence = _validate_pose_structure(pose)
    manual_labels, non_manual_labels = _build_labels(pose)

    manual = _select_stream(data, confidence, MANUAL_INDICES)
    non_manual = _select_stream(data, confidence, NON_MANUAL_INDICES)

    if manual[0].shape[1] != 48:
        raise RuntimeError(f"Internal selector error: expected 48 manual landmarks, got {manual[0].shape[1]}")
    if non_manual[0].shape[1] != 479:
        raise RuntimeError(
            f"Internal selector error: expected 479 non-manual landmarks, got {non_manual[0].shape[1]}"
        )

    return SelectedLandmarks(
        manual_data=manual[0],
        manual_confidence=manual[1],
        manual_coordinate_mask=manual[2],
        manual_confidence_mask=manual[3],
        manual_indices=MANUAL_INDICES.copy(),
        manual_labels=manual_labels,
        non_manual_data=non_manual[0],
        non_manual_confidence=non_manual[1],
        non_manual_coordinate_mask=non_manual[2],
        non_manual_confidence_mask=non_manual[3],
        non_manual_indices=NON_MANUAL_INDICES.copy(),
        non_manual_labels=non_manual_labels,
    )
