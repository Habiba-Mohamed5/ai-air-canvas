"""Turn 21 hand landmarks into a small, testable set of gestures.

All the tests here are rotation invariant: they compare distances measured in
units of the hand's own size (wrist to middle knuckle), never raw x/y
coordinates. That matters because a webcam hand is rarely upright.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Sequence, Tuple

from .hand_tracker import (
    INDEX_MCP, INDEX_PIP, INDEX_TIP, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_TIP, RING_MCP, RING_PIP, RING_TIP,
    THUMB_TIP, WRIST,
)

Point = Tuple[float, float, float]


class Gesture(str, Enum):
    DRAW = "draw"        # index finger only -> draw
    MOVE = "move"        # index + middle -> move the pen without drawing
    CLEAR = "clear"      # four fingers up -> clear the canvas
    UNDO = "undo"        # pinky only -> undo the last stroke
    IDLE = "idle"        # anything else


@dataclass
class GestureState:
    gesture: Gesture
    fingers_up: List[bool]  # [thumb, index, middle, ring, pinky]

    @property
    def count(self) -> int:
        return sum(self.fingers_up)


def _dist(a: Point, b: Point) -> float:
    # 2D only: MediaPipe's z is normalised differently from x and y, so mixing
    # it into these ratios makes them noisier, not more accurate.
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def hand_scale(landmarks: Sequence[Point]) -> float:
    """A length that grows as the hand gets closer to the camera."""
    return max(1e-6, _dist(landmarks[WRIST], landmarks[MIDDLE_MCP]))


def _extended(tip: Point, pip: Point, wrist: Point) -> bool:
    """A finger is extended when its tip is farther from the wrist than its PIP joint."""
    return _dist(tip, wrist) > _dist(pip, wrist) * 1.08


def finger_states(landmarks: Sequence[Point], handedness: str = "Right") -> List[bool]:
    """[thumb, index, middle, ring, pinky] extended flags.

    The thumb has no PIP joint pointing the same way as the fingers, so it is
    judged by how far its tip travels away from the pinky knuckle relative to
    the size of the hand. The 1.35 threshold was checked on the real photos in
    demo_output/ (see README, "How the gestures are decided").
    """
    wrist = landmarks[WRIST]
    index = _extended(landmarks[INDEX_TIP], landmarks[INDEX_PIP], wrist)
    middle = _extended(landmarks[MIDDLE_TIP], landmarks[MIDDLE_PIP], wrist)
    ring = _extended(landmarks[RING_TIP], landmarks[RING_PIP], wrist)
    pinky = _extended(landmarks[PINKY_TIP], landmarks[PINKY_PIP], wrist)
    thumb = _dist(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) / hand_scale(landmarks) > 1.35
    return [thumb, index, middle, ring, pinky]


def classify(landmarks: Sequence[Point], handedness: str = "Right") -> GestureState:
    fingers = finger_states(landmarks, handedness)
    thumb, index, middle, ring, pinky = fingers
    if index and middle and ring and pinky:
        gesture = Gesture.CLEAR
    elif index and middle and not ring and not pinky:
        gesture = Gesture.MOVE
    elif index and not middle and not ring and not pinky:
        gesture = Gesture.DRAW
    elif pinky and not index and not middle and not ring:
        gesture = Gesture.UNDO
    else:
        gesture = Gesture.IDLE
    return GestureState(gesture=gesture, fingers_up=fingers)
