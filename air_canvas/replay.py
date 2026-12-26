"""A synthetic hand, so the app can be shown working without a camera or a photo.

Nothing here is a recording of a person: the 21 landmarks come from a small
hand template that is moved along a path. The app treats those landmarks
exactly like detector output, so the gesture classifier, the stabiliser and the
drawing engine all run for real - only the input is generated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .hand_tracker import Hand

Point = Tuple[float, float]

# Local hand template in units of hand size, y grows upward (negative in image
# space). Order matches the MediaPipe landmark indices.
TEMPLATE = {
    0: (0.00, 0.00),    # wrist
    1: (-0.22, -0.10),  # thumb CMC
    2: (-0.36, -0.24),  # thumb MCP
    3: (-0.46, -0.36),  # thumb IP
    4: (-0.54, -0.47),  # thumb tip
    5: (-0.14, -0.52),  # index MCP
    6: (-0.17, -0.74),
    7: (-0.18, -0.86),
    8: (-0.19, -0.96),
    9: (0.00, -0.57),   # middle MCP
    10: (0.00, -0.82),
    11: (0.00, -0.95),
    12: (0.00, -1.05),
    13: (0.14, -0.54),  # ring MCP
    14: (0.16, -0.78),
    15: (0.17, -0.90),
    16: (0.18, -0.99),
    17: (0.27, -0.47),  # pinky MCP
    18: (0.30, -0.66),
    19: (0.32, -0.76),
    20: (0.34, -0.84),
}

FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
    "thumb": (1, 2, 3, 4),
}


def hand_template(extended: Sequence[bool] = (True, False, False, False), thumb: bool = False) -> dict:
    """Return landmarks in local units with the requested fingers curled."""
    pts = dict(TEMPLATE)
    for name, is_up in zip(("index", "middle", "ring", "pinky"), extended):
        if is_up:
            continue
        mcp, pip, dip, tip = FINGERS[name]
        x0, y0 = pts[mcp]
        # Fold the finger back into the palm: the joints come in and down, the
        # way a real curled finger sits against the palm.
        pts[pip] = (x0 * 0.98, y0 * 0.86)
        pts[dip] = (x0 * 0.92, y0 * 0.66)
        pts[tip] = (x0 * 0.86, y0 * 0.50)
    if not thumb:
        pts[2] = (-0.26, -0.20)
        pts[3] = (-0.24, -0.30)
        pts[4] = (-0.18, -0.36)
    return pts


def path_position(t: float, path: str) -> Tuple[float, float]:
    """t in 0..1 -> unit offsets for the hand anchor."""
    if path == "heart":
        a = 2 * math.pi * t - math.pi / 2
        x = 16 * math.sin(a) ** 3 / 32
        y = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) / 32
        return x, y
    if path == "circle":
        a = 2 * math.pi * t
        return 0.5 * math.cos(a), 0.5 * math.sin(a)
    return 0.5 * math.sin(2 * math.pi * t), 0.5 * math.sin(4 * math.pi * t)


@dataclass
class SyntheticHandSource:
    """Drop-in replacement for HandTracker in the app loop."""

    width: int = 1280
    height: int = 720
    path: str = "heart"
    frames: int = 200
    extended: Sequence[bool] = (True, False, False, False)
    thumb: bool = False
    hand_size: float = 0.40     # fraction of the frame height
    amplitude: float = 0.34     # how far the hand travels, fraction of the frame
    background: int = 16

    def frame(self, index: int) -> np.ndarray:
        return np.full((self.height, self.width, 3), self.background, np.uint8)

    def landmarks(self, index: int) -> List[Tuple[float, float, float]]:
        t = (index % max(1, self.frames)) / max(1, self.frames)
        nx, ny = path_position(t, self.path)
        anchor_x = 0.5 + self.amplitude * nx
        anchor_y = 0.70 + self.amplitude * 0.75 * ny
        size = self.hand_size * self.height
        template = hand_template(self.extended, self.thumb)
        # A slow breathing of the hand size keeps the frames from looking frozen.
        wobble = 1.0 + 0.03 * math.sin(6 * math.pi * t)
        points = []
        for i in range(21):
            lx, ly = template[i]
            px = anchor_x * self.width + lx * size * wobble
            py = anchor_y * self.height + ly * size * wobble
            points.append((px / self.width, py / self.height, 0.0))
        return points

    def detect(self, index: int = None) -> List[Hand]:
        i = self._index if index is None else index
        return [Hand(landmarks=self.landmarks(i), handedness="Right", score=0.99)]

    def step(self) -> None:
        self._index += 1

    def reset(self) -> None:
        self._index = 0

    _index: int = 0
