"""The drawing surface: strokes, colours, undo, and export.

Deliberately free of MediaPipe so it can be unit-tested and reused
(e.g. with a mouse, or in the replay demo).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

Point = Tuple[int, int]

PALETTE = [
    (60, 76, 231),    # red-ish (BGR)
    (58, 166, 66),    # green
    (219, 152, 52),   # blue
    (15, 196, 241),   # amber
    (255, 255, 255),  # white
    (0, 0, 0),        # black / eraser
]

TOOLBAR_HEIGHT = 70
TOOLBAR_BUTTON = 56


@dataclass
class Stroke:
    points: List[Point] = field(default_factory=list)
    color: Tuple[int, int, int] = (60, 76, 231)
    thickness: int = 6


class StrokeCanvas:
    """A white board that keeps strokes as data (so undo is exact)."""

    def __init__(self, width: int = 1280, height: int = 720, palette=PALETTE, thickness: int = 10):
        self.width = width
        self.height = height
        self.palette = list(palette)
        self.thickness = thickness
        self.color = self.palette[0]
        self.strokes: List[Stroke] = []
        self._current: Optional[Stroke] = None
        self._last_point: Optional[Point] = None
        self._smoothed: Optional[Tuple[float, float]] = None

    @property
    def stroke_count(self) -> int:
        return len(self.strokes) + (1 if self._current else 0)

    # ---------- colour toolbar ----------
    def toolbar_rects(self) -> List[Tuple[int, int, int, int]]:
        rects = []
        x = 16
        for _ in self.palette:
            rects.append((x, 8, TOOLBAR_BUTTON, TOOLBAR_BUTTON))
            x += TOOLBAR_BUTTON + 12
        return rects

    def pick_color_at(self, point: Point) -> bool:
        px, py = point
        for rect, color in zip(self.toolbar_rects(), self.palette):
            x, y, w, h = rect
            if x <= px <= x + w and y <= py <= y + h:
                self.color = color
                return True
        return False

    # ---------- drawing ----------
    def start_stroke(self, point: Point, smooth: float = 0.65) -> None:
        self._smoothed = (float(point[0]), float(point[1]))
        self._current = Stroke(points=[(int(point[0]), int(point[1]))], color=self.color, thickness=self.thickness)
        self._last_point = (int(point[0]), int(point[1]))

    def extend_stroke(self, point: Point, smooth: float = 0.65) -> None:
        if self._current is None:
            self.start_stroke(point, smooth)
            return
        # Exponential smoothing removes the fingertip jitter you get from a webcam.
        sx, sy = self._smoothed
        sx = smooth * sx + (1 - smooth) * point[0]
        sy = smooth * sy + (1 - smooth) * point[1]
        self._smoothed = (sx, sy)
        new_point = (int(sx), int(sy))
        if self._last_point and abs(new_point[0] - self._last_point[0]) < 2 and abs(new_point[1] - self._last_point[1]) < 2:
            return
        self._current.points.append(new_point)
        self._last_point = new_point

    def end_stroke(self) -> None:
        if self._current is not None and len(self._current.points) > 1:
            self.strokes.append(self._current)
        self._current = None
        self._last_point = None
        self._smoothed = None

    def undo(self) -> bool:
        if self.strokes:
            self.strokes.pop()
            return True
        return False

    def clear(self) -> None:
        self.strokes.clear()
        self._current = None
        self._last_point = None
        self._smoothed = None

    # ---------- rendering ----------
    def render(self) -> np.ndarray:
        board = np.full((self.height, self.width, 3), 255, np.uint8)
        for stroke in self.strokes + ([self._current] if self._current else []):
            pts = stroke.points
            if len(pts) == 1:
                cv2.circle(board, pts[0], max(1, stroke.thickness // 2), stroke.color, -1)
            for a, b in zip(pts, pts[1:]):
                cv2.line(board, a, b, stroke.color, stroke.thickness, cv2.LINE_AA)
        return board

    def save(self, path: str) -> None:
        cv2.imwrite(path, self.render())
