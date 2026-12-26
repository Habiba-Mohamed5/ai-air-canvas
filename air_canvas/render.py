"""All the drawing-on-top-of-the-camera-frame code."""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .canvas import StrokeCanvas, TOOLBAR_HEIGHT
from .gestures import Gesture, GestureState
from .hand_tracker import HAND_CONNECTIONS, Hand

GESTURE_COLORS = {
    Gesture.DRAW: (60, 76, 231),
    Gesture.MOVE: (219, 152, 52),
    Gesture.CLEAR: (58, 166, 66),
    Gesture.UNDO: (15, 196, 241),
    Gesture.IDLE: (150, 150, 150),
}


def draw_hand(frame, hand: Hand, fingertip: Optional[Tuple[int, int]] = None) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(frame, p, 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
    if fingertip is not None:
        cv2.circle(frame, fingertip, 14, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(frame, fingertip, 12, (60, 76, 231), -1, cv2.LINE_AA)


def draw_toolbar(board: np.ndarray, canvas: StrokeCanvas) -> np.ndarray:
    cv2.rectangle(board, (0, 0), (board.shape[1], TOOLBAR_HEIGHT), (32, 32, 32), -1)
    for rect, color in zip(canvas.toolbar_rects(), canvas.palette):
        x, y, w, h = rect
        cv2.rectangle(board, (x, y), (x + w, y + h), color, -1)
        if color == canvas.color:
            cv2.rectangle(board, (x - 3, y - 3), (x + w + 3, y + h + 3), (255, 255, 255), 2)
        else:
            cv2.rectangle(board, (x, y), (x + w, y + h), (90, 90, 90), 1)
    label = f"pen {canvas.thickness}px   strokes {len(canvas.strokes)}"
    cv2.putText(board, label, (16 + len(canvas.palette) * 68, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA)
    return board


def draw_status(frame, state: Optional[GestureState], fps: Optional[float] = None) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 46), (w, h), (0, 0, 0), -1)
    if state is None:
        text = "no hand detected"
        color = (150, 150, 150)
    else:
        text = f"{state.gesture.value.upper()}  fingers={state.count}"
        color = GESTURE_COLORS[state.gesture]
    cv2.putText(frame, text, (14, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(frame, f"{fps:4.1f} fps", (w - 130, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 2, cv2.LINE_AA)


def compose(frame, board: np.ndarray, canvas_alpha: float = 0.92) -> np.ndarray:
    """Draw the canvas over the camera frame, so the user sees the ink in place."""
    out = frame.copy()
    mask = (board < 250).any(axis=2)  # non-white pixels of the board
    if mask.any():
        out[mask] = (out[mask] * (1 - canvas_alpha) + board[mask] * canvas_alpha).astype(np.uint8)
    return out
