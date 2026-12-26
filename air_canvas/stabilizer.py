"""Keep the gesture steady even when a single frame is misread.

A webcam classifier flickers: one frame in twenty will call an open palm a
fist. Acting on every frame would clear the canvas at random, so a gesture has
to win a majority of the last few frames before the app obeys it.
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Optional

from .gestures import Gesture


class GestureStabilizer:
    def __init__(self, window: int = 5, min_consistent: int = 3):
        self.window = window
        self.min_consistent = min_consistent
        self._recent: Deque[Gesture] = deque(maxlen=window)
        self._stable: Optional[Gesture] = None

    def update(self, gesture: Optional[Gesture]) -> Optional[Gesture]:
        if gesture is None:
            self.reset()
            return None
        self._recent.append(gesture)
        gesture, count = Counter(self._recent).most_common(1)[0]
        if count >= self.min_consistent:
            self._stable = gesture
        return self._stable

    def reset(self) -> None:
        self._recent.clear()
        self._stable = None
