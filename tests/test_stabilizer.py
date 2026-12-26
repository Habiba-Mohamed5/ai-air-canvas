import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from air_canvas.gestures import Gesture  # noqa: E402
from air_canvas.stabilizer import GestureStabilizer  # noqa: E402


def test_a_single_bad_frame_is_ignored():
    s = GestureStabilizer(window=5, min_consistent=3)
    results = [s.update(Gesture.DRAW) for _ in range(5)]
    assert results[0] is None          # not enough evidence yet
    assert results[-1] == Gesture.DRAW
    assert s.update(Gesture.CLEAR) == Gesture.DRAW  # one frame of noise changes nothing
    assert s.update(Gesture.DRAW) == Gesture.DRAW


def test_a_real_change_is_followed():
    s = GestureStabilizer(window=5, min_consistent=3)
    for _ in range(3):
        s.update(Gesture.DRAW)
    results = [s.update(Gesture.CLEAR) for _ in range(4)]
    assert results[-1] == Gesture.CLEAR


def test_no_hand_resets():
    s = GestureStabilizer()
    for _ in range(3):
        s.update(Gesture.DRAW)
    assert s.update(None) is None
    assert s.update(Gesture.MOVE) is None       # the reset threw the history away
    s.update(Gesture.MOVE)
    assert s.update(Gesture.MOVE) == Gesture.MOVE
