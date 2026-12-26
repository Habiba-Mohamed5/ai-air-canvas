import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from air_canvas.gestures import Gesture, classify  # noqa: E402
from air_canvas.replay import SyntheticHandSource  # noqa: E402


def test_the_synthetic_hand_reads_as_the_draw_gesture():
    source = SyntheticHandSource(width=1280, height=720, frames=100)
    for index in (0, 25, 50, 75):
        hand = source.detect(index)[0]
        assert classify(hand.landmarks).gesture == Gesture.DRAW


def test_the_fingertip_moves_along_the_path():
    source = SyntheticHandSource(width=1280, height=720, frames=100, path="circle")
    tips = [source.landmarks(i)[8][:2] for i in (0, 25, 50, 75)]
    xs = [t[0] for t in tips]
    ys = [t[1] for t in tips]
    assert max(xs) - min(xs) > 0.2
    assert max(ys) - min(ys) > 0.1


def test_landmarks_stay_inside_the_frame():
    source = SyntheticHandSource(width=1280, height=720, frames=64, path="heart")
    for i in range(64):
        for x, y, _ in source.landmarks(i):
            assert 0.0 <= x <= 1.0
            assert 0.0 <= y <= 1.0
