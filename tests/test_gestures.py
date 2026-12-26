import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from air_canvas.gestures import Gesture, classify, finger_states  # noqa: E402
from tests.synthetic_hand import make_hand  # noqa: E402


@pytest.mark.parametrize(
    "extended,thumb,expected",
    [
        ([True, False, False, False], False, Gesture.DRAW),
        ([True, True, False, False], False, Gesture.MOVE),
        ([True, True, True, True], True, Gesture.CLEAR),
        ([False, False, False, True], False, Gesture.UNDO),
        ([False, False, False, False], False, Gesture.IDLE),
        ([True, True, True, False], False, Gesture.IDLE),
    ],
)
def test_classify(extended, thumb, expected):
    hand = make_hand(extended, thumb_extended=thumb)
    assert classify(hand).gesture == expected


def test_rotation_does_not_change_the_gesture():
    for angle in (0.0, 0.5, 1.2, 2.4, 3.0):
        hand = make_hand([True, False, False, False], rotate=angle)
        assert classify(hand).gesture == Gesture.DRAW, angle


def test_finger_states_report_the_fingers_that_are_up():
    hand = make_hand([True, True, False, False])
    assert finger_states(hand)[1:] == [True, True, False, False]
