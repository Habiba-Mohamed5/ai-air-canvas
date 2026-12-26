import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from air_canvas.canvas import StrokeCanvas  # noqa: E402


def test_draw_and_commit_a_stroke():
    canvas = StrokeCanvas(width=400, height=300)
    canvas.start_stroke((10, 100))
    for x in range(20, 120, 5):
        canvas.extend_stroke((x, 100))
    canvas.end_stroke()
    assert len(canvas.strokes) == 1
    assert len(canvas.strokes[0].points) > 5


def test_undo_and_clear():
    canvas = StrokeCanvas(width=400, height=300)
    for y in (100, 200):
        canvas.start_stroke((10, y))
        canvas.extend_stroke((200, y))
        canvas.end_stroke()
    assert len(canvas.strokes) == 2
    assert canvas.undo() is True
    assert len(canvas.strokes) == 1
    canvas.clear()
    assert canvas.strokes == []
    assert canvas.undo() is False


def test_pick_color_from_the_toolbar():
    canvas = StrokeCanvas(width=400, height=300)
    default = canvas.color
    second = canvas.toolbar_rects()[1]
    hit = canvas.pick_color_at((second[0] + 5, second[1] + 5))
    assert hit is True
    assert canvas.color == canvas.palette[1] != default
    assert canvas.pick_color_at((300, 250)) is False


def test_render_is_white_where_nothing_was_drawn():
    canvas = StrokeCanvas(width=400, height=300)
    canvas.start_stroke((10, 250))
    for x in range(20, 400, 10):
        canvas.extend_stroke((x, 250))
    canvas.end_stroke()
    board = canvas.render()
    assert board[20, 20].tolist() == [255, 255, 255]
    assert board[250, 200].tolist() != [255, 255, 255]
