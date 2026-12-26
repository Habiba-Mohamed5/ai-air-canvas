#!/usr/bin/env python3
"""AI Air Canvas - draw in the air with your index finger.

    python app.py                      # live webcam window
    python app.py --source clip.mp4    # run on a video file
    python app.py --source clip.mp4 --no-window --output out.mp4 --gif out.gif

Gestures
    index finger only .......... draw
    index + middle ............. move the pen (no ink)
    four fingers up ............ clear the canvas
    pinky only ................. undo the last stroke
    point at the top colour bar to change colour
"""
from __future__ import annotations

import argparse
import os
import time
from typing import List, Optional

import cv2
import numpy as np

from air_canvas.canvas import TOOLBAR_HEIGHT, StrokeCanvas
from air_canvas.gestures import Gesture, GestureState, classify
from air_canvas.hand_tracker import HandTracker
from air_canvas.render import compose, draw_hand, draw_status, draw_toolbar
from air_canvas.replay import SyntheticHandSource
from air_canvas.stabilizer import GestureStabilizer


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw in the air with MediaPipe hand tracking.")
    p.add_argument("--source", default="0", help="webcam index (0), a video file path, or 'replay' for the synthetic hand")
    p.add_argument("--path", default="heart", choices=["heart", "circle", "loop"], help="path for the synthetic hand")
    p.add_argument("--frames", type=int, default=200, help="number of frames in replay mode")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--output", default="", help="write the annotated video here (.mp4)")
    p.add_argument("--gif", default="", help="also write a GIF preview here")
    p.add_argument("--save-canvas", default="", help="save the final drawing as PNG")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    p.add_argument("--no-window", action="store_true", help="never open an OpenCV window (servers, CI)")
    p.add_argument("--gif-width", type=int, default=520)
    p.add_argument("--gif-every", type=int, default=3, help="keep one frame in N in the GIF")
    p.add_argument("--gif-fps", type=float, default=10.0)
    return p.parse_args(argv)


def open_source(source: str):
    cap = cv2.VideoCapture(int(source)) if source.isdigit() else cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source!r}")
    return cap


def write_gif(frames: List[np.ndarray], path: str, fps: float = 10.0, width: int = 520) -> None:
    from PIL import Image

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    images = []
    for frame in frames:
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ratio = width / img.width
        images.append(img.resize((width, int(img.height * ratio)), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=128))
    if images:
        images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0, optimize=True)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    tracker = HandTracker(num_hands=1)
    canvas = StrokeCanvas(width=args.width, height=args.height)
    stabilizer = GestureStabilizer(window=5, min_consistent=3)
    replay = None
    if args.source == "replay":
        replay = SyntheticHandSource(width=args.width, height=args.height, path=args.path, frames=args.frames)
        cap = None
    else:
        cap = open_source(args.source)

    writer = None
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (args.width, args.height))

    gif_frames: List[np.ndarray] = []
    previous: Optional[Gesture] = None
    frame_count = 0
    last_t = time.time()
    fps = 0.0

    while True:
        if replay is not None:
            if frame_count >= replay.frames:
                break
            frame = replay.frame(frame_count)
            hands = replay.detect(frame_count)
        else:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (args.width, args.height))
            hands = tracker.detect(frame)
        state: Optional[GestureState] = None
        stable: Optional[Gesture] = None
        fingertip = None

        if hands:
            hand = hands[0]
            state = classify(hand.landmarks, hand.handedness)
            stable = stabilizer.update(state.gesture)
            fingertip = hand.point(8, args.width, args.height)
            in_toolbar = fingertip[1] < TOOLBAR_HEIGHT

            if in_toolbar and stable in (Gesture.DRAW, Gesture.MOVE):
                canvas.pick_color_at(fingertip)
                canvas.end_stroke()
            elif stable == Gesture.DRAW:
                if previous != Gesture.DRAW:
                    canvas.start_stroke(fingertip)
                else:
                    canvas.extend_stroke(fingertip)
            else:
                canvas.end_stroke()
                if stable == Gesture.CLEAR and previous != Gesture.CLEAR:
                    canvas.clear()
                elif stable == Gesture.UNDO and previous != Gesture.UNDO:
                    canvas.undo()
            draw_hand(frame, hand, fingertip)
            previous = stable
        else:
            canvas.end_stroke()
            stabilizer.update(None)
            previous = None

        now = time.time()
        instant = 1.0 / max(1e-6, now - last_t)
        fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
        last_t = now

        board = draw_toolbar(canvas.render(), canvas)
        out = compose(frame, board)
        draw_status(out, state if state is None or stable is None else GestureState(stable, state.fingers_up), fps)
        if replay is not None:
            cv2.putText(out, "synthetic hand replay - no camera, no photo", (16, args.height - 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 140), 1, cv2.LINE_AA)

        if writer is not None:
            writer.write(out)
        if args.gif and (frame_count % max(1, args.gif_every) == 0):
            gif_frames.append(out.copy())
        if not args.no_window:
            cv2.imshow("AI Air Canvas - press q to quit", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_count += 1
        if args.max_frames and frame_count >= args.max_frames:
            break

    canvas.end_stroke()  # commit a stroke that was still being drawn when the clip ended
    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    if args.gif and gif_frames:
        write_gif(gif_frames, args.gif, fps=args.gif_fps, width=args.gif_width)
    if args.save_canvas:
        os.makedirs(os.path.dirname(args.save_canvas) or ".", exist_ok=True)
        canvas.save(args.save_canvas)
    if not args.no_window:
        cv2.destroyAllWindows()
    print(f"frames={frame_count} strokes={len(canvas.strokes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
