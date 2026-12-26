#!/usr/bin/env python3
"""Run the same pipeline on a single photo and save an annotated result.

Useful when there is no camera at hand (servers, CI, Colab without a webcam):

    python demo_still.py --image demo_output/hand_source.jpg \
        --out demo_output/still_annotated.png --json demo_output/still_result.json
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from air_canvas.canvas import StrokeCanvas
from air_canvas.gestures import classify
from air_canvas.hand_tracker import HandTracker
from air_canvas.render import draw_hand, draw_status, draw_toolbar


def letterbox(image, width: int, height: int, pad: int = 20):
    """Resize keeping the aspect ratio and centre the result on a dark canvas.

    Stretching a photo to 16:9 changes the shape of the hand, and MediaPipe is
    sensitive to that, so photos are padded instead.
    """
    h, w = image.shape[:2]
    scale = min((width - 2 * pad) / w, (height - 2 * pad) / h)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.full((height, width, 3), 18, np.uint8)
    y0 = (height - resized.shape[0]) // 2
    x0 = (width - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="demo_output/still_annotated.png")
    ap.add_argument("--json", default="")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()

    frame = cv2.imread(a.image)
    if frame is None:
        raise SystemExit(f"Could not read {a.image}")
    frame = letterbox(frame, a.width, a.height)

    tracker = HandTracker(num_hands=1)
    hands = tracker.detect(frame)
    canvas = StrokeCanvas(width=a.width, height=a.height)
    payload = {"image": a.image, "hands": [], "gesture": None, "fingers_up": None}

    for hand in hands:
        state = classify(hand.landmarks, hand.handedness)
        tip = hand.point(8, a.width, a.height)
        draw_hand(frame, hand, tip)
        payload["hands"].append(hand.as_dict())
        payload["gesture"] = state.gesture.value
        payload["fingers_up"] = state.fingers_up

    board = draw_toolbar(canvas.render(), canvas)
    mask = (board < 250).any(axis=2)
    frame[mask] = (frame[mask] * 0.08 + board[mask] * 0.92).astype("uint8")
    draw_status(frame, None if not hands else classify(hands[0].landmarks, hands[0].handedness))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv2.imwrite(a.out, frame)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(payload, fh, indent=2)
    print(json.dumps({k: payload[k] for k in ("gesture", "fingers_up")}), "hands:", len(hands))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
