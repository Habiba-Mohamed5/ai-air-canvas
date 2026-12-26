#!/usr/bin/env python3
"""Build a short clip that moves a real hand photo around the frame.

Why this exists: the app needs a camera. On a server or in CI there is none, so
this script produces a deterministic video from a still photo. The hand
detection, gesture classification and drawing you then see in the demo GIF are
all real output of the pipeline - only the camera motion is synthetic.

    python make_demo_clip.py --image demo_output/hand_source.jpg \
        --out demo_output/hand_motion.mp4 --path heart --amp-x 130 --amp-y 110
"""
from __future__ import annotations

import argparse
import math
import os

import cv2
import numpy as np


def path_point(t: float, path: str) -> tuple:
    """t in 0..1 -> (dx, dy) in -1..1."""
    if path == "heart":
        a = 2 * math.pi * t - math.pi / 2
        dx = 16 * math.sin(a) ** 3 / 16
        dy = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) / 16
        return dx, dy
    if path == "circle":
        a = 2 * math.pi * t
        return math.cos(a), math.sin(a)
    # default: a slow Lissajous loop
    return math.sin(2 * math.pi * t), math.sin(4 * math.pi * t)


def build_clip(
    image_path: str,
    out_path: str,
    width: int = 1280,
    height: int = 720,
    seconds: float = 6.0,
    fps: int = 20,
    amp_x: float = 130.0,
    amp_y: float = 110.0,
    path: str = "heart",
    background: int = 18,
) -> str:
    photo = cv2.imread(image_path)
    if photo is None:
        raise SystemExit(f"Could not read {image_path}")
    scale = height / photo.shape[0] * 1.0
    photo = cv2.resize(photo, (int(photo.shape[1] * scale), int(photo.shape[0] * scale)))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    total = int(seconds * fps)
    for i in range(total):
        t = i / max(1, total - 1)
        nx, ny = path_point(t, path)
        frame = np.full((height, width, 3), background, np.uint8)
        h, w = photo.shape[:2]
        x0 = int((width - w) / 2 + amp_x * nx)
        y0 = int((height - h) / 2 + amp_y * ny)
        src_x0, src_y0 = max(0, -x0), max(0, -y0)
        dst_x0, dst_y0 = max(0, x0), max(0, y0)
        copy_w = min(w - src_x0, width - dst_x0)
        copy_h = min(h - src_y0, height - dst_y0)
        frame[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = photo[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
        writer.write(frame)
    writer.release()
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="demo_output/hand_source.jpg")
    ap.add_argument("--out", default="demo_output/hand_motion.mp4")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--amp-x", type=float, default=130.0)
    ap.add_argument("--amp-y", type=float, default=110.0)
    ap.add_argument("--path", default="heart", choices=["heart", "circle", "loop"])
    a = ap.parse_args()
    print(build_clip(a.image, a.out, seconds=a.seconds, amp_x=a.amp_x, amp_y=a.amp_y, path=a.path))
