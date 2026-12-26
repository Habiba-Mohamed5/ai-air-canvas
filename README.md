# AI Air Canvas

Draw in the air with your index finger. A webcam, MediaPipe hand tracking and
OpenCV turn your fingertip into a pen: no mouse, no touchscreen, no extra
hardware.

![air canvas demo](demo_output/air_canvas_demo.gif)

The GIF above is real output of this repo (`python app.py --source <clip>`),
not a mock-up. It runs on a short clip built from a still photo, because the
machine that produced it has no webcam - see [What the demo really is](#what-the-demo-really-is).

## What it does

- Tracks one hand in real time and turns the index fingertip into a pen.
- Four gestures, decided from the landmark geometry: **draw**, **move the pen
  without drawing**, **clear the canvas**, **undo**.
- A colour toolbar across the top of the canvas, picked by pointing at it.
- Stroke smoothing (exponential) and gesture stabilisation (majority vote over
  the last 5 frames), so the ink does not jump when the model misreads a frame.
- Headless mode: it can run on a video file and export the annotated video, a
  GIF and the final drawing as PNG, which is how the artefacts in
  `demo_output/` were made.

## Gestures

| Gesture | Fingers up | Action |
| --- | --- | --- |
| Draw | index only | draws a stroke at the fingertip |
| Move | index + middle | moves the pen with no ink |
| Clear | index + middle + ring + pinky | clears the whole canvas |
| Undo | pinky only | removes the last stroke |
| Point at the top bar | index only | changes the pen colour |

## Run it

### On a laptop with a webcam

```bash
pip install -r requirements.txt
python app.py                    # opens a window, press q to quit
```

### From a video file (no camera needed)

```bash
python make_demo_clip.py --image demo_output/hand_source.jpg --out demo_output/hand_motion.mp4
python app.py --source demo_output/hand_motion.mp4 --no-window \
    --output demo_output/air_canvas_demo.mp4 \
    --gif demo_output/air_canvas_demo.gif \
    --save-canvas demo_output/drawing.png
```

### On a phone or any browser (Google Colab)

Open `colab/AI_Air_Canvas.ipynb` in [Colab](https://colab.research.google.com/).
It installs the dependencies, clones this repo and gives you two options: run
the pipeline on a photo you upload, or stream your phone/laptop camera into the
notebook with the browser capture cell. Nothing has to be installed locally.

### One photo

```bash
python demo_still.py --image demo_output/hand_source.jpg --out demo_output/still_annotated.png
```

![still](demo_output/still_annotated.png)

## How the gestures are decided

All the tests are rotation invariant, because a webcam hand is never perfectly
upright:

- A finger is **extended** when its tip is farther from the wrist than its PIP
  joint (the middle knuckle), scaled by the hand's own size.
- The **thumb** has no comparable PIP joint, so it is judged by how far its tip
  travels from the pinky knuckle relative to the wrist-to-middle-knuckle
  distance. The 1.35 threshold in `air_canvas/gestures.py` was checked on real
  photos (`demo_output/`), not guessed on synthetic data.
- The gesture only takes effect after it wins a majority of the last 5 frames
  (`air_canvas/stabilizer.py`). Without that, one bad frame clears the canvas.

## What the demo really is

The demo GIF is honest about its own inputs:

- **The motion is synthetic.** There is no camera on the build machine, so
  `make_demo_clip.py` moves a still photo of a hand around a 1280x720 frame
  along a heart-shaped path. The hand itself is a real photograph.
- **Everything else is real.** MediaPipe detects the hand in every frame, the
  gesture classifier calls it `draw` in all 120 frames, the fingertip drives
  the pen, and the heart in `demo_output/drawing.png` is what the canvas
  recorded.

## Results

- ~22-24 fps for one hand at 1280x720 on a plain CPU (no GPU), including
  drawing, compositing and the status bar.
- 15 unit tests cover the gesture rules (every finger combination, plus
  rotation), the canvas (draw, undo, clear, colour picking) and the
  stabiliser: `python -m pytest tests -q`.

## What is not implemented

- **One hand only.** The tracker is configured for a single hand; two-handed
  input would need a second canvas and a rule for which hand owns it.
- **No shape recognition.** Strokes are pixels, not vectors; there is no
  "is this a circle" step.
- **Fixed pen width.** Colour changes, thickness does not.
- **The model is pretrained.** MediaPipe's `hand_landmarker` is downloaded on
  first run (`models/hand_landmarker.task`, ~7.8 MB). Nothing in this repo
  trains a model, and no accuracy number is claimed for one.
- **Lighting matters.** The detector struggles with very dark frames and with
  hands that leave the frame mid-stroke.

## Project layout

```
air_canvas/
  hand_tracker.py   MediaPipe Tasks wrapper: model download, detection, Hand dataclass
  gestures.py       landmark geometry -> finger states -> gesture
  stabilizer.py     majority vote over recent frames
  canvas.py         strokes as data: draw, undo, clear, palette, export
  render.py         skeleton, toolbar, status bar, compositing
app.py              the real-time loop (webcam or video file)
demo_still.py       run the pipeline on one photo, save annotated result + JSON
make_demo_clip.py   build the camera-less demo clip from a still photo
tests/              pytest suite (15 tests)
colab/              notebook for Colab, including browser camera capture
demo_output/        committed artefacts: GIF, MP4, drawing, annotated still
```

## Credits

- Hand tracking: [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) (Google, Apache 2.0).
- Demo photograph: Pexels hand-gesture test set, via the Hugging Face dataset
  `cj-mills/pexel-hand-gesture-test-images` (Pexels licence, free to use).
