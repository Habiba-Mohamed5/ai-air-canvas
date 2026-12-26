# AI Air Canvas

Draw in the air with your index finger. A camera, MediaPipe hand tracking and
OpenCV turn your fingertip into a pen: no mouse, no touchscreen, no extra
hardware.

![air canvas demo](demo_output/air_canvas_demo.gif)

The GIF is real output of this repo, recorded with:

```bash
python app.py --source replay --path heart --frames 320 --no-window \
    --output demo_output/air_canvas_demo.mp4 \
    --gif demo_output/air_canvas_demo.gif \
    --save-canvas demo_output/drawing.png
```

## What it does

- Tracks one hand in real time and turns the index fingertip into a pen.
- Four gestures, decided from landmark geometry: **draw**, **move the pen
  without drawing**, **clear the canvas**, **undo**.
- A colour toolbar across the top of the canvas, picked by pointing at it.
- Stroke smoothing (exponential) and gesture stabilisation (majority vote over
  the last 5 frames), so the ink does not jump when the model misreads a frame.
- Headless mode: it can run on a video file or on the synthetic hand below and
  export the annotated video, a GIF and the final drawing as PNG.

## Gestures

| Gesture | Fingers up | Action |
| --- | --- | --- |
| Draw | index only | draws a stroke at the fingertip |
| Move | index + middle | moves the pen with no ink |
| Clear | index + middle + ring + pinky | clears the whole canvas |
| Undo | pinky only | removes the last stroke |
| Point at the top bar | index only | changes the pen colour |

## Run it

### With a webcam

```bash
pip install -r requirements.txt
python app.py                    # opens a window, press q to quit
```

### With no camera (synthetic hand)

The repo ships a synthetic hand: 21 landmarks generated from a small hand
template and moved along a path. The app treats them exactly like detector
output, so the gesture classifier, the stabiliser and the drawing engine all
run for real - only the input is generated. No photo of a person is involved.

```bash
python app.py --source replay --path heart --no-window \
    --output demo_output/air_canvas_demo.mp4 \
    --gif demo_output/air_canvas_demo.gif \
    --save-canvas demo_output/drawing.png
```

`--path` also takes `circle` and `loop`.

### From a video file

```bash
python app.py --source my_clip.mp4 --no-window --output out.mp4 --gif out.gif
```

### From a phone or any browser (Google Colab)

Open `colab/AI_Air_Canvas.ipynb` in [Colab](https://colab.research.google.com/).
It installs the dependencies, clones this repo and gives you two options: run
the pipeline on a photo you upload, or stream your phone or laptop camera into
the notebook with the browser capture cell. Nothing has to be installed
locally.

### One photo

```bash
python demo_still.py --image my_hand.jpg --out demo_output/still_annotated.png
```

## How the gestures are decided

Every rule is rotation invariant, because a camera hand is never perfectly
upright:

- A finger is **extended** when its tip is farther from the wrist than its PIP
  joint (the middle knuckle), scaled by the hand's own size.
- The **thumb** has no comparable PIP joint, so it is judged by how far its tip
  travels from the pinky knuckle relative to the wrist-to-middle-knuckle
  distance. The 1.35 threshold in `air_canvas/gestures.py` was checked on 21
  real hand photos (open palm, fist, peace sign, pointing, thumbs up, OK sign),
  not guessed on synthetic data. Those photos are not committed.
- The gesture only takes effect after it wins a majority of the last 5 frames
  (`air_canvas/stabilizer.py`). Without that, one bad frame clears the canvas.

## What the demo really is

- **The hand is synthetic.** `air_canvas/replay.py` builds 21 landmarks from a
  hand template (index extended, other fingers curled) and moves the hand along
  a heart-shaped path. The status bar says so in the video.
- **Everything else is real.** The gesture classifier calls every frame `draw`,
  the fingertip drives the pen, the canvas records the stroke, and the heart in
  `demo_output/drawing.png` is the canvas' own render.

## Results

- ~40 fps in replay mode and ~23 fps for real webcam frames at 1280x720 on a
  plain CPU (no GPU), including drawing, compositing and the status bar.
- 18 unit tests cover the gesture rules (every finger combination, plus
  rotation), the canvas (draw, undo, clear, colour picking) and the stabiliser:
  `python -m pytest tests -q`.

## What is not implemented

- **One hand only.** The tracker is configured for a single hand; two-handed
  input would need a second canvas and a rule for which hand owns it.
- **No shape recognition.** Strokes are pixels, not vectors; there is no
  "is this a circle" step.
- **Fixed pen width.** Colour changes, thickness does not.
- **The model is pretrained.** MediaPipe's `hand_landmarker` is downloaded on
  first run (`models/hand_landmarker.task`, ~7.8 MB). Nothing here trains a
  model, and no accuracy figure is claimed for one.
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
  replay.py         synthetic hand: 21 landmarks on a path, no camera needed
app.py              the real-time loop (camera, video file or synthetic hand)
demo_still.py       run the pipeline on one photo, save annotated result + JSON
make_demo_clip.py   pan a photo of your own into a test clip
tests/              pytest suite (18 tests)
colab/              notebook for Colab, including browser camera capture
demo_output/        committed artefacts: GIF, MP4, drawing
```

## Credits

- Hand tracking: [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) (Google, Apache 2.0).
