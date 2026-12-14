# AirTouch

Play a full drum kit in the air, or control a Windows laptop by pointing, using only the built-in
webcam. Everything runs locally on the CPU; no extra hardware, accounts or cloud services.

- **Air drums:** sit back from the laptop and play a rock kit with your arms and feet
  ([how to play](#full-body-drum-kit)), or tap drum pads with your fingers.
- **Mouse control:** move, click, drag, right-click and scroll with one hand
  ([gestures](#gestures)). This part is at phase 2 of 5:

| Phase | Content | Status |
|---|---|---|
| 1 | Capture, hand tracking, debug view, calibration, absolute cursor, pause, kill switch | Done |
| 2 | Gestures: click with freeze and hysteresis, drag, right-click, scroll, open-palm pause, relative mode | Built, being tuned |
| 3 | Fitts' law evaluation (ISO 9241-9) | Planned |
| 4 | Local "point and ask" AI | Planned |
| 5 | Gaze + pinch | Planned |

## Setup

Needs Windows 11 and Python 3.11. Run in PowerShell:

```powershell
git clone https://github.com/jp9dotcom/drums.git
cd drums
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -OutFile models\hand_landmarker.task
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -OutFile models\pose_landmarker_full.task
.venv\Scripts\python main.py --download-sounds   # free drum recordings
```

Only these setup steps need the internet.

## Usage

```powershell
.venv\Scripts\python main.py --check-camera   # list cameras, measure resolution and fps
.venv\Scripts\python main.py                  # start (PAUSED)
.venv\Scripts\python main.py --no-debug       # start without the debug window
.venv\Scripts\python -m pytest                # unit tests
```

| Hotkey | Action |
|---|---|
| Ctrl+Alt+Q | **Kill switch**: stop all mouse injection and exit |
| Ctrl+Alt+P | Pause / resume (during calibration: cancel) |
| Ctrl+Alt+C | Calibrate |
| Ctrl+Alt+M | Switch between absolute and relative (trackpad-like) movement |

Hotkeys work whichever window has focus. If another program already uses the kill switch
combination, AirTouch refuses to start.

### Gestures

| Gesture | Action |
|---|---|
| Point with the index finger | Move the cursor |
| Pinch thumb and index, release | Left click (sent on release); twice for a double click |
| Pinch, hold and move the hand | Drag; release to drop |
| Pinch thumb and middle finger | Right click |
| Index and middle finger up, move up/down | Scroll |
| Fold the index finger | Rest the cursor, e.g. to reposition your hand in relative mode |
| Open palm, fingers spread, held still for 1 s | Pause / resume |

**Click freeze.** Pinching moves the index fingertip, which would drag the cursor off its target.
When thumb and finger start closing quickly, AirTouch finds the moment the movement began, puts the
cursor back where it was then, and holds it until the fingers have reopened. Dragging is steered by
the index knuckle, which hardly moves when the fingers open, so drops do not slip either.

### Calibration

Press Ctrl+Alt+C, then hold your index fingertip still for one second at each corner of a comfortable
region: top-left, top-right, bottom-right, bottom-left. A ring around the fingertip shows progress.
The grey rectangle is a suggested region; keep the bottom edge high enough that your whole hand stays
in view. The result is saved to `data/calibration.json`, and AirTouch returns to PAUSED.

### Debug window

- Top left: state, frame rates and latency (red when a target is missed).
- Cyan outline: the region that maps to the full screen.
- Right: the gesture phase, the last action, both pinch distances (bar turns green when closed; red marks
  are the close and open thresholds), and finger states I/M/R/P (green straight, red folded).
- Top right: miniature screen. Red is the raw position, green the cursor. It also works while
  paused, so you can judge tracking before letting it move the cursor.

### Drum sounds

Both drum modes share three sound kits. Press 1-3 in the drum window to switch, or start with `--kit`:

| Key | Kit | Sound |
|---|---|---|
| 1 | `arena_rock` | Late-1980s stadium rock: deep snare and toms in a big gated room |
| 2 | `modern_rock` | Around-2000 nu metal: dry and tight, clicky kick, high cracking snare |
| 3 | `synth` | Generated in code |

The rock kits need a one-time download of free recordings:

```powershell
.venv\Scripts\python main.py --download-sounds
```

The recordings are GMRockKit by Glen MacArthur and Sebastian Moors, from the
[Hydrogen](https://github.com/hydrogen-music/hydrogen) drum machine (GPL). They are not included in this
repository. Both kits use the same recordings; tuning, equalisation, compression and room are applied in
`drums/soundkits.py`, where each drum can be adjusted.

### Full-body drum kit

```powershell
.venv\Scripts\python main.py --body-drums
```

Sit on a chair 2-3 m from the laptop, facing it, with head, hands and feet in the picture. Sit still for
two seconds with your hands down; the kit appears around you. Then play as on a real kit:

- **Hands:** strike down and stop at the drum. Left to right on screen: hi-hat, crash, snare (low), two
  toms, second crash, floor tom (low), ride.
- **Right foot:** lift the toes and press down for the kick. **Left foot:** hi-hat.
- **Moved your chair?** Hold both hands above your head for 1.5 s to place the kit again.

There is no drum surface in the air, so a hit is the moment a fast downward stroke stops; the nearest
drum sounds. The camera cannot measure depth, so drums are told apart by left/right and height only.
Positions and sensitivity are in `config.yaml` under `body_drums`. Set `left_handed: true` to mirror it.

### Finger drums

```powershell
.venv\Scripts\python main.py --drums
```

Strike down through a pad with the index finger of either hand; a faster strike is louder. Left to
right: crash, hi-hat, snare, kick, tom, floor tom. Press Esc to quit. Quit the normal mode first, as only
one program can use the camera. Drum mode never controls the mouse.

Pads, sensitivity and volume are in `config.yaml`
under `drums`. If drums sound early or late, change `drums.lookahead_s`. Avoid Bluetooth headphones:
they add a long delay.

### Log

Each run is logged to `data/airtouch.log`: timings, actions, and every gesture with its closest pinch
distances. It contains no images. Set `perf.log_file` to `""` to turn it off.

### Tuning

All settings are in `config.yaml`, with comments. For the cursor:

- Shakes when you hold still: lower `filter.beta` first, then `filter.min_cutoff` (hand tremor has enough
  speed to trigger the fast-movement response).
- Trails behind fast movements: raise `filter.beta`.
- Too sensitive: calibrate a larger region.

For gestures (compare with the bars in the debug window):

- Pinches are missed: raise `gestures.pinch_close`. Unwanted pinches: lower it.
- Cursor still moves when you pinch: lower `gestures.freeze_speed`.
- Cursor sticks while pointing: raise `gestures.freeze_speed`.
- Clicks turn into drags: raise `gestures.drag_threshold`.

## Architecture

```
 camera thread          tracking thread                                        main thread
+--------------+      +--------------------------------------------------+    +------------+
| webcam read  |----->| HandLandmarker -> gestures -> pointer             |--->| debug view |
| + mirror     |newest|                                        |          |new-|            |
+--------------+frame |                                        v          |est +------------+
                      |                              SafeMouse -> cursor  |
 hotkey thread        +-------------------------------^------------------+
+--------------+   kill (direct), pause, calibrate    |
| global keys  |--------------------------------------+
+--------------+
```

- Stages pass data through a one-item mailbox (`latest.py`), not a queue, so a slow stage skips old
  frames instead of adding delay.
- `input/pointer.py` maps the fingertip to the screen, smooths it and applies the freeze.
- `SafeMouse` is the only route to the mouse. It starts disabled; the kill switch or a tracking failure
  disables it permanently. Disabling it also releases a held button, so a drag cannot get stuck.
- The calibrated region can be any convex quadrilateral; a perspective transform maps it to the screen.

| Path | Purpose |
|---|---|
| `main.py`, `pipeline.py` | Startup and shutdown; state and per-frame processing |
| `config.yaml`, `config.py` | Settings; strict typed loading |
| `capture/camera.py` | Capture thread, reconnection, camera report |
| `tracking/` | MediaPipe wrappers for hands and body |
| `input/gestures.py` | Hand measurement and gesture state machine |
| `input/pointer.py` | Freeze, absolute and relative movement |
| `input/` (rest) | Filter, mapping, calibration, hotkeys, mouse |
| `ui/debug_view.py` | Debug window |
| `drums/` | Finger pads and full-body kit: strike detection, sounds, playback |
| `latest.py`, `perf.py` | Newest-value mailbox; timing statistics |

## Results so far

Intel i7-1185G7, CPU only, 1280x720:

| Measurement | Result |
|---|---|
| Camera | 30 fps |
| Tracking rate, live webcam | 30 fps |
| Frame received to processing finished, live webcam, paused | 13-24 ms median, 22-49 ms 95th percentile |
| Same, sample hand photo with simulated motion and noise | 11 ms median, 12 ms 95th percentile |

Click error in simulation (synthetic hand with tremor; 40 pinches at each of four speeds from 0.1 to
0.6 s; exaggerated fingertip movement):

| | Median error | Clicks per pinch |
|---|---|---|
| Without freeze | 286-374 px | 1 |
| With freeze | 2 px (worst 9 px) | 1 |

These are not measurements with a real hand; those come with the Fitts' law test in Phase 3.

Latency is measured from when the frame reaches the program. It excludes camera exposure and transfer,
the lag added by smoothing, and the display, so the delay you feel is longer.

## Known limits

- Windows only, primary monitor only.
- One hand at a time. The cursor follows any hand whose index finger is not folded.
- Windows blocks simulated clicks in programs running as administrator, unless AirTouch is too.
- MediaPipe prints a `NORM_RECT without IMAGE_DIMENSIONS` warning at startup. In a comparison of
  widescreen and square-padded frames with the hand tilted up to 60 degrees, landmarks agreed to
  within 0.1 pixel on average, so it can be ignored.

## Licence

The code is under the [MIT licence](LICENSE). The MediaPipe models and the GPL-licensed drum recordings are
downloaded separately during setup and are not part of this repository.
