# VisionCtrl

Real-time, touchless vision-based Human-Computer Interaction system. A webcam
feed drives hand and face tracking (MediaPipe Tasks API), gesture classification
(geometric rules + trainable PyTorch MLP/GRU), distance-aware pointer control,
calibrated distance-based volume mode, and calibrated 2D geometric head-tilt angle control
— translated into OS-level mouse, scroll, volume, and media actions.

## Architecture

```
Camera → Hand/Face Detection → Landmark Extraction → Feature Vector (53-d)
        → Static Gesture (MLP, rule-fallback) ─┐
        → Dynamic Gesture (GRU over 30 frames) ─┼→ Temporal Validation → Action Dispatch → OS + HUD
        → Geometric Head Tilt Vector          ─┘
```

| Module | Responsibility |
|---|---|
| `src/hand_tracker.py` | MediaPipe Hands wrapper → scale-invariant landmarks |
| `src/face_distance.py` | Face Mesh, pinhole-model distance estimate, top-of-head & neck points |
| `src/features.py` | Landmark → 53-d normalized feature vector (shared by MLP & GRU) |
| `src/rule_classifier.py` | Zero-training-data geometric gesture classifier (cold-start fallback) |
| `src/models.py` | `StaticGestureMLP`, `DynamicGestureGRU` (PyTorch) |
| `src/gesture_classifier.py` | Static gesture inference — trained MLP if available, else rules |
| `src/dynamic_gesture.py` | Rolling-window buffer + GRU inference for swipes/waves/circles |
| `src/gesture_validation.py` | Confidence + stability + cooldown state machine (anti-jitter) |
| `src/head_yaw_gesture.py` | Calibrated 2D head-tilt vector geometry & 2s wall-clock hold state machine |
| `src/volume_control.py` | Scale-invariant 3D landmark volume calibration & state machine |
| `src/filters.py` | One Euro Filter for pointer & volume smoothing |
| `src/pointer_control.py` | Landmark → screen coords, active-region mapping, cursor drive |
| `src/actions.py` | Click, scroll, volume (macOS/Win/Linux), media keys, app-open |
| `src/overlay.py` | Real-time HUD & vector visualizations (head tilt, volume points) |
| `main.py` | Orchestrates the full pipeline |

## Setup & Quickstart

One-command setup and launch:

```bash
bash run.sh
```

`run.sh` is completely self-contained:
1. Automatically creates a project-local virtual environment (`.venv/`) if absent.
2. Verifies and installs runtime dependencies from `requirements.txt`.
3. Downloads missing MediaPipe Task model files (`hand_landmarker.task`, `face_landmarker.task`) into `models/`.
4. Launches `main.py` forwarding command-line arguments.

### Flags & Modes

```bash
bash run.sh                 # live computer control
bash run.sh --dry-run       # full pipeline demo (logs actions without moving cursor / changing OS volume)
bash run.sh --debug         # display landmark coordinates, vectors, and volume telemetry
bash run.sh --no-window     # headless mode for performance benchmarking
```

### Keyboard Controls

- **`c`**: Launch 3-stage **Head-Tilt Calibration** (Neutral $\rightarrow$ Right $\rightarrow$ Left), automatically followed by Volume Calibration.
- **`v`**: Launch 2-stage **Volume Calibration** (Minimum separation 0% $\rightarrow$ Maximum separation 100%).
- **`q`**: Quit application cleanly.

**macOS Note:** Grant Camera and Accessibility permissions to your terminal app in *System Settings $\rightarrow$ Privacy & Security*.

## Calibrated Systems

### 1. Geometric Head-Tilt Angle System (`c` key)
Uses 2D facial vector geometry (forehead landmark `#10` to chin landmark `#152`). Tilting head left/right relative to calibrated neutral angle arms a 2.0-second continuous wall-clock hold timer to switch macOS Spaces left or right.

### 2. Calibrated Distance-Based Volume Mode (`v` key)
Pinching thumb (`#4`) and index finger (`#8`) continuously for 2.0 seconds enters **Volume Mode**.
- Scale-invariant 3D MediaPipe landmark distance controls system volume continuously from 0% to 100%.
- Volume mode exits cleanly upon pinch release or performing a `thumbs_up` gesture.
- While in volume mode, one-shot gesture dispatches (clicks, app closing) are suppressed.

## Training

### Static Gesture MLP

```bash
# Option A: Self-collected samples
python tools/collect_static_data.py --label pinch --out data/static
bash train.sh --data-dir data/static --epochs 60

# Option B: HaGRID subset
python tools/prepare_hagrid.py --hagrid-dir /path/to/hagrid --out data/static --max-per-class 500
bash train.sh --data-dir data/static --epochs 60
```

### Dynamic Gesture GRU

```bash
bash train_dynamic.sh --data-dir data/dynamic --epochs 60
```

`main.py` auto-detects `models/static_gesture_mlp.pt` and `models/dynamic_gesture_gru.pt` on startup.

## Testing

```bash
pytest tests/ -v
```

Runs 25 automated camera-free unit tests covering vector geometry, distance calculation, state machines, filters, and volume linear interpolation.

## Known Limitations

- Requires single-person camera visibility and adequate lighting.
- Hand tracking relies on unoccluded MediaPipe landmark detection.
