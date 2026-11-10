"""
VisionCtrl — real-time vision-based HCI pipeline entry point.

Pipeline: Camera -> Hand/Face Detection -> Landmark Extraction ->
          Gesture Recognition (static MLP + dynamic GRU + head pose) ->
          Temporal Validation -> Action Dispatch -> Visual Feedback

Run:
    python main.py                  # live pointer/click control
    python main.py --dry-run        # runs full pipeline, logs actions, never touches OS input
    python main.py --no-window      # headless (no cv2.imshow), for perf testing
"""
import argparse
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from src import config as cfg
from src.actions import ActionExecutor
from src.dynamic_gesture import DynamicGestureRecognizer
from src.face_distance import FaceDistanceTracker, classify_head_gesture, estimate_head_pose
from src.features import build_feature_vector, normalize_landmarks, pinch_distance, finger_extension_flags
from src.filters import OneEuroFilter
from src.gesture_classifier import StaticGestureClassifier
from src.gesture_validation import GestureStateMachine
from src.hand_tracker import HandTracker
from src.head_yaw_gesture import (
    CALIB_FILE, CalibrationResult, HeadYawGesture,
    load_calibration, run_calibration, save_calibration,
)
from src.overlay import HUDState, draw_hand_landmarks, draw_hud, draw_head_tilt_visualization, draw_volume_visualization
from src.pointer_control import PointerController
from src.volume_control import (
    VOLUME_CALIB_FILE, VolumeCalibrationResult, VolumeModeManager,
    compute_normalized_thumb_index_distance, compute_thumb_index_pixel_coords,
    load_volume_calibration, run_volume_calibration, save_volume_calibration
)


def open_camera_stream(requested_idx: Optional[int] = None, max_index: int = 5) -> Tuple[cv2.VideoCapture, int]:
    """Scan camera indices and return the open VideoCapture instance and index.
    Reuses the active VideoCapture directly to prevent duplicate AVFoundation
    session allocations on macOS.
    """
    if requested_idx is not None:
        cap = cv2.VideoCapture(requested_idx)
        if cap.isOpened():
            print(f"[VisionCtrl] Using requested camera index {requested_idx}.")
            return cap, requested_idx

    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        # Read a few frames to test feed
        frame = None
        for _ in range(5):
            ok, frame = cap.read()
        if ok and frame is not None and np.mean(frame) > 5:
            print(f"[VisionCtrl] Using camera index {idx} (first real camera found).")
            return cap, idx
        cap.release()

    print("[VisionCtrl] Warning: defaulting to camera index 0.")
    return cv2.VideoCapture(0), 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionCtrl real-time gesture HCI")
    parser.add_argument("--dry-run", action="store_true", help="Never send OS input; log actions instead.")
    parser.add_argument("--no-window", action="store_true", help="Run headless, no cv2.imshow window.")
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--debug", action="store_true", help="Enable debug/calibration overlay on camera feed.")
    return parser.parse_args()


def main():
    args = parse_args()
    app_cfg = cfg.AppConfig()

    cap, camera_idx = open_camera_stream(args.camera_index)
    app_cfg.camera_index = camera_idx
    dry_run = args.dry_run or app_cfg.dry_run

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, app_cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, app_cfg.frame_height)
    if not cap.isOpened():
        print(f"\n[VisionCtrl Startup Error] Could not open camera index {camera_idx}.")
        print("Check camera connection / Privacy & Security permissions.")
        return

    hand_tracker = HandTracker(
        max_num_hands=app_cfg.max_num_hands,
        detection_confidence=app_cfg.detection_confidence,
        tracking_confidence=app_cfg.tracking_confidence,
    )
    face_tracker = FaceDistanceTracker(app_cfg.distance)
    static_classifier = StaticGestureClassifier(model_dir=app_cfg.model_dir)
    dynamic_recognizer = DynamicGestureRecognizer(
        model_dir=app_cfg.model_dir, seq_len=app_cfg.validation.dynamic_window_frames
    )
    state_machine = GestureStateMachine(app_cfg.validation)
    pointer = PointerController(app_cfg.pointer, dry_run=dry_run)
    actions = ActionExecutor(app_cfg.volume, dry_run=dry_run)

    if not static_classifier.using_trained_model:
        print(
            "[VisionCtrl] No trained static-gesture checkpoint found in "
            f"'{app_cfg.model_dir}/' — using geometric rule-based fallback. "
            "See train_static_gesture.py once you've collected data."
        )

    # ── Head-yaw calibration setup ───────────────────────────────────────────
    yaw_cfg = app_cfg.head_yaw
    # Propagate distance thresholds so the yaw distance gate matches the pipeline.
    yaw_cfg.min_distance_cm = app_cfg.distance.near_threshold_cm
    yaw_cfg.max_distance_cm = app_cfg.distance.far_threshold_cm

    head_yaw_gesture: Optional[HeadYawGesture] = None
    if app_cfg.enable_head_pose:
        saved_cal = load_calibration(CALIB_FILE)
        if saved_cal is not None:
            head_yaw_gesture = HeadYawGesture(yaw_cfg, saved_cal)
            print(
                f"[YawCalib] Loaded calibration — "
                f"neutral_v=({saved_cal.neutral_vx:.2f}, {saved_cal.neutral_vy:.2f})  "
                f"right={saved_cal.right_threshold_deg:+.1f}\u00b0  "
                f"left={saved_cal.left_threshold_deg:+.1f}\u00b0"
            )
        else:
            print("[VisionCtrl] No yaw calibration found — press 'c' to calibrate.")

    calibration_active: bool = False   # True while manual yaw calibration is running;
                                       # suspends all gesture dispatch to prevent
                                       # head_shake/nod/hand actions firing during capture
    prev_time = time.monotonic()
    current_action_label = "idle"
    quit_hold_start: Optional[float] = None
    volume_hold_start: Optional[float] = None

    # Continuous / distance-based gesture states
    is_dragging = False

    vol_cfg = app_cfg.volume
    saved_vol_cal = load_volume_calibration(VOLUME_CALIB_FILE)
    if saved_vol_cal is not None:
        print(
            f"[VolumeCalib] Loaded calibration — "
            f"min={saved_vol_cal.volume_min_distance:.2f}  "
            f"max={saved_vol_cal.volume_max_distance:.2f}"
        )
    else:
        print("[VisionCtrl] No volume calibration found — press 'v' or 'c' to calibrate.")

    volume_manager = VolumeModeManager(vol_cfg, saved_vol_cal)

    FACE_TRACKING_STRIDE = 3
    frame_counter: int = 0
    cached_face_obs = None
    cached_pose = None

    # ── Calibration Helper Functions ──────────────────────────────────────────
    def _wait_key_calib() -> int:
        return cv2.waitKey(30) & 0xFF

    def _flush_keys() -> None:
        for _ in range(20):
            if cv2.waitKey(1) == -1:
                break

    def _do_volume_calibration():
        nonlocal calibration_active
        print("[VolumeCalib] Starting volume calibration…")
        calibration_active = True

        def _next_hand():
            ok2, cal_frame = cap.read()
            if not ok2:
                return None
            cal_frame = cv2.flip(cal_frame, 1)
            h_list = hand_tracker.process(cal_frame)
            return h_list[0].landmarks_norm if h_list else None

        def _render_vol_calib(overlay_text: str, hand_landmarks=None) -> None:
            ok2, cal_frame = cap.read()
            if not ok2:
                return
            cal_frame = cv2.flip(cal_frame, 1)
            if hand_landmarks is not None:
                t_px, i_px = compute_thumb_index_pixel_coords(
                    hand_landmarks, cal_frame.shape[1], cal_frame.shape[0]
                )
                d_norm = compute_normalized_thumb_index_distance(hand_landmarks)
                cal_frame = draw_volume_visualization(cal_frame, t_px, i_px, d_norm, 0.0)
            h2, w2 = cal_frame.shape[:2]
            panel = cal_frame.copy()
            cv2.rectangle(panel, (0, 0), (w2, 220), (15, 15, 15), -1)
            cal_frame = cv2.addWeighted(panel, 0.70, cal_frame, 0.30, 0)
            for li, line in enumerate(overlay_text.split("\n")):
                cv2.putText(
                    cal_frame, line.strip(),
                    (18, 36 + li * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                    (220, 220, 220), 1, cv2.LINE_AA,
                )
            cv2.imshow("VisionCtrl", cal_frame)

        try:
            new_vol_cal = run_volume_calibration(
                vol_cfg,
                _next_hand,
                _render_vol_calib,
                _wait_key_calib,
                _flush_keys,
            )
        finally:
            calibration_active = False

        if new_vol_cal is not None:
            save_volume_calibration(new_vol_cal, VOLUME_CALIB_FILE)
            volume_manager.apply_calibration(new_vol_cal)
            print(
                f"[VolumeCalib] Saved — min={new_vol_cal.volume_min_distance:.2f} "
                f"max={new_vol_cal.volume_max_distance:.2f}"
            )
        else:
            print("[VolumeCalib] Calibration aborted — previous volume calibration unchanged.")

    def _do_head_yaw_calibration():
        nonlocal calibration_active, head_yaw_gesture
        print("[YawCalib] Starting manual calibration…")
        calibration_active = True

        def _next_obs():
            ok2, cal_frame = cap.read()
            if not ok2:
                return None
            cal_frame = cv2.flip(cal_frame, 1)
            return face_tracker.process(cal_frame)

        def _render_calib(overlay_text: str, top_p=None, neck_p=None, neutral_v=None) -> None:
            ok2, cal_frame = cap.read()
            if not ok2:
                return
            cal_frame = cv2.flip(cal_frame, 1)
            if top_p is not None and neck_p is not None:
                cal_frame = draw_head_tilt_visualization(cal_frame, top_p, neck_p, neutral_v)
            h2, w2 = cal_frame.shape[:2]
            panel = cal_frame.copy()
            cv2.rectangle(panel, (0, 0), (w2, 220), (15, 15, 15), -1)
            cal_frame = cv2.addWeighted(panel, 0.70, cal_frame, 0.30, 0)
            for li, line in enumerate(overlay_text.split("\n")):
                cv2.putText(
                    cal_frame, line.strip(),
                    (18, 36 + li * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                    (220, 220, 220), 1, cv2.LINE_AA,
                )
            cv2.imshow("VisionCtrl", cal_frame)

        try:
            new_cal = run_calibration(
                yaw_cfg,
                _next_obs,
                _render_calib,
                _wait_key_calib,
                _flush_keys,
            )
        finally:
            calibration_active = False

        if new_cal is not None:
            save_calibration(new_cal, CALIB_FILE)
            if head_yaw_gesture is None:
                head_yaw_gesture = HeadYawGesture(yaw_cfg, new_cal)
            else:
                head_yaw_gesture.apply_calibration(new_cal)
            print(
                f"[YawCalib] Saved — "
                f"neutral_v=({new_cal.neutral_vx:.2f}, {new_cal.neutral_vy:.2f})  "
                f"right={new_cal.right_threshold_deg:+.1f}\u00b0  "
                f"left={new_cal.left_threshold_deg:+.1f}\u00b0"
            )
            time.sleep(0.5)
            _do_volume_calibration()
        else:
            print("[YawCalib] Calibration aborted — previous calibration unchanged.")

    is_dragging = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            hands = hand_tracker.process(frame)
            frame_counter += 1
            if app_cfg.enable_head_pose:
                if frame_counter % FACE_TRACKING_STRIDE == 0 or cached_face_obs is None:
                    cached_face_obs = face_tracker.process(frame)
                    cached_pose = estimate_head_pose(cached_face_obs, frame.shape[1], frame.shape[0]) if cached_face_obs is not None else None
            face_obs = cached_face_obs
            pose = cached_pose

            now = time.monotonic()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            hud = HUDState(fps=1.0 / dt)

            sensitivity = 1.0
            if face_obs is not None:
                hud.face_detected = True
                hud.distance_cm = face_obs.distance_cm
                sensitivity = face_tracker.sensitivity_multiplier(face_obs.distance_cm)

                if app_cfg.enable_head_pose and not calibration_active and head_yaw_gesture is not None:
                    yaw_action, yaw_hud = head_yaw_gesture.update(
                        face_obs.top_head_px, face_obs.neck_px, distance_cm=face_obs.distance_cm
                    )
                    if yaw_action == "right":
                        current_action_label = "spaces_right"
                        actions.spaces_right()
                    elif yaw_action == "left":
                        current_action_label = "spaces_left"
                        actions.spaces_left()
                    elif yaw_hud.label:
                        current_action_label = yaw_hud.label

                    hud.tilt_angle_deg     = yaw_hud.head_angle_deg
                    hud.tilt_direction     = yaw_hud.direction
                    hud.tilt_threshold_deg = yaw_hud.threshold_deg
                    hud.tilt_state         = yaw_hud.state
                    hud.yaw_dwell_label    = yaw_hud.label
                    hud.yaw_dwell_progress = yaw_hud.progress

                    frame = draw_head_tilt_visualization(
                        frame, face_obs.top_head_px, face_obs.neck_px, yaw_hud.neutral_v
                    )

            # ── Volume Mode State Machine Update ──
            hand_raw_lm = hands[0].landmarks_norm if hands and not calibration_active else None
            curr_gest = hud.gesture if hands and not calibration_active else "none"
            curr_conf = hud.confidence if hands and not calibration_active else 0.0

            vol_val, vol_telemetry = volume_manager.update(
                hand_raw_lm, curr_gest, curr_conf, frame.shape[1], frame.shape[0]
            )

            hud.vol_mode_active = vol_telemetry.active
            hud.vol_mode_state = vol_telemetry.state
            hud.vol_mode_dist = vol_telemetry.distance
            hud.vol_mode_pct = vol_telemetry.volume_percent

            if vol_val is not None:
                actions.set_volume(vol_val)
                hud.volume_percent = vol_val

            if vol_telemetry.active or vol_telemetry.state in ("PINCH_HOLD", "VOLUME_ACTIVE"):
                frame = draw_volume_visualization(
                    frame,
                    vol_telemetry.thumb_px,
                    vol_telemetry.index_px,
                    vol_telemetry.distance,
                    vol_telemetry.volume_percent
                )
                if vol_telemetry.active:
                    current_action_label = f"volume_control: {vol_telemetry.volume_percent:.0f}%"

            if hands and not calibration_active:
                hud.hand_detected = True
                hand = hands[0]

                norm = normalize_landmarks(hand.landmarks_norm)
                feat = build_feature_vector(hand.landmarks_norm)
                ext = finger_extension_flags(norm)
                index_ext = ext[1]

                dist_index = float(np.linalg.norm(norm[cfg.THUMB_TIP][:2] - norm[cfg.INDEX_TIP][:2]))
                dist_middle = float(np.linalg.norm(norm[cfg.THUMB_TIP][:2] - norm[cfg.MIDDLE_TIP][:2]))

                gesture, confidence = static_classifier.classify(hand.landmarks_norm, feat=feat)
                hud.gesture = gesture
                hud.confidence = confidence

                if app_cfg.enable_dynamic_gestures:
                    dynamic_recognizer.push_frame(hand.landmarks_norm, feat=feat)
                    dyn_result = dynamic_recognizer.try_classify()
                    if dyn_result:
                        gesture, confidence = dyn_result
                        hud.gesture = gesture
                        hud.confidence = confidence

                if args.debug:
                    frame = draw_hand_landmarks(frame, hand.landmarks_px, debug=True, raw_dist=dist_index, vol_pct=vol_telemetry.volume_percent)
                else:
                    frame = draw_hand_landmarks(frame, hand.landmarks_px, debug=False)

                if not volume_manager.is_active:
                    if is_dragging:
                        if dist_middle >= 0.35:
                            is_dragging = False
                            actions.mouse_up()
                    else:
                        if dist_middle < 0.22 and index_ext:
                            is_dragging = True
                            actions.mouse_down()

                if not volume_manager.is_active and not is_dragging:
                    event = state_machine.update(gesture, confidence)
                    continuous_point = state_machine.is_continuous_gesture_active("point")
                    if continuous_point:
                        index_tip = hand.landmarks_norm[cfg.INDEX_TIP][:2]
                        pointer.move_to(float(index_tip[0]), float(index_tip[1]), sensitivity=sensitivity)
                        hud.pointer_active = True
                        current_action_label = "move_pointer"

                    if event:
                        if event.gesture == "fist":
                            current_action_label = "select"
                            actions.click()
                        elif event.gesture == "open_palm":
                            current_action_label = "open_app"
                            actions.open_selected()
                        elif event.gesture == "thumbs_down":
                            current_action_label = "close_window"
                            actions.close_window()
                        elif event.gesture == "swipe_left":
                            current_action_label = "nav_back"
                            actions.nav_back()
                        elif event.gesture == "swipe_right":
                            current_action_label = "nav_forward"
                            actions.nav_forward()

                    continuous_cross = state_machine.is_continuous_gesture_active("finger_cross")
                    if continuous_cross:
                        if quit_hold_start is None:
                            quit_hold_start = now
                        elapsed_quit = now - quit_hold_start
                        if elapsed_quit >= cfg.QUIT_HOLD_SECONDS:
                            current_action_label = "quit_app"
                            actions.quit_app()
                            quit_hold_start = None
                        else:
                            current_action_label = f"quit_hold ({elapsed_quit:.1f}s)"
                    else:
                        quit_hold_start = None
            else:
                pointer.tick_no_hand()
                quit_hold_start = None
                if is_dragging:
                    is_dragging = False
                    actions.mouse_up()
                if current_action_label.startswith("volume") or current_action_label.startswith("drag") or current_action_label.startswith("quit_hold"):
                    current_action_label = "idle"

            hud.current_action = current_action_label
            frame = draw_hud(frame, hud)

            if not args.no_window:
                cv2.imshow("VisionCtrl", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") and not calibration_active:
                    break
                elif key == ord("c") and not calibration_active and app_cfg.enable_head_pose:
                    _do_head_yaw_calibration()
                elif key == ord("v") and not calibration_active:
                    _do_volume_calibration()

    finally:
        cap.release()
        hand_tracker.close()
        face_tracker.close()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
