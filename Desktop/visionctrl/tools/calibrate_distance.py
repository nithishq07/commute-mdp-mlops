"""
One-time per-camera calibration for face-distance estimation.

Stand at a KNOWN distance from the camera (measure it with a tape
measure — e.g. exactly 60 cm) and run:

    python tools/calibrate_distance.py --known-distance-cm 60

This measures your face width in pixels at that distance and solves the
pinhole equation for focal length:

    f = (w_px * D_known) / W_real

Paste the printed value into DistanceConfig.focal_length_px in
src/config.py. Without this, distance numbers are a rough ballpark only.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.config import DistanceConfig
from src.face_distance import FaceDistanceTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--known-distance-cm", type=float, required=True)
    parser.add_argument("--known-face-width-cm", type=float, default=14.0)
    parser.add_argument("--camera-index", type=int, default=1)
    args = parser.parse_args()

    dist_cfg = DistanceConfig(known_face_width_cm=args.known_face_width_cm)
    tracker = FaceDistanceTracker(dist_cfg)
    cap = cv2.VideoCapture(args.camera_index)

    print(f"Stand exactly {args.known_distance_cm} cm from the camera. Press SPACE to sample, Q to quit.")
    samples = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            obs = tracker.process(frame)
            if obs:
                cv2.putText(frame, f"face_width_px={obs.face_width_px:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"samples={len(samples)}  SPACE=capture Q=finish", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Calibration", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and obs:
                samples.append(obs.face_width_px)
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()

    if not samples:
        print("No samples captured.")
        return

    avg_width_px = sum(samples) / len(samples)
    focal_length = (avg_width_px * args.known_distance_cm) / args.known_face_width_cm
    print(f"\nAverage face width: {avg_width_px:.2f} px over {len(samples)} samples")
    print(f"Computed focal_length_px = {focal_length:.2f}")
    print("Set this as DistanceConfig.focal_length_px in src/config.py")


if __name__ == "__main__":
    main()
