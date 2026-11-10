"""
Collects labeled training samples for the static-gesture MLP.

Usage:
    python tools/collect_static_data.py --label pinch --out data/static

Press SPACE to capture a frame's feature vector under the current label,
'n' to move to entering a new label, 'q' to quit. Samples are appended to
data/static/<label>.npy as a growing (N, 53) array.

Collect ~150-300 samples per gesture across varied hand positions,
distances, and lighting for a robust MLP — the geometric-rule fallback
means the system runs fine before you've done this, but the MLP
generalizes better once trained.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import build_feature_vector
from src.hand_tracker import HandTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Gesture label, e.g. 'pinch'")
    parser.add_argument("--out", default="data/static")
    parser.add_argument("--camera-index", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{args.label}.npy")
    samples = list(np.load(out_path)) if os.path.exists(out_path) else []

    cap = cv2.VideoCapture(args.camera_index)
    tracker = HandTracker(max_num_hands=1)

    print(f"Collecting for label '{args.label}'. SPACE=capture, Q=quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)

            if hands:
                for (x, y) in hands[0].landmarks_px:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)

            cv2.putText(
                frame, f"label={args.label}  n={len(samples)}  SPACE=capture Q=quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )
            cv2.imshow("Collect", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" ") and hands:
                feat = build_feature_vector(hands[0].landmarks_norm)
                samples.append(feat)
                np.save(out_path, np.stack(samples))
            elif key == ord("q"):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print(f"Saved {len(samples)} samples to {out_path}")


if __name__ == "__main__":
    main()
