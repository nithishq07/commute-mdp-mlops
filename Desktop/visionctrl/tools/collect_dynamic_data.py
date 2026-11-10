"""
Collects sequence training samples for the dynamic-gesture GRU.

Usage:
    python tools/collect_dynamic_data.py --label swipe_left --out data/dynamic

Press 'r' to start recording. The tool will collect 30 consecutive frames where
the hand is detected, compile them into a (30, 53) array, and append it to
data/dynamic/<label>.npy as a growing (N, 30, 53) array.
Press 'q' to quit.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import build_feature_vector
from src.hand_tracker import HandTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Dynamic gesture label, e.g. 'swipe_left'")
    parser.add_argument("--out", default="data/dynamic")
    parser.add_argument("--camera-index", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{args.label}.npy")
    
    # Load existing samples if file exists
    if os.path.exists(out_path):
        samples = list(np.load(out_path))
        print(f"Loaded {len(samples)} existing samples from {out_path}")
    else:
        samples = []

    cap = cv2.VideoCapture(args.camera_index)
    tracker = HandTracker(max_num_hands=1)

    print(f"Collecting for dynamic label '{args.label}'. Press 'r' to record, 'q' to quit.")
    recording = False
    current_sequence = []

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

                if recording:
                    feat = build_feature_vector(hands[0].landmarks_norm)
                    current_sequence.append(feat)
                    if len(current_sequence) == 30:
                        samples.append(np.stack(current_sequence))
                        np.save(out_path, np.stack(samples))
                        print(f"Recorded sample {len(samples)} saved!")
                        recording = False
                        current_sequence = []
            else:
                if recording:
                    print("Hand lost! Recording discarded.")
                    recording = False
                    current_sequence = []

            # HUD UI
            status_text = f"label={args.label}  n={len(samples)}"
            if recording:
                status_text += f"  [RECORDING {len(current_sequence)}/30]"
                text_color = (0, 0, 255)
            else:
                status_text += "  [IDLE] Press 'r' to record"
                text_color = (255, 255, 255)

            cv2.putText(
                frame, status_text,
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2,
            )
            cv2.imshow("Collect Dynamic", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("r") and not recording:
                recording = True
                current_sequence = []
                print("Recording started...")
            elif key == ord("q"):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print(f"Finished. Total samples: {len(samples)} saved to {out_path}")


if __name__ == "__main__":
    main()
