"""
Converts a locally-downloaded HaGRID dataset into VisionCtrl's training
format: data/static/<gesture_label>.npy, each a (N, 53) float32 array of
build_feature_vector() outputs — same format tools/collect_static_data.py
produces, so train_static_gesture.py needs no changes.

Why this exists instead of training on raw HaGRID images directly: the
live pipeline classifies *MediaPipe landmark features*, not raw pixels
(see features.py) — so the model has to be trained on the same
representation it sees at inference time. This script runs MediaPipe
Hands (static_image_mode=True, since these are independent photos, not
a tracked video sequence) over each HaGRID image and extracts that
feature vector, discarding the image itself.

--------------------------------------------------------------------------
GETTING HAGRID (do this yourself — not reachable from this environment):
--------------------------------------------------------------------------
  Full dataset (700GB+):   https://github.com/hukenovs/hagrid  (README has
                            per-class download links)
  Also mirrored on Kaggle: https://www.kaggle.com/datasets/kapitanov/hagrid

  You almost certainly want a SUBSET, not the full 700GB — pass
  --max-per-class (e.g. 400-600) below regardless of how much you
  downloaded; MediaPipe extraction is the slow part, not disk space.

  Expected folder layout after download (this is HaGRID's native layout):
      hagrid_dataset/
        call/       *.jpg
        fist/       *.jpg
        like/       *.jpg
        ok/         *.jpg
        one/        *.jpg
        palm/       *.jpg
        peace/      *.jpg
        rock/       *.jpg
        stop/       *.jpg
        two_up/     *.jpg
        no_gesture/ *.jpg
        ... (18 classes total in HaGRID v1, 33 in v2 — this script only
             looks for the classes it has a mapping for below)

--------------------------------------------------------------------------
USAGE:
--------------------------------------------------------------------------
    python tools/prepare_hagrid.py \
        --hagrid-dir /path/to/hagrid_dataset \
        --out data/static \
        --max-per-class 500

Then train as usual:
    python train_static_gesture.py --data-dir data/static --epochs 60

--------------------------------------------------------------------------
CLASS MAPPING (HaGRID -> VisionCtrl's src/config.STATIC_GESTURES):
--------------------------------------------------------------------------
HaGRID has no direct equivalent of a few VisionCtrl classes (notably
'pinch' as a continuous thumb-index-touch gesture, and 'thumbs_up' is
approximated by 'like'). Gaps are listed at the end of the run — the
rule-based classifier (src/rule_classifier.py) already covers 'pinch'
well via direct distance thresholding, so training data for it is
optional, not required, for a usable system. For best results, top up
any sparse/missing classes with ~50-100 of your own samples via
tools/collect_static_data.py before training.
"""
import argparse
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import build_feature_vector
from src.hand_tracker import HandTracker
from src import config as cfg

# HaGRID folder name -> VisionCtrl static gesture label.
# Folders not listed here are ignored.
HAGRID_TO_VISIONCTRL = {
    "fist": "fist",
    "palm": "open_palm",
    "stop": "open_palm",
    "stop_inverted": "open_palm",
    "peace": "peace",
    "peace_inverted": "peace",
    "two_up": "two_finger",
    "two_up_inverted": "two_finger",
    "one": "point",
    "like": "thumbs_up",
    "rock": "rock_sign",
    "ok": "ok_sign",
    "no_gesture": "neutral",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def find_images(class_dir: str) -> list:
    return [
        os.path.join(class_dir, f)
        for f in os.listdir(class_dir)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hagrid-dir", required=True, help="Path to downloaded HaGRID root (contains per-class folders)")
    parser.add_argument("--out", default="data/static")
    parser.add_argument("--max-per-class", type=int, default=500, help="Cap samples per VisionCtrl label (across merged HaGRID folders)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    if not os.path.isdir(args.hagrid_dir):
        print(f"ERROR: {args.hagrid_dir} does not exist or is not a directory.")
        sys.exit(1)

    # Group HaGRID source folders by target VisionCtrl label, so e.g.
    # 'stop' and 'palm' both feed into open_palm.npy.
    label_to_source_dirs = defaultdict(list)
    for hagrid_name, vc_label in HAGRID_TO_VISIONCTRL.items():
        candidate = os.path.join(args.hagrid_dir, hagrid_name)
        if os.path.isdir(candidate):
            label_to_source_dirs[vc_label].append(candidate)

    if not label_to_source_dirs:
        print(
            "No matching HaGRID class folders found under "
            f"{args.hagrid_dir}. Expected folder names like "
            f"{list(HAGRID_TO_VISIONCTRL.keys())}."
        )
        sys.exit(1)

    # mode="image" is important here: these are independent photos, not a
    # video stream, so MediaPipe should run full detection per-image
    # rather than relying on inter-frame tracking / timestamp ordering.
    hand_tracker = HandTracker(max_num_hands=1, detection_confidence=0.5, mode="image")

    covered_classes = set(label_to_source_dirs.keys())
    missing_classes = set(cfg.STATIC_GESTURES) - covered_classes

    print(f"Target labels found in HaGRID dir: {sorted(covered_classes)}")
    if missing_classes:
        print(f"Not covered by HaGRID mapping (leave rule-fallback or self-collect): {sorted(missing_classes)}")
    print()

    for vc_label, source_dirs in label_to_source_dirs.items():
        all_images = []
        for d in source_dirs:
            all_images.extend(find_images(d))
        random.shuffle(all_images)
        all_images = all_images[: args.max_per_class]

        print(f"[{vc_label}] processing {len(all_images)} images from {source_dirs} ...")
        features = []
        for i, img_path in enumerate(all_images):
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            observations = hand_tracker.process(frame)
            if not observations:
                continue
            features.append(build_feature_vector(observations[0].landmarks_norm))

            if (i + 1) % 100 == 0:
                print(f"    {i + 1}/{len(all_images)}  (hand found in {len(features)})")

        if not features:
            print(f"    WARNING: no hands detected in any '{vc_label}' image — skipping.")
            continue

        out_path = os.path.join(args.out, f"{vc_label}.npy")
        arr = np.stack(features)
        # Merge with any existing samples (e.g. from collect_static_data.py)
        if os.path.exists(out_path):
            existing = np.load(out_path)
            arr = np.concatenate([existing, arr], axis=0)
        np.save(out_path, arr)
        print(f"    saved {len(arr)} total samples -> {out_path}\n")

    hand_tracker.close()
    print("Done. Missing classes (if any) can be topped up with tools/collect_static_data.py, then run train_static_gesture.py.")


if __name__ == "__main__":
    main()
