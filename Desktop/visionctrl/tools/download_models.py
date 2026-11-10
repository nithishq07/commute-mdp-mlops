"""
Downloads the MediaPipe Tasks model bundles VisionCtrl needs
(hand_landmarker.task, face_landmarker.task) into models/.

Run this once after `pip install -r requirements.txt` and before anything
else — main.py, the data-collection tools, and prepare_hagrid.py all
require these files to exist.

    python tools/download_models.py

(Not runnable from a network-restricted sandbox — these are ~10-30MB
files hosted on Google's storage.googleapis.com model zoo, run this on
your own machine.)
"""
import os
import urllib.request

MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
}


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(out_dir, exist_ok=True)

    for filename, url in MODELS.items():
        out_path = os.path.join(out_dir, filename)
        if os.path.exists(out_path):
            print(f"[skip] {filename} already present")
            continue
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(url, out_path)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"  saved {out_path} ({size_mb:.1f} MB)")

    print("Done.")


if __name__ == "__main__":
    main()
