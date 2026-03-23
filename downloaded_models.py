"""
download_models.py — Run this ONCE before first use.

Downloads two ONNX models from the OpenCV model zoo:
  1. YuNet  — face detection  (~400 KB)
  2. SFace  — face recognition (~40 MB)

Usage:
    python download_models.py
"""

import urllib.request
import os
import sys

MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/"
        "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}

def download(name: str, url: str, dest_dir: str):
    dest = os.path.join(dest_dir, name)
    if os.path.isfile(dest):
        print(f"  [skip] {name} already exists ({os.path.getsize(dest)//1024} KB)")
        return
    print(f"  Downloading {name} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            downloaded = 0
            chunk = 65536
            while True:
                data = r.read(chunk)
                if not data:
                    break
                f.write(data)
                downloaded += len(data)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r    {pct:.1f}%  ({downloaded//1024} KB)", end="", flush=True)
            print(f"\r  [OK] {name} ({downloaded//1024} KB)            ")
    except Exception as e:
        print(f"\n  [FAIL] {name}: {e}")
        if os.path.isfile(dest):
            os.remove(dest)
        sys.exit(1)


if __name__ == "__main__":
    dest_dir = "models"
    os.makedirs(dest_dir, exist_ok=True)
    print(f"Downloading models to ./{dest_dir}/\n")
    for name, url in MODELS.items():
        download(name, url, dest_dir)
    print("\nAll models ready. Run: python main.py --video your_video.mp4 --display")