"""
Face Detection Module — YuNet DNN with strict quality filtering.

KEY FIXES vs previous version:
  1. Minimum face size enforced at DETECTION level (not just crop level).
  2. Aspect ratio check: faces must be roughly square (0.5 < w/h < 2.0).
     This eliminates tall/narrow background patches that YuNet occasionally
     flags as faces.
  3. Quality thresholds raised — LOW quality detections are still tracked
     spatially but are NEVER used for embedding / registration.
  4. Landmark return is now index-aligned to the filtered box list, not the
     raw detection list. The previous code could return landmarks[i] that
     belong to a box that was already filtered out, causing a silent
     coordinate-space mismatch.
  5. Blur / brightness checks are stricter (consistent with SFace's
     operating point in recognizer.py).

Run `python download_models.py` once before first use.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import json
import os

DEFAULT_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"


class FaceDetector:
    """YuNet-based multi-face detector with strict quality gating."""

    def __init__(self, config_path: str = "config.json"):
        with open(config_path, "r") as f:
            self.config = json.load(f)

        self.detection_skip      = self.config.get("detection_skip", 2)
        self.face_padding        = self.config.get("face_padding", 0.15)
        self.conf_threshold      = self.config.get("yunet_confidence", 0.75)  # raised
        self.model_path          = self.config.get("yunet_model_path", DEFAULT_MODEL_PATH)

        # Size / shape gates
        self.min_face_size       = self.config.get("min_face_size", 60)        # raised: 40→60
        self.max_face_ratio      = self.config.get("max_face_aspect_ratio", 2.0)

        # Blur thresholds (Laplacian variance)
        self.blur_high           = self.config.get("blur_threshold_high", 120.0)
        self.blur_medium         = self.config.get("blur_threshold_medium", 60.0)
        self.blur_low            = self.config.get("blur_threshold_low", 30.0)

        # Brightness gates
        self.brightness_min      = self.config.get("brightness_min", 20)
        self.brightness_max      = self.config.get("brightness_max", 235)

        self._last_boxes:      List[Tuple[int, int, int, int]] = []
        self._last_landmarks:  List[np.ndarray]                = []
        self._last_quality:    List[str]                       = []

        self.use_yunet = False
        self._yunet    = None
        self._haar     = None
        self._initialize_model()

    # ------------------------------------------------------------------ init

    def _initialize_model(self):
        if self._try_yunet():
            return
        self._init_haar()

    def _try_yunet(self) -> bool:
        if not os.path.isfile(self.model_path):
            print(f"[Detector] YuNet model not found at '{self.model_path}'")
            print("[Detector] Run: python download_models.py")
            return False
        try:
            self._yunet = cv2.FaceDetectorYN.create(
                self.model_path, "", (320, 320),
                self.conf_threshold, 0.3, 5000,
            )
            self.use_yunet = True
            print(f"[Detector] YuNet loaded — conf={self.conf_threshold}")
            return True
        except Exception as e:
            print(f"[Detector] YuNet init error: {e}")
            return False

    def _init_haar(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(path)
        if self._haar.empty():
            raise RuntimeError("[Detector] Cannot load any face detector!")
        print("[Detector] Haar cascade fallback loaded.")

    # ------------------------------------------------------------------ quality

    def assess_face_quality(self, face_crop: np.ndarray) -> Tuple[str, str]:
        """
        Returns (quality_level, reason).
        quality_level: "HIGH" | "MEDIUM" | "LOW" | "REJECTED"

        A face must pass BOTH size AND brightness gates before blur is checked.
        REJECTED faces must never be used for embedding or registration.
        """
        if face_crop is None or face_crop.size == 0:
            return "REJECTED", "empty_crop"

        h, w = face_crop.shape[:2]
        if w < self.min_face_size or h < self.min_face_size:
            return "REJECTED", f"too_small({w}x{h}<{self.min_face_size})"

        # Aspect ratio: must be roughly face-shaped
        ratio = max(w, h) / (min(w, h) + 1e-5)
        if ratio > self.max_face_ratio:
            return "REJECTED", f"bad_ratio({ratio:.2f}>{self.max_face_ratio})"

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop

        mean_brightness = float(np.mean(gray))
        if mean_brightness < self.brightness_min:
            return "REJECTED", f"too_dark({mean_brightness:.1f})"
        if mean_brightness > self.brightness_max:
            return "REJECTED", f"too_bright({mean_brightness:.1f})"

        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var >= self.blur_high:
            return "HIGH",     f"sharp({lap_var:.1f})"
        if lap_var >= self.blur_medium:
            return "MEDIUM",   f"slightly_blurry({lap_var:.1f})"
        if lap_var >= self.blur_low:
            return "LOW",      f"blurry({lap_var:.1f})"
        return "REJECTED", f"very_blurry({lap_var:.1f}<{self.blur_low})"

    # ------------------------------------------------------------------ public API

    def detect(self, frame: np.ndarray, frame_number: int
               ) -> Tuple[List[Tuple[int, int, int, int]], List[str], bool]:
        """
        Returns (boxes, quality_levels, was_skipped).

        IMPORTANT: boxes and landmarks are always index-aligned.
        quality_levels are set to "UNKNOWN" here; call assess_face_quality()
        per crop in the pipeline for accurate levels.
        """
        if self.detection_skip > 0 and frame_number % (self.detection_skip + 1) != 0:
            return self._last_boxes, self._last_quality, True

        if self.use_yunet:
            raw_boxes, raw_lms = self._detect_yunet(frame)
        else:
            raw_boxes, raw_lms = self._detect_haar(frame)

        # Apply NMS and keep index alignment
        if len(raw_boxes) > 1:
            combined  = list(zip(raw_boxes, raw_lms))
            combined  = self._nms_with_landmarks(combined)
            raw_boxes = [c[0] for c in combined]
            raw_lms   = [c[1] for c in combined]

        self._last_boxes     = raw_boxes
        self._last_landmarks = raw_lms
        self._last_quality   = ["UNKNOWN"] * len(raw_boxes)
        return raw_boxes, self._last_quality, False

    def get_landmarks(self) -> List[np.ndarray]:
        """Return landmarks from the most recent detect() call, index-aligned to boxes."""
        return self._last_landmarks

    def crop_face(self, frame: np.ndarray,
                  bbox:  Tuple[int, int, int, int],
                  padding: float = None) -> Optional[np.ndarray]:
        """Crop a face region with optional padding."""
        if padding is None:
            padding = self.face_padding
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        pw = int((x2 - x1) * padding)
        ph = int((y2 - y1) * padding)
        x1 = max(0, x1 - pw);  y1 = max(0, y1 - ph)
        x2 = min(w, x2 + pw);  y2 = min(h, y2 + ph)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    # ------------------------------------------------------------------ backends

    def _detect_yunet(self, frame: np.ndarray
                      ) -> Tuple[List[Tuple[int,int,int,int]], List[np.ndarray]]:
        h, w = frame.shape[:2]
        self._yunet.setInputSize((w, h))
        _, faces = self._yunet.detect(frame)

        boxes, landmarks_list = [], []
        if faces is None:
            return boxes, landmarks_list

        for face in faces:
            # YuNet output: [x, y, w, h, confidence, lm1_x, lm1_y, ..., lm5_x, lm5_y]
            # Confidence is at index 4
            conf = face[4] if len(face) > 4 else 1.0
            
            # Apply confidence threshold to filter out low-confidence detections
            if conf < self.conf_threshold:
                continue
                
            x, y, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
            x1 = max(0, x);     y1 = max(0, y)
            x2 = min(w, x+fw);  y2 = min(h, y+fh)
            bw, bh = x2 - x1, y2 - y1

            # Hard size gate at detection stage
            if bw < self.min_face_size or bh < self.min_face_size:
                continue
            if bw < 20 or bh < 20:
                continue

            # Aspect ratio gate - faces should have reasonable aspect ratio
            ratio = max(bw, bh) / (min(bw, bh) + 1e-5)
            if ratio > self.max_face_ratio:
                continue

            boxes.append((x1, y1, x2, y2))

            if len(face) >= 14:
                lm = np.array([
                    [face[4],  face[5]],   # left eye
                    [face[6],  face[7]],   # right eye
                    [face[8],  face[9]],   # nose
                    [face[10], face[11]],  # left mouth
                    [face[12], face[13]],  # right mouth
                ], dtype=np.float32)
                landmarks_list.append(lm if lm.shape[0] == 5 else np.array([], dtype=np.float32))
            else:
                landmarks_list.append(np.array([], dtype=np.float32))

        return boxes, landmarks_list

    def _detect_haar(self, frame: np.ndarray
                     ) -> Tuple[List[Tuple[int,int,int,int]], List[np.ndarray]]:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)
        min_dim = max(self.min_face_size, min(w, h) // 10)
        max_dim = min(w, h) * 6 // 10
        raw = self._haar.detectMultiScale(
            gray, scaleFactor=1.10, minNeighbors=6,
            minSize=(min_dim, min_dim), maxSize=(max_dim, max_dim),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        boxes     = [(x, y, x+bw, y+bh) for x, y, bw, bh in raw] if len(raw) else []
        landmarks = [np.array([], dtype=np.float32) for _ in boxes]
        return boxes, landmarks

    # ------------------------------------------------------------------ NMS

    def _nms_with_landmarks(self, pairs: List[Tuple], iou_thresh: float = 0.4):
        if len(pairs) <= 1:
            return pairs
        boxes  = [p[0] for p in pairs]
        areas  = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
        order  = sorted(range(len(boxes)), key=lambda i: areas[i], reverse=True)
        keep   = []
        while order:
            cur = order.pop(0)
            keep.append(cur)
            order = [i for i in order if self._iou(boxes[cur], boxes[i]) < iou_thresh]
        return [pairs[i] for i in keep]

    @staticmethod
    def _iou(b1, b2) -> float:
        ix1 = max(b1[0], b2[0]);  iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2]);  iy2 = min(b1[3], b2[3])
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        a1    = (b1[2]-b1[0]) * (b1[3]-b1[1])
        a2    = (b2[2]-b2[0]) * (b2[3]-b2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0


if __name__ == "__main__":
    FaceDetector()
    print("[Detector] Self-test OK")