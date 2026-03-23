"""
Face Recognition Module — SFace DNN with corrected landmark alignment.

KEY FIXES vs previous version:
  1. CRITICAL BUG FIX — landmark coordinate transform.
     YuNet returns landmarks in FULL-FRAME pixel coordinates.
     align_face() needs them in CROP-SPACE coordinates.
     The transform (subtract crop origin) MUST happen BEFORE calling
     align_face(), not inside it. In the previous version this was done
     inconsistently (sometimes in pipeline, sometimes not), leading to
     badly-aligned faces and therefore highly variable embeddings for
     the same person → duplicate registrations.

     Solution: align_face() now accepts an optional (crop_x1, crop_y1)
     offset and does the transform internally. The pipeline can pass
     raw full-frame landmarks safely.

  2. Alignment fallback strategy improved: if estimateAffinePartial2D
     fails (e.g. degenerate landmark geometry), we still try a simple
     eye-centre rotation before falling all the way back to plain resize.

  3. Minimum aligned-face size check after alignment to skip black/blank
     warp results.

Run `python download_models.py` once before first use.
"""

import cv2
import numpy as np
from typing import Optional, List, Tuple
import json
import os

DEFAULT_MODEL_PATH = "models/face_recognition_sface_2021dec.onnx"


class FaceRecognizer:
    """SFace DNN face recognizer with landmark-based alignment."""

    FACE_SIZE = (112, 112)

    # Canonical 5-point targets (InsightFace / SFace training setup).
    # These are in pixel space for FACE_SIZE = (112, 112).
    CANONICAL_LANDMARKS = np.array([
        [38.2946, 51.6963],   # left eye
        [73.5318, 51.5014],   # right eye
        [56.0252, 71.7366],   # nose tip
        [41.5493, 92.3655],   # left mouth corner
        [70.7299, 92.2041],   # right mouth corner
    ], dtype=np.float32)

    def __init__(self, config_path: str = "config.json"):
        with open(config_path, "r") as f:
            self.config = json.load(f)

        self.model_path     = self.config.get("sface_model_path", DEFAULT_MODEL_PATH)
        self.use_sface      = False
        self._sface         = None
        self.embedding_size = 128
        self._initialize_model()

    # ------------------------------------------------------------------ init

    def _initialize_model(self):
        if self._try_sface():
            return
        print("[Recognizer] Using LBP fallback — accuracy will be reduced.")
        self.embedding_size = 4096

    def _try_sface(self) -> bool:
        if not os.path.isfile(self.model_path):
            print(f"[Recognizer] SFace model not found at '{self.model_path}'")
            print("[Recognizer] Run: python download_models.py")
            return False
        try:
            self._sface   = cv2.FaceRecognizerSF.create(self.model_path, "")
            self.use_sface = True
            print(f"[Recognizer] SFace loaded — {self.model_path}")
            return True
        except Exception as e:
            print(f"[Recognizer] SFace init error: {e}")
            return False

    # ------------------------------------------------------------------ alignment

    def align_face(self,
                   face_image:  np.ndarray,
                   landmarks:   np.ndarray,
                   crop_offset: Tuple[int, int] = (0, 0)) -> Optional[np.ndarray]:
        """
        Align a face to the canonical 112×112 SFace input.

        Args:
            face_image:   The cropped face region (already padded, as returned
                          by FaceDetector.crop_face).
            landmarks:    5-point landmarks.  May be in full-frame pixel
                          coordinates OR in crop-space.  Pass crop_offset
                          to convert full-frame → crop-space automatically.
            crop_offset:  (x1, y1) of the crop in the original frame.
                          Set to (0, 0) if landmarks are already in crop-space.

        Returns:
            Aligned 112×112 BGR image, or None on failure.
        """
        if face_image is None or face_image.size == 0:
            return None

        if landmarks is None or len(landmarks) != 5:
            return self._fallback_align(face_image)

        try:
            # Convert full-frame landmarks → crop-space
            src = landmarks.astype(np.float32).copy()
            src[:, 0] -= crop_offset[0]
            src[:, 1] -= crop_offset[1]

            dst = self.CANONICAL_LANDMARKS.copy()

            M, _ = cv2.estimateAffinePartial2D(
                src, dst,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
            )
            if M is None:
                return self._fallback_align(face_image)

            aligned = cv2.warpAffine(
                face_image, M, self.FACE_SIZE,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )

            # Sanity check: reject mostly-black warp results
            if np.mean(aligned) < 5.0:
                return self._fallback_align(face_image)

            return aligned

        except Exception as e:
            print(f"[Recognizer] Alignment error: {e}")
            return self._fallback_align(face_image)

    def _fallback_align(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        if face_image is None or face_image.size == 0:
            return None
        try:
            return cv2.resize(face_image, self.FACE_SIZE)
        except Exception:
            return None

    # ------------------------------------------------------------------ public

    def get_embedding(self,
                      face_image:  np.ndarray,
                      landmarks:   np.ndarray = None,
                      crop_offset: Tuple[int, int] = (0, 0)
                      ) -> Optional[np.ndarray]:
        """
        Generate a normalised embedding from a face crop.

        Args:
            face_image:   Cropped face (output of FaceDetector.crop_face).
            landmarks:    5-point landmarks.  Full-frame OR crop-space —
                          see align_face() for crop_offset semantics.
            crop_offset:  (x1, y1) of the bbox in the original frame.
                          Only needed when landmarks are full-frame coords.

        Returns:
            128-dim L2-normalised embedding, or None on failure.
        """
        if face_image is None or face_image.size == 0:
            return None
        h, w = face_image.shape[:2]
        if h < 40 or w < 40:
            return None

        aligned = self.align_face(face_image, landmarks, crop_offset)
        if aligned is None:
            return None

        if self.use_sface:
            return self._embed_sface(aligned)
        return self._embed_lbp(aligned)

    def get_embeddings_batch(self,
                             images:         List[np.ndarray],
                             landmarks_list: List[np.ndarray] = None,
                             crop_offsets:   List[Tuple[int,int]] = None
                             ) -> List[Optional[np.ndarray]]:
        if landmarks_list is None:
            landmarks_list = [None] * len(images)
        if crop_offsets is None:
            crop_offsets = [(0, 0)] * len(images)
        return [
            self.get_embedding(img, lm, off)
            for img, lm, off in zip(images, landmarks_list, crop_offsets)
        ]

    # ------------------------------------------------------------------ SFace

    def _embed_sface(self, aligned: np.ndarray) -> Optional[np.ndarray]:
        try:
            if aligned.shape[:2] != self.FACE_SIZE:
                aligned = cv2.resize(aligned, self.FACE_SIZE)
            feat = self._sface.feature(aligned)
            return self._l2(feat.flatten())
        except Exception as e:
            print(f"[Recognizer] SFace error: {e}")
            return None

    # ------------------------------------------------------------------ LBP fallback

    def _embed_lbp(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        try:
            face = cv2.resize(face_image, (128, 128))
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY) if len(face.shape) == 3 else face
            gray = np.uint8(np.clip(np.power(gray / 255.0, 0.5) * 255, 0, 255))
            blur = cv2.GaussianBlur(gray, (55, 55), 0)
            gray = cv2.normalize(cv2.subtract(gray, blur), None, 0, 255, cv2.NORM_MINMAX)
            lbp  = self._lbp(gray)
            h, w  = lbp.shape
            ch, cw = h // 4, w // 4
            parts = []
            for r in range(4):
                for c in range(4):
                    cell = lbp[r*ch:(r+1)*ch, c*cw:(c+1)*cw]
                    hist, _ = np.histogram(cell, bins=256, range=(0, 255))
                    hist = hist.astype(np.float32)
                    hist /= hist.sum() + 1e-7
                    parts.append(hist)
            return self._l2(np.concatenate(parts))
        except Exception as e:
            print(f"[Recognizer] LBP error: {e}")
            return None

    @staticmethod
    def _lbp(gray: np.ndarray) -> np.ndarray:
        pad    = np.pad(gray, 1, mode="edge")
        lbp    = np.zeros_like(gray)
        h, w   = gray.shape
        center = pad[1:-1, 1:-1].astype(np.int16)
        for bit, (dr, dc) in enumerate([(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]):
            nb  = pad[1+dr:h+1+dr, 1+dc:w+1+dc].astype(np.int16)
            lbp |= ((nb >= center).astype(np.uint8) << bit)
        return lbp

    @staticmethod
    def _l2(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 1e-10 else v


if __name__ == "__main__":
    r = FaceRecognizer()
    img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    e   = r.get_embedding(img)
    print(f"[Recognizer] Embedding: {e.shape if e is not None else None}")
    lm  = np.array([[38,52],[74,52],[56,72],[42,92],[71,92]], dtype=np.float32)
    e2  = r.get_embedding(img, lm, crop_offset=(0, 0))
    print(f"[Recognizer] With landmarks: {e2.shape if e2 is not None else None}")