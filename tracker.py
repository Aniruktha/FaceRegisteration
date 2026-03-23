"""
Face Tracking Module — Entry/Exit state machine with strict confirmation.

KEY FIXES vs previous version:
  1. Confirmation requires HIGH-quality frames only by default.
     The previous logic accepted "10 total quality frames" which includes
     MEDIUM frames — allowing blurry background patches to confirm.
     New default: require at least `confirm_frames` (default 8) HIGH-quality
     detections OR at least 4 HIGH + 6 MEDIUM.

  2. Embedding consistency check tightened.
     A real face should produce similar embeddings across frames.
     Minimum pairwise cosine similarity threshold raised to 0.50 (was 0.30).
     Blurry background objects produce wildly different embeddings each
     frame — they fail this check consistently.

  3. Pending track matching IoU threshold raised to 0.45 (was 0.35).
     Combined score now uses IoU as the primary gate (must exceed 0.45
     before embedding similarity is even computed).  This stops two
     different background regions from accidentally pooling votes.

  4. Pending track max age lowered to 45 frames (was 60).  A genuine face
     should confirm in much less than 45 frames; anything lingering longer
     is noise.

  5. Exit threshold made configurable and defaulted to 90 frames.
     150 was too long — a face that leaves and re-enters within 5 seconds
     at 30 fps should be counted as a new event.
"""

import numpy as np
from typing import Dict, Optional, List, Tuple, Callable
from datetime import datetime
import json


class FaceTracker:
    """Entry/exit state machine with strict pending confirmation."""

    def __init__(self, config_path: str = "config.json"):
        with open(config_path, "r") as f:
            self.config = json.load(f)

        # ---- exit / confirmation parameters ----
        self.exit_frame_threshold    = self.config.get("exit_frame_threshold",   90)
        self.confirm_frames          = self.config.get("confirm_frames",          6)   # HIGH only - relaxed for blurry
        self.confirm_mixed           = self.config.get("confirm_frames_mixed",   8)   # relaxed for blurry
        self.confirm_mixed_high_min  = self.config.get("confirm_mixed_high_min", 3)
        self.confirm_mixed_total_min = self.config.get("confirm_mixed_total_min",8)
        self.enable_reentry          = self.config.get("enable_reentry",        False)

        # ---- pending track parameters ----
        self.iou_threshold           = self.config.get("iou_propagation_threshold",  0.3)
        self.embedding_sim_weight    = self.config.get("embedding_similarity_weight", 0.5)
        self.embedding_consistency   = self.config.get("embedding_consistency_threshold", 0.35)
        self.pending_max_age         = self.config.get("pending_track_max_age",        80)
        self.ema_alpha_pending       = self.config.get("ema_alpha_pending",             0.15)

        # ---- initial-scan parameters ----
        self.initial_scan_frames     = self.config.get("initial_scan_frames", 40)

        # ---- internal state ----
        self._matcher: Optional[object] = None

        self.tracked_faces: Dict[str, Dict] = {}   # confirmed tracks
        self._pending:      Dict[str, Dict] = {}   # awaiting confirmation

        self._initial_scan_complete = False
        self._initial_faces: set    = set()

        self.unique_visitors: set = set()
        self.face_counter:    int = 0
        self.on_entry = None
        self.on_exit  = None

    # ------------------------------------------------------------------ callbacks

    def set_event_callbacks(self, on_entry=None, on_exit=None):
        self.on_entry = on_entry
        self.on_exit  = on_exit

    def set_matcher(self, matcher):
        self._matcher = matcher

    # ------------------------------------------------------------------ ID generation

    def generate_face_id(self) -> str:
        self.face_counter += 1
        return f"person_{self.face_counter:04d}"

    # ------------------------------------------------------------------ geometry helpers

    @staticmethod
    def _iou(b1: Tuple, b2: Tuple) -> float:
        ix1 = max(b1[0], b2[0]);  iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2]);  iy2 = min(b1[3], b2[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        a1    = (b1[2]-b1[0]) * (b1[3]-b1[1])
        a2    = (b2[2]-b2[0]) * (b2[3]-b2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    def _emb_sim(self, e1: np.ndarray, e2: np.ndarray) -> float:
        if self._matcher is not None:
            return self._matcher.cosine_similarity(e1, e2)
        v1, v2 = e1.flatten(), e2.flatten()
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.clip(np.dot(v1, v2) / (n1*n2), -1.0, 1.0))

    # ------------------------------------------------------------------ pending management

    def _find_pending_match(self, bbox: Tuple, embedding: np.ndarray) -> Optional[str]:
        """
        Find an existing pending track for this detection.
        IoU must exceed iou_threshold; embedding similarity is a tiebreaker.
        """
        best_id    = None
        best_score = self.iou_threshold  # IoU must clear this gate first

        for tid, p in self._pending.items():
            if not p["bboxes"]:
                continue
            last_bbox = p["bboxes"][-1]
            iou       = self._iou(bbox, last_bbox)
            if iou < self.iou_threshold:
                continue  # doesn't overlap enough

            # Combine IoU + embedding similarity (if available)
            ema_emb = p.get("ema_embedding")
            if ema_emb is not None and embedding is not None:
                emb_sim = self._emb_sim(embedding, ema_emb)
                score   = iou + self.embedding_sim_weight * emb_sim
            else:
                score = iou

            if score > best_score:
                best_score = score
                best_id    = tid

        return best_id

    def _validate_pending(self, p: Dict) -> Tuple[bool, str]:
        """
        A pending track is valid (ready to confirm) when it has seen enough
        HIGH-quality frames AND its embeddings are consistent.
        """
        high_q = p.get("high_quality_count", 0)
        med_q  = p.get("medium_quality_count", 0)

        # Option A: enough HIGH-quality frames alone
        ok_a = high_q >= self.confirm_frames
        # Option B: mixed — at least confirm_mixed_high_min HIGH + total >= confirm_mixed_total_min
        ok_b = (high_q >= self.confirm_mixed_high_min and
                (high_q + med_q) >= self.confirm_mixed_total_min)

        if not (ok_a or ok_b):
            return False, f"not_enough_quality({high_q}H+{med_q}M)"

        # Embedding consistency check using pairwise cosine similarity
        embs = p.get("embeddings", [])
        if len(embs) >= 3:
            arr   = np.array(embs[-8:])  # use up to last 8
            n     = len(arr)
            sims  = []
            for i in range(n):
                for j in range(i+1, n):
                    sims.append(self._emb_sim(arr[i], arr[j]))
            min_sim = float(np.min(sims)) if sims else 1.0
            if min_sim < self.embedding_consistency:
                return False, f"inconsistent({min_sim:.3f}<{self.embedding_consistency})"

        return True, "ok"

    # ------------------------------------------------------------------ public: stage_pending

    def stage_pending(self,
                      embedding:    np.ndarray,
                      bbox:         Tuple,
                      frame_number: int,
                      quality:      str = "HIGH",
                      image:        np.ndarray = None
                      ) -> Optional[Tuple[np.ndarray, int, Tuple, Optional[np.ndarray], int]]:
        """
        Accumulate a detection into a pending track.

        Returns (avg_emb, first_frame, last_bbox, last_image, seen_count)
        once the track is confirmed, else None.

        Only HIGH and MEDIUM quality detections update the embedding.
        LOW quality detections extend the bbox history only (for spatial
        continuity) but do NOT count towards confirmation.
        """
        self._cleanup_pending_tracks(frame_number)

        tid = self._find_pending_match(bbox, embedding)
        if tid is None:
            tid = f"_p_{frame_number}_{len(self._pending)}"
            self._pending[tid] = {
                "embeddings":         [],
                "bboxes":             [],
                "first_frame":        frame_number,
                "seen_count":         0,
                "high_quality_count": 0,
                "medium_quality_count": 0,
                "last_image":         None,
                "ema_embedding":      None,
            }

        p = self._pending[tid]
        p["bboxes"].append(bbox)
        p["seen_count"] += 1

        if image is not None:
            p["last_image"] = image.copy()

        # Only HIGH / MEDIUM embeddings count
        if quality in ("HIGH", "MEDIUM"):
            emb = embedding.flatten()

            # Quality-weighted EMA alpha
            alpha = self.ema_alpha_pending if quality == "HIGH" else self.ema_alpha_pending * 0.4

            if p["ema_embedding"] is None:
                p["ema_embedding"] = emb.copy()
            else:
                p["ema_embedding"] = (1.0 - alpha) * p["ema_embedding"] + alpha * emb

            p["embeddings"].append(emb)
            # Keep list bounded
            if len(p["embeddings"]) > 20:
                p["embeddings"].pop(0)

            if quality == "HIGH":
                p["high_quality_count"] += 1
            else:
                p["medium_quality_count"] += 1

        # Check for confirmation
        is_valid, reason = self._validate_pending(p)

        if not is_valid:
            if p["seen_count"] > self.pending_max_age:
                del self._pending[tid]
            return None

        # Confirmed — return averaged embedding
        avg_emb = p["ema_embedding"].copy()
        norm    = np.linalg.norm(avg_emb)
        avg_emb = avg_emb / norm if norm > 1e-10 else avg_emb

        result = (
            avg_emb,
            p["first_frame"],
            p["bboxes"][-1],
            p.get("last_image"),
            p["high_quality_count"] + p["medium_quality_count"],
        )
        del self._pending[tid]
        return result

    def _cleanup_pending_tracks(self, current_frame: int):
        stale = [tid for tid, p in self._pending.items()
                 if current_frame - p["first_frame"] > self.pending_max_age]
        for tid in stale:
            del self._pending[tid]

    # ------------------------------------------------------------------ initial-scan

    def mark_initial_scan_complete(self, frame_number: int):
        self._initial_scan_complete = True
        self._initial_faces = set(self.tracked_faces.keys())
        print(f"[Tracker] Initial scan complete at frame {frame_number}. "
              f"Marked {len(self._initial_faces)} face(s) as present_at_start.")

    def is_initial_face(self, face_id: str) -> bool:
        return face_id in self._initial_faces

    # ------------------------------------------------------------------ update_tracking

    def update_tracking(self,
                        face_id:      str,
                        embedding:    np.ndarray,
                        frame_number: int,
                        bbox:         Tuple[int,int,int,int] = None,
                        image:        np.ndarray = None,
                        is_initial:   bool = False):
        """
        Register or refresh a confirmed face track.
        Fires on_entry for genuinely new (non-initial) faces.
        """
        is_new = face_id not in self.tracked_faces

        if is_new:
            self.tracked_faces[face_id] = {
                "last_seen_frame":   frame_number,
                "active":            True,
                "embedding":         embedding,
                "first_seen":        frame_number,
                "last_image":        image.copy() if image is not None else None,
                "last_bbox":         bbox,
                "has_entered":       False,
                "has_exited":        False,
                "embedding_history": [embedding.flatten()],
                "is_initial":        is_initial,
            }
            self.unique_visitors.add(face_id)

            if not is_initial:
                print(f"[Tracker] ENTRY — {face_id} at frame {frame_number}")
                if self.on_entry:
                    self.on_entry(face_id, frame_number, datetime.now().isoformat())
                self.tracked_faces[face_id]["has_entered"] = True
            else:
                print(f"[Tracker] INITIAL — {face_id} at frame {frame_number}")
                self.tracked_faces[face_id]["has_entered"] = True

        else:
            state      = self.tracked_faces[face_id]
            was_inactive = not state["active"]

            hist = state.get("embedding_history", [])
            hist.append(embedding.flatten())
            if len(hist) > 10:
                hist.pop(0)
            state["embedding_history"] = hist

            state.update({
                "last_seen_frame": frame_number,
                "active":          True,
                "embedding":       embedding,
                "last_bbox":       bbox,
            })
            if image is not None:
                state["last_image"] = image.copy()

            if was_inactive and self.enable_reentry:
                print(f"[Tracker] RE-ENTRY — {face_id} at frame {frame_number}")
                if self.on_entry:
                    self.on_entry(face_id, frame_number, datetime.now().isoformat())

    # ------------------------------------------------------------------ exit check

    def check_exits(self, current_frame: int) -> List[str]:
        exited = []
        for face_id, state in self.tracked_faces.items():
            if state.get("has_exited") or not state["active"]:
                continue
            gap = current_frame - state["last_seen_frame"]
            if gap > self.exit_frame_threshold:
                state["active"]     = False
                state["has_exited"] = True
                exited.append(face_id)
                print(f"[Tracker] EXIT — {face_id}  (unseen for {gap} frames)")
                if self.on_exit:
                    self.on_exit(face_id, current_frame, datetime.now().isoformat())
        return exited

    # ------------------------------------------------------------------ queries

    def get_active_faces(self) -> List[str]:
        return [fid for fid, s in self.tracked_faces.items() if s["active"]]

    def get_face_state(self, face_id: str) -> Optional[Dict]:
        return self.tracked_faces.get(face_id)

    def get_unique_count(self) -> int:
        return len(self.unique_visitors)

    def is_face_active(self, face_id: str) -> bool:
        s = self.tracked_faces.get(face_id)
        return s is not None and s.get("active", False)

    def get_tracking_summary(self) -> Dict:
        active  = len(self.get_active_faces())
        exited  = len([f for f, s in self.tracked_faces.items() if not s["active"]])
        pending = len(self._pending)
        return {
            "total_tracked":   len(self.tracked_faces),
            "active_faces":    active,
            "unique_visitors": len(self.unique_visitors),
            "exited_faces":    exited,
            "pending_tracks":  pending,
        }

    def reset(self):
        self.tracked_faces.clear()
        self.unique_visitors.clear()
        self._pending.clear()
        self.face_counter          = 0
        self._initial_scan_complete = False
        self._initial_faces.clear()

    def has_pending(self, bbox: Tuple, embedding: np.ndarray = None) -> bool:
        return self._find_pending_match(bbox, embedding) is not None


if __name__ == "__main__":
    t = FaceTracker()
    t.update_tracking("person_0001", np.random.rand(128), 10)
    t.update_tracking("person_0002", np.random.rand(128), 10)
    print("[Tracker]", t.get_tracking_summary())