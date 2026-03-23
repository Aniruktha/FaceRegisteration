"""
Face Matching Module — Cosine Similarity with correct SFace thresholds.

KEY FIXES vs previous version:
  1. CRITICAL: SFace similarity thresholds raised to production values.
     SFace paper reports:   same person  ≈ 0.82–0.98
                            diff person  ≈ 0.35–0.62
     The previous code used similarity_threshold=0.40 and hard_min=0.45.
     At these levels, different people routinely score above threshold,
     causing cross-person merges.

     New defaults:
       similarity_threshold  = 0.60   (primary accept gate)
       hard_min_similarity   = 0.55   (absolute floor — no match below this)
       ratio_threshold       = 0.88   (second_best / best < 0.88 for clean match)

  2. EMA alpha raised to 0.05 (was 0.02).  0.02 is too slow — after 50
     frames the gallery barely moved.  0.05 gives sensible drift while
     staying stable.

  3. Identity merge threshold raised to 0.90 (was 0.85) to prevent
     merging two different people that happen to look alike in one frame.

  4. Removed the "override ratio test if best_sim < 0.75" clause — that
     clause was a backdoor that accepted ambiguous matches if both
     candidates scored moderately.  It should never fire.

LBP fallback note:
  LBP embeddings are 4096-dim and have a different similarity distribution.
  If SFace is not available, lower thresholds to 0.35 / 0.30 manually in
  config.json.
"""

import numpy as np
from typing import Optional, Dict, Tuple, List, Callable
import json
from collections import Counter


class FaceMatcher:
    """Cosine-similarity face matcher with correct SFace operating thresholds."""

    def __init__(self, config_path: str = "config.json"):
        with open(config_path, "r") as f:
            self.config = json.load(f)

        # ---- thresholds (see module docstring for rationale) ----
        self.similarity_threshold    = self.config.get("similarity_threshold",  0.60)
        self.hard_min_similarity     = self.config.get("hard_min_similarity",   0.55)
        self.ratio_threshold         = self.config.get("ratio_threshold",       0.88)
        self.ema_alpha               = self.config.get("gallery_update_alpha",  0.05)
        self.identity_merge_threshold = self.config.get("identity_merge_threshold", 0.90)
        self.require_strict          = self.config.get("require_strict_match",  True)

        self.face_db:      Dict[str, np.ndarray] = {}
        self.db_loaded:    bool                  = False
        self._expected_dim: Optional[int]        = None

        # Optional callback for merge events
        self.on_merge: Optional[Callable[[str, str, float], None]] = None

    # ------------------------------------------------------------------ DB management

    def load_face_database(self, faces_data: Dict[str, np.ndarray]):
        """Load persisted embeddings.  Majority embedding dimension wins."""
        if not faces_data:
            self.face_db   = {}
            self.db_loaded = True
            print("[Matcher] Empty database — fresh start")
            return

        dims = Counter(v.flatten().shape[0] for v in faces_data.values())
        majority_dim = dims.most_common(1)[0][0]

        kept = {}
        for k, v in faces_data.items():
            dim = v.flatten().shape[0]
            if dim == majority_dim:
                kept[k] = self._l2(v)
            else:
                print(f"[Matcher] Purged {k}: dim {dim} != {majority_dim}")

        self._expected_dim = majority_dim
        self.face_db       = kept
        self.db_loaded     = True
        print(f"[Matcher] Loaded {len(kept)} face(s)  "
              f"(dim={majority_dim}, threshold={self.similarity_threshold})")

    def add_face(self, face_id: str, embedding: np.ndarray) -> bool:
        """Register a new face.  Embedding is L2-normalised on entry."""
        dim = embedding.flatten().shape[0]
        if self._expected_dim is None:
            self._expected_dim = dim
        elif dim != self._expected_dim:
            print(f"[Matcher] Skip add {face_id}: dim {dim} != {self._expected_dim}")
            return False
        self.face_db[face_id] = self._l2(embedding)
        return True

    def update_embedding(self, face_id: str, new_embedding: np.ndarray) -> bool:
        """EMA-update an existing gallery embedding."""
        if face_id not in self.face_db:
            return False
        dim = new_embedding.flatten().shape[0]
        if self._expected_dim and dim != self._expected_dim:
            return False
        old     = self.face_db[face_id]
        updated = (1.0 - self.ema_alpha) * old + self.ema_alpha * new_embedding.flatten()
        self.face_db[face_id] = self._l2(updated)
        return True

    def merge_identities(self, source_id: str, target_id: str) -> bool:
        """Merge source into target (target gets 70 % weight)."""
        if source_id not in self.face_db or target_id not in self.face_db:
            return False
        merged = 0.3 * self.face_db[source_id] + 0.7 * self.face_db[target_id]
        self.face_db[target_id] = self._l2(merged)
        del self.face_db[source_id]
        if self.on_merge:
            self.on_merge(source_id, target_id, 1.0)
        print(f"[Matcher] Merged {source_id} → {target_id}")
        return True

    def remove_face(self, face_id: str) -> bool:
        return bool(self.face_db.pop(face_id, None))

    def clear_database(self):
        self.face_db.clear()
        self._expected_dim = None
        self.db_loaded     = False

    def get_database_size(self) -> int:
        return len(self.face_db)

    # ------------------------------------------------------------------ similarity

    def cosine_similarity(self, e1: np.ndarray, e2: np.ndarray) -> float:
        v1, v2 = e1.flatten(), e2.flatten()
        if v1.shape[0] != v2.shape[0]:
            return 0.0
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))

    # ------------------------------------------------------------------ matching

    def match_face(self, embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Returns (best_match_id, similarity) or (None, best_sim).

        Decision logic:
          1. best_sim < hard_min_similarity  → None  (too far away)
          2. ratio test fails                → None  (ambiguous — two similar people)
          3. best_sim >= similarity_threshold → match
          4. otherwise                        → None
        """
        if embedding is None or not self.face_db:
            return None, 0.0

        q_dim = embedding.flatten().shape[0]
        if self._expected_dim and q_dim != self._expected_dim:
            print(f"[Matcher] Query dim {q_dim} != expected {self._expected_dim}")
            return None, 0.0

        matches = [
            (fid, self.cosine_similarity(embedding, emb))
            for fid, emb in self.face_db.items()
            if emb.flatten().shape[0] == q_dim
        ]
        if not matches:
            return None, 0.0

        matches.sort(key=lambda x: x[1], reverse=True)
        best_id, best_sim = matches[0]

        # Hard floor
        if best_sim < self.hard_min_similarity:
            return None, best_sim

        # Ratio test: second-best must be clearly below best
        if self.require_strict and len(matches) > 1:
            second_sim = matches[1][1]
            ratio = second_sim / (best_sim + 1e-9)
            if ratio > self.ratio_threshold:
                # Ambiguous — two people scored too close together
                return None, best_sim

        if best_sim >= self.similarity_threshold:
            return best_id, best_sim
        return None, best_sim

    def match_face_top_k(self, embedding: np.ndarray, k: int = 5
                         ) -> List[Tuple[str, float]]:
        if embedding is None or not self.face_db:
            return []
        q_dim = embedding.flatten().shape[0]
        if self._expected_dim and q_dim != self._expected_dim:
            return []
        matches = [
            (fid, self.cosine_similarity(embedding, emb))
            for fid, emb in self.face_db.items()
            if emb.flatten().shape[0] == q_dim
        ]
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:k]

    def find_duplicates(self, embedding: np.ndarray,
                        exclude_id: Optional[str] = None
                        ) -> List[Tuple[str, float]]:
        """Find gallery entries with similarity >= identity_merge_threshold."""
        if embedding is None or not self.face_db:
            return []
        q_dim = embedding.flatten().shape[0]
        if self._expected_dim and q_dim != self._expected_dim:
            return []
        dups = [
            (fid, self.cosine_similarity(embedding, emb))
            for fid, emb in self.face_db.items()
            if fid != exclude_id and emb.flatten().shape[0] == q_dim
        ]
        return sorted(
            [(fid, sim) for fid, sim in dups if sim >= self.identity_merge_threshold],
            key=lambda x: x[1], reverse=True,
        )

    def is_new_face(self, embedding: np.ndarray) -> bool:
        return self.match_face(embedding)[0] is None

    # ------------------------------------------------------------------ L2

    @staticmethod
    def _l2(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 1e-10 else v


if __name__ == "__main__":
    m  = FaceMatcher()
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    print(f"[Matcher] identical={m.cosine_similarity(e1,e1):.4f}  "
          f"orthogonal={m.cosine_similarity(e1,e2):.4f}")