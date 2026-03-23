"""
Face Tracking Pipeline — Main Orchestrator.

KEY FIXES vs previous version:
  1. CRITICAL BUG FIX — landmark coordinate transform.
     YuNet gives landmarks in FULL-FRAME pixel space.
     The crop returned by FaceDetector.crop_face() is a sub-region of the
     frame starting at (bbox_x1, bbox_y1).
     The corrected recognizer.get_embedding() now accepts a crop_offset
     argument so the transform is done once, correctly, in one place.
     The old pipeline incorrectly subtracted (crop_x1, crop_y1) from the
     landmarks before passing them — which would only be correct if
     landmarks were already in crop-space (they are not).

  2. MOG2 background subtraction REMOVED as a face filter.
     MOG2 requires 300-500 frames to stabilise.  During this warm-up the
     entire frame is "foreground", so the filter rejects nothing.  Worse,
     after warm-up it rejects slow-moving people (classified as background).
     Real faces are filtered by:
       a) YuNet confidence threshold (raised to 0.75)
       b) Minimum face size gate (60 px)
       c) Face aspect-ratio check (≈ square)
       d) Image quality check (blur / brightness)
       e) Embedding consistency across confirmation frames

  3. Gallery EMA update is NOW performed for recognised faces (with a very
     low alpha = 0.03) to handle gradual lighting/pose changes while keeping
     the embedding stable.  It was previously disabled entirely.

  4. `_recently_added_faces` logic preserved — prevents a face from matching
     itself within the same frame when multiple detections fire.

Frame pipeline:
  Detect (YuNet) → Quality check → Crop → Align+Embed (SFace) →
  Match gallery → [Stage pending / Confirm new] → Track → Log
"""

import cv2
import numpy as np
import json
import argparse
import os
from datetime import datetime
from typing import List, Tuple, Optional, Set

from detector   import FaceDetector
from recognizer import FaceRecognizer
from matching   import FaceMatcher
from tracker    import FaceTracker
from database   import FaceDatabase
from logger     import EventLogger


class FaceTrackingPipeline:

    def __init__(self, config_path: str = "config.json"):
        print("[Pipeline] Initialising...")
        with open(config_path, "r") as f:
            self.config = json.load(f)

        self.display_every        = self.config.get("display_every",        1)
        self.exit_check_every     = self.config.get("exit_check_every",    10)
        self.min_face_size        = self.config.get("min_face_size",       60)
        self.exit_frame_threshold = self.config.get("exit_frame_threshold", 90)
        self.initial_scan_frames  = self.config.get("initial_scan_frames",  60)

        # Low EMA alpha for gallery updates on recognised faces
        self.gallery_update_alpha = self.config.get("gallery_update_alpha_recognised", 0.03)

        self._recently_added_faces: Set[str] = set()

        self.detector   = FaceDetector(config_path)
        self.recognizer = FaceRecognizer(config_path)
        self.matcher    = FaceMatcher(config_path)
        self.tracker    = FaceTracker(config_path)
        self.database   = FaceDatabase(config_path)
        self.logger     = EventLogger(config_path)

        self.tracker.set_matcher(self.matcher)
        self.tracker.set_event_callbacks(
            on_entry=self._handle_entry,
            on_exit =self._handle_exit,
        )

        existing = self.database.get_all_faces()
        self.matcher.load_face_database(existing)
        self.tracker.face_counter = len(existing)

        self.frame_count           = 0
        self.faces_detected        = 0
        self.faces_recognized      = 0
        self.faces_quality_rejected = 0
        print("[Pipeline] Ready")

    # ------------------------------------------------------------------ event callbacks

    def _handle_entry(self, face_id: str, frame_number: int, timestamp: str):
        state      = self.tracker.get_face_state(face_id)
        image_path = None
        if state and state.get("last_image") is not None:
            try:
                image_path = self.logger.save_entry_image(state["last_image"], face_id)
            except Exception as e:
                self.logger.log_warning(f"Entry image save failed: {e}")
        self.database.add_event(face_id, "ENTRY",
                                frame_number=frame_number, image_path=image_path)
        self.logger.log_entry(face_id, frame_number, image_path)

    def _handle_exit(self, face_id: str, frame_number: int, timestamp: str):
        state      = self.tracker.get_face_state(face_id)
        image_path = None
        if state and state.get("last_image") is not None:
            try:
                image_path = self.logger.save_exit_image(state["last_image"], face_id)
            except Exception as e:
                self.logger.log_warning(f"Exit image save failed: {e}")
        first_seen = state.get("first_seen", frame_number) if state else frame_number
        duration   = frame_number - first_seen
        self.database.add_event(face_id, "EXIT",
                                frame_number=frame_number, image_path=image_path,
                                metadata={"duration_frames": duration})
        self.logger.log_exit(face_id, frame_number, image_path, duration)

    # ------------------------------------------------------------------ frame processing

    def process_frame(self, frame: np.ndarray
                      ) -> List[Tuple[str, np.ndarray, Tuple]]:
        results = []
        self._recently_added_faces.clear()

        boxes, quality_levels, was_skipped = self.detector.detect(frame, self.frame_count)

        if was_skipped:
            for face_id, state in self.tracker.tracked_faces.items():
                if (state.get("active") and
                        state.get("last_bbox") and
                        state.get("last_image") is not None):
                    results.append((face_id, state["last_image"], state["last_bbox"]))
            self.frame_count += 1
            return results

        if not boxes:
            self.frame_count += 1
            return results

        # landmarks are index-aligned to boxes (guaranteed by updated detector)
        landmarks_list = self.detector.get_landmarks()
        self.logger.log_detection(self.frame_count, len(boxes))

        for idx, bbox in enumerate(boxes):
            x1, y1, x2, y2 = bbox
            face_w = x2 - x1
            face_h = y2 - y1

            if face_w < self.min_face_size or face_h < self.min_face_size:
                continue

            # Crop (padding adds context; no landmark adjustment needed here)
            face_crop = self.detector.crop_face(frame, bbox)
            if face_crop is None:
                continue

            # Quality gate
            quality_level, quality_reason = self.detector.assess_face_quality(face_crop)
            if quality_level == "REJECTED":
                self.faces_quality_rejected += 1
                continue

            # ---- CORRECTED landmark handling ----
            # Landmarks from YuNet are in FULL-FRAME pixel coordinates.
            # We pass them to get_embedding() together with crop_offset=(x1, y1).
            # The recognizer will convert them to crop-space internally.
            raw_lm = None
            if (idx < len(landmarks_list) and
                    landmarks_list[idx] is not None and
                    len(landmarks_list[idx]) == 5):
                raw_lm = landmarks_list[idx]   # full-frame coords, NOT adjusted

            embedding = self.recognizer.get_embedding(
                face_crop,
                landmarks=raw_lm,
                crop_offset=(x1, y1),          # tells recognizer to subtract (x1,y1)
            )
            if embedding is None:
                continue

            self.faces_detected += 1

            matched_id, similarity = self.matcher.match_face(embedding)

            # Prevent self-matching within the same frame
            if matched_id in self._recently_added_faces:
                matched_id = None
                similarity = 0.0

            if matched_id is not None:
                self.faces_recognized += 1
                self.logger.log_recognition(matched_id, similarity, is_new=False)

                # Gentle EMA update so gallery adapts to lighting/pose over time
                self.matcher.update_embedding(matched_id, embedding)

                self.tracker.update_tracking(
                    matched_id, embedding, self.frame_count, bbox, face_crop)
                state = self.tracker.get_face_state(matched_id)
                if state is not None:
                    state["last_image"] = face_crop.copy()

                results.append((matched_id, face_crop, bbox))

            else:
                # Stage as pending — only confirm after enough HIGH-quality frames
                confirmation = self.tracker.stage_pending(
                    embedding, bbox, self.frame_count,
                    quality=quality_level,
                    image=face_crop,
                )

                if confirmation is not None:
                    avg_emb, first_frame, last_bbox, last_image, seen_count = confirmation
                    confirm_image = last_image if last_image is not None else face_crop.copy()

                    # Final gallery check before registering
                    recheck_id, recheck_sim = self.matcher.match_face(avg_emb)
                    if recheck_id in self._recently_added_faces:
                        recheck_id  = None
                        recheck_sim = 0.0

                    if recheck_id is not None:
                        self.matcher.update_embedding(recheck_id, avg_emb)
                        self.logger.log_recognition(recheck_id, recheck_sim, is_new=False)
                        is_initial = self.frame_count < self.initial_scan_frames
                        self.tracker.update_tracking(
                            recheck_id, avg_emb, first_frame, last_bbox, confirm_image,
                            is_initial=is_initial)
                        results.append((recheck_id, confirm_image, bbox))
                    else:
                        # Genuinely new face
                        new_id = self.tracker.generate_face_id()
                        self.matcher.add_face(new_id, avg_emb)
                        self.database.add_face(new_id, avg_emb, first_frame)
                        self._recently_added_faces.add(new_id)
                        self.logger.log_embedding_created(new_id)
                        self.logger.log_recognition(new_id, 0.0, is_new=True)

                        is_initial = self.frame_count < self.initial_scan_frames
                        self.tracker.update_tracking(
                            new_id, avg_emb, first_frame, last_bbox, confirm_image,
                            is_initial=is_initial)
                        results.append((new_id, confirm_image, bbox))
                        self.faces_recognized += 1

        self.frame_count += 1
        return results

    # ------------------------------------------------------------------ annotation

    @staticmethod
    def _annotate(frame: np.ndarray,
                  results: List[Tuple[str, np.ndarray, Tuple]],
                  unique_count: int, active_count: int):
        GREEN = (0, 200, 0)
        BLACK = (0, 0, 0)
        for face_id, _, (x1, y1, x2, y2) in results:
            cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
            label = face_id
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            banner_y1 = max(0, y1 - th - 8)
            cv2.rectangle(frame, (x1, banner_y1), (x1+tw+6, y1), BLACK, cv2.FILLED)
            cv2.putText(frame, label, (x1+3, y1-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 1, cv2.LINE_AA)

        overlay = f"Unique: {unique_count}  Active: {active_count}"
        (ow, oh), _ = cv2.getTextSize(overlay, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (5, 5), (ow+16, oh+34), BLACK, cv2.FILLED)
        cv2.putText(frame, overlay, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2, cv2.LINE_AA)

    # ------------------------------------------------------------------ video processing

    def process_video(self, video_path: str,
                      display: bool = False,
                      output_path: str = None) -> dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.logger.log_error(f"Cannot open: {video_path}")
            return {"error": "Failed to open video"}

        fps          = cap.get(cv2.CAP_PROP_FPS) or 25
        src_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.logger.log_startup(video_path)
        print(f"[Pipeline] {video_path}  {src_w}x{src_h} @ {fps:.1f}fps  "
              f"({total_frames} frames)")

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (src_w, src_h))

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = self.process_frame(frame)
                self._annotate(frame, results,
                               self.tracker.get_unique_count(),
                               len(self.tracker.get_active_faces()))

                if writer:
                    writer.write(frame)

                if display and self.frame_count % self.display_every == 0:
                    disp_h, disp_w = frame.shape[:2]
                    max_display_w  = 1280
                    if disp_w > max_display_w:
                        scale  = max_display_w / disp_w
                        disp_h = int(disp_h * scale)
                        display_frame = cv2.resize(frame, (max_display_w, disp_h))
                    else:
                        display_frame = frame
                    cv2.imshow("Face Tracking Pipeline", display_frame)
                    # Calculate delay to match original video FPS
                    # For 30fps video, delay = 33ms per frame
                    delay = int(1000 / fps) if fps > 0 else 33
                    key = cv2.waitKey(delay) & 0xFF
                    if key in (ord("q"), 27):
                        break

                if self.frame_count % self.exit_check_every == 0:
                    self.tracker.check_exits(self.frame_count)

                if self.frame_count == self.initial_scan_frames:
                    self.tracker.mark_initial_scan_complete(self.frame_count)

                if self.frame_count % 100 == 0 and total_frames > 0:
                    pct     = self.frame_count / total_frames * 100
                    summary = self.tracker.get_tracking_summary()
                    print(f"[Pipeline] {pct:.1f}%  ({self.frame_count}/{total_frames})  "
                          f"unique={summary['unique_visitors']}  "
                          f"active={summary['active_faces']}  "
                          f"pending={summary['pending_tracks']}")

        except KeyboardInterrupt:
            print("[Pipeline] Interrupted by user")
        finally:
            self.tracker.check_exits(self.frame_count + self.exit_frame_threshold + 1)
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        stats = {
            "video_path":              video_path,
            "frames_processed":        self.frame_count,
            "total_frames":            total_frames,
            "faces_detected":          self.faces_detected,
            "faces_recognized":        self.faces_recognized,
            "faces_quality_rejected":  self.faces_quality_rejected,
            "unique_visitors":         self.tracker.get_unique_count(),
            "database_stats":          self.database.get_statistics(),
        }
        self.logger.log_shutdown(stats)
        return stats

    # ------------------------------------------------------------------ image / camera

    def process_image(self, image_path: str) -> List[Tuple[str, np.ndarray, Tuple]]:
        frame = cv2.imread(image_path)
        if frame is None:
            self.logger.log_error(f"Cannot read: {image_path}")
            return []
        results = self.process_frame(frame)
        self._annotate(frame, results,
                       self.tracker.get_unique_count(),
                       len(self.tracker.get_active_faces()))
        out = image_path.rsplit(".", 1)
        out_path = out[0] + "_annotated." + (out[1] if len(out) > 1 else "jpg")
        cv2.imwrite(out_path, frame)
        print(f"[Pipeline] Saved annotated: {out_path}")
        return results

    def process_camera(self, camera_id: int = 0, display: bool = True) -> dict:
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            return {"error": f"Cannot open camera {camera_id}"}
        self.logger.log_startup(f"Camera {camera_id}")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                results = self.process_frame(frame)
                self._annotate(frame, results,
                               self.tracker.get_unique_count(),
                               len(self.tracker.get_active_faces()))
                if display:
                    cv2.imshow("Face Tracking (Q to quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if self.frame_count % self.exit_check_every == 0:
                    self.tracker.check_exits(self.frame_count)
        except KeyboardInterrupt:
            print("[Pipeline] Interrupted")
        finally:
            cap.release()
            if display:
                cv2.destroyAllWindows()
        return self.get_statistics()

    def get_statistics(self) -> dict:
        return {
            "frames_processed":       self.frame_count,
            "faces_detected":         self.faces_detected,
            "faces_recognized":       self.faces_recognized,
            "faces_quality_rejected": self.faces_quality_rejected,
            "unique_visitors":        self.tracker.get_unique_count(),
            "database_stats":         self.database.get_statistics(),
        }

    def shutdown(self):
        self.database.close()
        print("[Pipeline] Shutdown complete")


# ---------------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description="Face Tracking Pipeline")
    parser.add_argument("--video",   type=str,               help="Video file path")
    parser.add_argument("--camera",  type=int, default=None, help="Camera device ID")
    parser.add_argument("--image",   type=str,               help="Single image path")
    parser.add_argument("--config",  type=str, default="config.json")
    parser.add_argument("--display", action="store_true",    help="Show video window")
    parser.add_argument("--output",  type=str,               help="Output video path")
    args = parser.parse_args()

    pipeline = FaceTrackingPipeline(args.config)
    try:
        if args.video:
            stats = pipeline.process_video(args.video, args.display, args.output)
            print("\n[Pipeline] Final stats:")
            for k, v in stats.items():
                if k != "database_stats":
                    print(f"  {k}: {v}")
            db = stats.get("database_stats", {})
            print(f"  total_faces:  {db.get('total_faces')}")
            print(f"  entry_events: {db.get('entry_events')}")
            print(f"  exit_events:  {db.get('exit_events')}")

        elif args.image:
            results = pipeline.process_image(args.image)
            print(f"[Pipeline] Image processed. Found {len(results)} faces.")

        elif args.camera is not None:
            stats = pipeline.process_camera(args.camera, args.display)
            print(f"[Pipeline] Camera done. Unique: {stats.get('unique_visitors')}")

        else:
            parser.print_help()

    finally:
        pipeline.shutdown()


if __name__ == "__main__":
    main()