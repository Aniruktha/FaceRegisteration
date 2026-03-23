"""
Logging Module for System Events

Provides structured logging for:
- System events (startup, shutdown, errors)
- Entry/Exit events with timestamps
- Image saving and path tracking

Logs are stored in structured directories by date.
"""

import logging
import os
import sys
from datetime import datetime
from typing import Optional
import cv2
import json
import numpy as np


class EventLogger:
    """Logger for face tracking system events"""
    
    def __init__(self, config_path: str = "config.json"):
        """Initialize the logger with configuration."""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.log_dir = self.config.get('log_dir', 'logs')
        self.log_level = self.config.get('log_level', 'INFO')
        
        # Create log directory structure
        self.entries_dir = os.path.join(self.log_dir, 'entries')
        self.exits_dir = os.path.join(self.log_dir, 'exits')
        
        os.makedirs(self.entries_dir, exist_ok=True)
        os.makedirs(self.exits_dir, exist_ok=True)
        
        # Set up system logger
        self._setup_system_logger()
        
        print(f"[Logger] Initialized with log directory: {self.log_dir}")
    
    def _setup_system_logger(self):
        """Set up the main system logger."""
        self.logger = logging.getLogger('FaceTracker')
        self.logger.setLevel(getattr(logging, self.log_level))
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        
        # File handler - system events
        log_file = os.path.join(self.log_dir, 'events.log')
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        
        # Add handlers
        self.logger.addHandler(console_handler)
        self.logger.addHandler(file_handler)
    
    def get_date_dir(self) -> str:
        """Get today's date string for directory naming."""
        return datetime.now().strftime('%Y-%m-%d')
    
    def save_entry_image(self, face_image: np.ndarray, face_id: str) -> str:
        """
        Save an entry face image.
        
        Args:
            face_image: Face image to save
            face_id: Face identifier
            
        Returns:
            Path to saved image
        """
        date_dir = self.get_date_dir()
        entry_dir = os.path.join(self.entries_dir, date_dir)
        os.makedirs(entry_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = f"{face_id}_{timestamp}.jpg"
        filepath = os.path.join(entry_dir, filename)
        
        cv2.imwrite(filepath, face_image)
        self.logger.info(f"Saved entry image: {filename}")
        
        return filepath
    
    def save_exit_image(self, face_image: np.ndarray, face_id: str) -> str:
        """
        Save an exit face image.
        
        Args:
            face_image: Face image to save
            face_id: Face identifier
            
        Returns:
            Path to saved image
        """
        date_dir = self.get_date_dir()
        exit_dir = os.path.join(self.exits_dir, date_dir)
        os.makedirs(exit_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = f"{face_id}_{timestamp}.jpg"
        filepath = os.path.join(exit_dir, filename)
        
        cv2.imwrite(filepath, face_image)
        self.logger.info(f"Saved exit image: {filename}")
        
        return filepath
    
    def log_entry(self, face_id: str, frame_number: int, 
                  image_path: str = None, similarity: float = None):
        """
        Log an ENTRY event.
        
        Args:
            face_id: Face identifier
            frame_number: Frame number
            image_path: Path to entry image
            similarity: Match similarity score
        """
        timestamp = datetime.now().isoformat()
        
        msg = f"ENTRY | Face: {face_id} | Frame: {frame_number} | Time: {timestamp}"
        if similarity is not None:
            msg += f" | Similarity: {similarity:.4f}"
        
        self.logger.info(msg)
        
        # Log structured event
        self._log_event('ENTRY', face_id, frame_number, timestamp, image_path)
    
    def log_exit(self, face_id: str, frame_number: int, 
                 image_path: str = None, duration_frames: int = None):
        """
        Log an EXIT event.
        
        Args:
            face_id: Face identifier
            frame_number: Frame number when exited
            image_path: Path to exit image
            duration_frames: How many frames the face was tracked
        """
        timestamp = datetime.now().isoformat()
        
        msg = f"EXIT | Face: {face_id} | Frame: {frame_number} | Time: {timestamp}"
        if duration_frames is not None:
            msg += f" | Duration: {duration_frames} frames"
        
        self.logger.info(msg)
        
        # Log structured event
        self._log_event('EXIT', face_id, frame_number, timestamp, image_path)
    
    def _log_event(self, event_type: str, face_id: str, frame_number: int,
                   timestamp: str, image_path: str = None):
        """
        Log structured event to JSON file.
        
        Args:
            event_type: 'ENTRY' or 'EXIT'
            face_id: Face identifier
            frame_number: Frame number
            timestamp: ISO timestamp
            image_path: Image path
        """
        date_dir = self.get_date_dir()
        events_file = os.path.join(self.log_dir, f'events_{date_dir}.jsonl')
        
        event_data = {
            'event_type': event_type,
            'face_id': face_id,
            'frame_number': frame_number,
            'timestamp': timestamp,
            'image_path': image_path
        }
        
        with open(events_file, 'a') as f:
            f.write(json.dumps(event_data) + '\n')
    
    def log_detection(self, frame_number: int, face_count: int):
        """
        Log face detection event.
        
        Args:
            frame_number: Frame number
            face_count: Number of faces detected
        """
        self.logger.debug(f"Detection | Frame: {frame_number} | Faces: {face_count}")
    
    def log_recognition(self, face_id: str, similarity: float, is_new: bool):
        """
        Log face recognition event.
        
        Args:
            face_id: Face identifier
            similarity: Match similarity
            is_new: Whether this is a new face
        """
        status = "NEW" if is_new else "RETURNING"
        self.logger.info(f"Recognition | Face: {face_id} | Status: {status} | Similarity: {similarity:.4f}")
    
    def log_embedding_created(self, face_id: str):
        """
        Log embedding creation event.
        
        Args:
            face_id: Face identifier
        """
        self.logger.debug(f"Embedding created for face: {face_id}")
    
    def log_error(self, error_message: str, exception: Exception = None):
        """
        Log an error.
        
        Args:
            error_message: Error message
            exception: Exception object
        """
        if exception:
            self.logger.error(f"{error_message} | Exception: {str(exception)}", exc_info=True)
        else:
            self.logger.error(error_message)
    
    def log_info(self, message: str):
        """Log an info message."""
        self.logger.info(message)
    
    def log_warning(self, message: str):
        """Log a warning message."""
        self.logger.warning(message)
    
    def log_debug(self, message: str):
        """Log a debug message."""
        self.logger.debug(message)
    
    def log_startup(self, video_path: str = None):
        """
        Log system startup.
        
        Args:
            video_path: Video file being processed
        """
        self.logger.info("=" * 50)
        self.logger.info("Face Tracking System Started")
        if video_path:
            self.logger.info(f"Video Source: {video_path}")
        self.logger.info("=" * 50)
    
    def log_shutdown(self, statistics: dict = None):
        """
        Log system shutdown.
        
        Args:
            statistics: Final statistics
        """
        self.logger.info("=" * 50)
        self.logger.info("Face Tracking System Shutting Down")
        
        if statistics:
            self.logger.info(f"Statistics:")
            for key, value in statistics.items():
                self.logger.info(f"  {key}: {value}")
        
        self.logger.info("=" * 50)
    
    def get_log_path(self) -> str:
        """Get path to the main log file."""
        return os.path.join(self.log_dir, 'events.log')


if __name__ == "__main__":
    # Test the logger
    logger = EventLogger()
    print("[Logger] Module test - EventLogger class initialized successfully")
    
    # Test logging
    logger.log_startup("test_video.mp4")
    logger.log_entry("person_0001", 100, similarity=0.85)
    logger.log_exit("person_0001", 500, duration_frames=400)
    logger.log_info("Test info message")
    logger.log_warning("Test warning message")
    logger.log_error("Test error message")
    
    statistics = {
        'total_faces': 5,
        'total_entries': 5,
        'total_exits': 3,
        'frames_processed': 1000
    }
    logger.log_shutdown(statistics)