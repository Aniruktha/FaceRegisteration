"""
Database Module using SQLite

Stores face embeddings and event logs in SQLite database.
Provides CRUD operations for faces and events tables.
"""

import sqlite3
import numpy as np
import json
import os
from typing import Optional, List, Dict, Tuple
from datetime import datetime
import pickle


class FaceDatabase:
    """SQLite database for face tracking"""
    
    def __init__(self, config_path: str = "config.json", db_path: str = None):
        """Initialize the database with configuration."""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.db_path = db_path or self.config.get('db_path', 'face_tracker.db')
        self.conn = None
        self._initialize_database()
    
    def _initialize_database(self):
        """Create database and tables if they don't exist."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        
        # Create faces table
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS faces (
                id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                first_seen_frame INTEGER
            )
        ''')
        
        # Create events table
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                face_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                image_path TEXT,
                frame_number INTEGER,
                metadata TEXT,
                FOREIGN KEY (face_id) REFERENCES faces(id)
            )
        ''')
        
        # Create indexes for performance
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_events_face_id ON events(face_id)')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp)')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)')
        
        self.conn.commit()
        print(f"[Database] Initialized at {self.db_path}")
    
    def add_face(self, face_id: str, embedding: np.ndarray, 
                 first_seen_frame: int = None) -> bool:
        """
        Add a new face to the database.
        
        Args:
            face_id: Unique face identifier
            embedding: Face embedding vector
            first_seen_frame: Frame number when first seen
            
        Returns:
            True if successful
        """
        try:
            # Convert embedding to bytes for storage
            embedding_bytes = pickle.dumps(embedding)
            timestamp = datetime.now().isoformat()
            
            self.conn.execute(
                'INSERT INTO faces (id, embedding, created_at, first_seen_frame) VALUES (?, ?, ?, ?)',
                (face_id, embedding_bytes, timestamp, first_seen_frame)
            )
            self.conn.commit()
            print(f"[Database] Added face: {face_id}")
            return True
        except sqlite3.IntegrityError:
            print(f"[Database] Face {face_id} already exists")
            return False
    
    def get_face(self, face_id: str) -> Optional[Tuple[str, np.ndarray, str, int]]:
        """
        Get a face by ID.
        
        Args:
            face_id: Face identifier
            
        Returns:
            Tuple of (id, embedding, created_at, first_seen_frame) or None
        """
        cursor = self.conn.execute(
            'SELECT id, embedding, created_at, first_seen_frame FROM faces WHERE id = ?',
            (face_id,)
        )
        row = cursor.fetchone()
        
        if row:
            embedding = pickle.loads(row['embedding'])
            return (row['id'], embedding, row['created_at'], row['first_seen_frame'])
        return None
    
    def get_all_faces(self) -> Dict[str, np.ndarray]:
        """
        Get all faces as a dictionary.
        
        Returns:
            Dictionary of {face_id: embedding}
        """
        faces = {}
        cursor = self.conn.execute('SELECT id, embedding FROM faces')
        
        for row in cursor:
            faces[row['id']] = pickle.loads(row['embedding'])
        
        return faces
    
    def update_face(self, face_id: str, embedding: np.ndarray) -> bool:
        """
        Update a face's embedding.
        
        Args:
            face_id: Face identifier
            embedding: New embedding
            
        Returns:
            True if updated
        """
        try:
            embedding_bytes = pickle.dumps(embedding)
            self.conn.execute(
                'UPDATE faces SET embedding = ? WHERE id = ?',
                (embedding_bytes, face_id)
            )
            self.conn.commit()
            return True
        except Exception as e:
            print(f"[Database] Error updating face: {e}")
            return False
    
    def delete_face(self, face_id: str) -> bool:
        """
        Delete a face from the database.
        
        Args:
            face_id: Face identifier
            
        Returns:
            True if deleted
        """
        try:
            self.conn.execute('DELETE FROM faces WHERE id = ?', (face_id,))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"[Database] Error deleting face: {e}")
            return False
    
    def add_event(self, face_id: str, event_type: str, 
                  image_path: str = None, frame_number: int = None,
                  metadata: dict = None) -> int:
        """
        Add an event to the database.
        
        Args:
            face_id: Face identifier
            event_type: 'ENTRY' or 'EXIT'
            image_path: Path to saved image
            frame_number: Frame number
            metadata: Additional metadata
            
        Returns:
            Event ID
        """
        timestamp = datetime.now().isoformat()
        metadata_json = json.dumps(metadata) if metadata else None
        
        cursor = self.conn.execute(
            '''INSERT INTO events (face_id, timestamp, event_type, image_path, frame_number, metadata) 
               VALUES (?, ?, ?, ?, ?, ?)''',
            (face_id, timestamp, event_type, image_path, frame_number, metadata_json)
        )
        self.conn.commit()
        
        print(f"[Database] Added {event_type} event for {face_id}")
        return cursor.lastrowid
    
    def get_events(self, face_id: str = None, event_type: str = None,
                   limit: int = 100) -> List[Dict]:
        """
        Get events from the database.
        
        Args:
            face_id: Filter by face ID
            event_type: Filter by event type
            limit: Maximum number of events
            
        Returns:
            List of event dictionaries
        """
        query = 'SELECT * FROM events WHERE 1=1'
        params = []
        
        if face_id:
            query += ' AND face_id = ?'
            params.append(face_id)
        
        if event_type:
            query += ' AND event_type = ?'
            params.append(event_type)
        
        query += ' ORDER BY timestamp DESC LIMIT ?'
        params.append(limit)
        
        cursor = self.conn.execute(query, params)
        
        events = []
        for row in cursor:
            event = {
                'id': row['id'],
                'face_id': row['face_id'],
                'timestamp': row['timestamp'],
                'event_type': row['event_type'],
                'image_path': row['image_path'],
                'frame_number': row['frame_number'],
                'metadata': json.loads(row['metadata']) if row['metadata'] else None
            }
            events.append(event)
        
        return events
    
    def get_entry_events(self, face_id: str = None) -> List[Dict]:
        """Get all ENTRY events."""
        return self.get_events(face_id=face_id, event_type='ENTRY')
    
    def get_exit_events(self, face_id: str = None) -> List[Dict]:
        """Get all EXIT events."""
        return self.get_events(face_id=face_id, event_type='EXIT')
    
    def get_face_count(self) -> int:
        """Get total number of unique faces."""
        cursor = self.conn.execute('SELECT COUNT(*) as count FROM faces')
        return cursor.fetchone()['count']
    
    def get_event_count(self, event_type: str = None) -> int:
        """
        Get total number of events.
        
        Args:
            event_type: Filter by event type
            
        Returns:
            Event count
        """
        if event_type:
            cursor = self.conn.execute(
                'SELECT COUNT(*) as count FROM events WHERE event_type = ?',
                (event_type,)
            )
        else:
            cursor = self.conn.execute('SELECT COUNT(*) as count FROM events')
        
        return cursor.fetchone()['count']
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            print("[Database] Connection closed")
    
    def get_statistics(self) -> Dict:
        """
        Get database statistics.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'total_faces': self.get_face_count(),
            'total_events': self.get_event_count(),
            'entry_events': self.get_event_count('ENTRY'),
            'exit_events': self.get_event_count('EXIT')
        }


if __name__ == "__main__":
    # Test the database
    db = FaceDatabase()
    print("[Database] Module test - FaceDatabase class initialized successfully")
    
    # Test adding a face
    test_embedding = np.random.rand(512)
    db.add_face('test_person', test_embedding, 0)
    
    # Test getting all faces
    faces = db.get_all_faces()
    print(f"[Database] Total faces: {len(faces)}")
    
    # Test adding events
    db.add_event('test_person', 'ENTRY', image_path='test.jpg', frame_number=0)
    db.add_event('test_person', 'EXIT', image_path='test_exit.jpg', frame_number=100)
    
    # Test statistics
    stats = db.get_statistics()
    print(f"[Database] Statistics: {stats}")
    
    db.close()