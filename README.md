# Face Tracking Pipeline - AI Application

# Demo video link : 

https://www.loom.com/share/e5b5158d685546caad183d1e42259818

A real-time AI pipeline that detects → identifies → tracks → logs → counts unique faces from video streams.

---

## 1. AI Planning Document

### Problem Statement
Build an AI-driven unique visitor counter that processes video streams to detect, track, and recognize faces in real-time. The system should automatically register new faces upon first detection, recognize them in subsequent frames, and track them continuously until they exit the frame.

### Objectives
- Detect multiple faces in real-time video streams
- Generate unique embeddings for each detected face
- Track faces across frames using IoU-based association
- Recognize returning visitors by matching embeddings
- Log entry/exit events with timestamps and face images
- Maintain accurate unique visitor count

### Pipeline

Video → Background Subtraction → Detection → Quality Assessment → Alignment → Embedding → Matching → Tracking → Logging

### Technical Approach

#### 1. Face Detection
- **Model**: YuNet (OpenCV DNN-based face detector)
- **Why**: Fast, accurate, built into OpenCV, works well for multi-face scenes
- **Output**: Bounding boxes + 5-point facial landmarks

#### 2. Face Recognition  
- **Model**: SFace (OpenCV FaceRecognizerSF)
- **Why**: State-of-the-art accuracy, produces discriminative 128-dim embeddings
- **Embedding**: 128-dimensional L2-normalized vector

#### 3. Face Matching
- **Method**: Cosine similarity between embeddings
- **Threshold**: 0.50 (tuned for SFace)
- **Gallery Updates**: EMA (alpha=0.15) for continuous improvement

#### 4. Tracking & Entry/Exit Logic
- **Temporal Confirmation**: 8 consecutive detections required before registration
- **Exit Detection**: 150 frames (~6 seconds) without detection = exit
- **Unique Tracking**: Each person gets exactly ONE entry and ONE exit event

### Key Design Decisions
1. **Detection Skip**: Process every frame for accuracy (configurable)
2. **Minimum Face Size**: 50 pixels to filter false positives
3. **Exit Threshold**: 150 frames to prevent false exits during brief occlusions
4. **Re-entry Disabled**: Prevent duplicate counting when same person returns
5. **Quality Gating**: Skip embedding on low-quality frames to prevent false positives

---

## 2. Features List

### Core Features
- [x] **Multi-face Detection**: Detect multiple simultaneous faces per frame
- [x] **Face Recognition**: Generate 128-dimensional embeddings using SFace
- [x] **Face Tracking**: IoU-based tracking across frames
- [x] **Visitor Counting**: Track unique visitors (entry/exit events)
- [x] **Auto-registration**: Automatically register new faces
- [x] **Returning Recognition**: Match against stored gallery
- [x] **Event Logging**: Record timestamps and face images

### Quality Features
- [x] **Blur Tolerance**: Handle blurry/low-quality video input
- [x] **Quality Assessment**: Evaluate blur, brightness, size
- [x] **Temporal Confirmation**: Prevent ghost detections
- [x] **Variance Filtering**: Reject inconsistent embeddings

### System Features
- [x] **Video File Processing**: Process MP4, AVI, MKV files
- [x] **Camera Feed Support**: Webcam and RTSP stream ready
- [x] **SQLite Database**: Persistent storage of faces and events
- [x] **Image Storage**: Save entry/exit face images
- [x] **Configurable Parameters**: JSON-based configuration
- [x] **Real-time Display**: Live visualization with face boxes

---

## 3. Compute Load Estimation

### CPU Processing (No GPU)

| Video Resolution | Estimated FPS | Notes |
|------------------|---------------|-------|
| 640x480 | 8-12 FPS | Single core utilization |
| 1280x720 | 5-8 FPS | HD processing |
| 1920x1080 | 2-5 FPS | Full HD, slower |
| 3840x2160 | 1-2 FPS | 4K, very slow |

### GPU Processing (With ONNX Runtime GPU)

| Video Resolution | Estimated FPS | Notes |
|------------------|---------------|-------|
| 640x480 | 25-30 FPS | Near real-time |
| 1280x720 | 20-25 FPS | Smooth HD processing |
| 1920x1080 | 15-20 FPS | Full HD |
| 3840x2160 | 8-12 FPS | 4K viable |

### Resource Requirements

**Minimum (CPU)**
- CPU: Intel i5 or equivalent (4+ cores)
- RAM: 4GB
- Storage: 500MB for models + database

**Recommended (GPU)**
- CPU: Intel i7 or equivalent
- RAM: 8GB
- GPU: NVIDIA with 4GB VRAM
- Storage: 1GB

### Optimization Tips
1. Set `detection_skip: 2` to process every 2nd frame
2. Use `max_frame_width: 960` for faster processing
3. Enable ONNX Runtime GPU for significant speedup
4. Reduce input video resolution

---

## 4. Setup Instructions

### Prerequisites
```bash
# Python 3.8+
python --version

# Install dependencies
pip install -r requirements.txt
```

### Requirements.txt
```
numpy==1.26.4
opencv-python==4.9.0.80
onnxruntime==1.24.4
```

### Download Models
```bash
# Models are automatically downloaded on first run
# Or manually download from OpenCV GitHub:
# - face_detection_yunet_2023mar.onnx
# - face_recognition_sface_2021dec.onnx
```

### Configuration
Copy `config.json` and customize as needed (see Section 6).

### Running the Application

**Process video file with display:**
```bash
python main.py --video video_sample1.mp4 --display
```

**Process video and save output:**
```bash
python main.py --video input.mp4 --output output.mp4
```

**Process single image:**
```bash
python main.py --image photo.jpg
```

**Process camera feed:**
```bash
python main.py --camera 0 --display
```

---

## 5. Assumptions Made

### Operational Assumptions
1. **Single video source**: System processes one video stream at a time
2. **Frontal/semi-frontal faces**: YuNet optimized for front-facing faces
3. **Adequate lighting**: Minimum brightness required for detection
4. **Visible landmarks**: 5-point landmarks must be detectable

### Technical Assumptions
1. **Same person = same embedding**: Identity consistent across frames
2. **Different people = different embeddings**: Sufficient discriminability
3. **Quality over quantity**: Better to miss bad detections than false positives
4. **No significant occlusions**: Face should be mostly visible

### Environmental Assumptions
1. **Reasonably stable video**: Not extremely jittery or low FPS
2. **Clear entry/exit**: Faces should fully enter/leave frame
3. **No severe overlapping**: Severely overlapping faces may track as one

---

## 6. Sample Configuration

```json
{
  "detection_skip": 1,
  "exit_frame_threshold": 150,
  "similarity_threshold": 0.50,
  "gallery_update_alpha": 0.01,
  "face_padding": 0.3,
  "min_face_size": 50,
  "yunet_confidence": 0.75,
  "blur_threshold": 2.5,
  "brightness_min": 30,
  "brightness_max": 230,
  "confirm_frames": 8,
  "pending_track_max_age": 80,
  "embedding_variance_threshold": 0.35,
  "initial_scan_frames": 40,
  "video_source": "video_sample1.mp4",
  "db_path": "face_tracker.db",
  "log_dir": "logs",
  "image_format": "jpg",
  "log_level": "INFO",
  "max_frame_width": 1280,
  "display_every": 1,
  "enable_reentry": false
}
```

### Parameter Explanations

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `yunet_confidence` | Minimum detection confidence (0-1) | 0.75 |
| `min_face_size` | Minimum face size in pixels | 50 |
| `similarity_threshold` | Min similarity for match | 0.50 |
| `blur_threshold` | Max blur (Laplacian variance) | 2.5 |
| `confirm_frames` | Frames to confirm identity | 8 |
| `exit_frame_threshold` | Frames before exit | 150 |

---

## 7. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FACE TRACKING PIPELINE                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────┐    ┌───────────┐    ┌─────────────┐    ┌──────────┐ │
│  │  Video   │───▶│ Detector  │───▶│ Recognizer  │───▶│ Matcher  │ │
│  │  Frame   │    │  (YuNet)  │    │   (SFace)   │    │ Cosine   │ │
│  └──────────┘    └───────────┘    └─────────────┘    └──────────┘ │
│                                              │            │        │
│                                              ▼            ▼        │
│                                        ┌─────────────────────────┐ │
│                                        │      FACE TRACKER       │ │
│                                        │  - State Management     │ │
│                                        │  - Entry/Exit Logic     │ │
│                                        │  - Temporal Confirm     │ │
│                                        └─────────────────────────┘ │
│                                              │                       │
│                                              ▼                       │
│  ┌──────────────────────────────────────────────────────────────┐ │
│  │                      OUTPUT HANDLERS                         │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │ │
│  │  │  Database   │  │    Logger   │  │  Image Storage      │  │ │
│  │  │  (SQLite)   │  │ (events.log)│  │ (entries/exits dirs)│  │ │
│  │  └─────────────┘  └─────────────┘  └─────────────────────┘  │ │
│  └──────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

### Pipeline Flow

1. **Frame Input**: Video frame captured from camera/video file
2. **Face Detection**: YuNet detects faces with 5-point landmarks
3. **Quality Assessment**: Blur, brightness, size checks
4. **Face Alignment**: Affine transformation using landmarks
5. **Embedding Generation**: SFace creates 128-dim feature vector
6. **Face Matching**: Cosine similarity against gallery
7. **Tracking**: IoU-based bbox propagation + embedding matching
8. **Event Handling**: ENTRY/EXIT events fired once per unique person
9. **Logging**: Database, files, and image storage

---

## 8. Module Description

| Module | File | Description |
|--------|------|-------------|
| Detection | `detector.py` | YuNet face detection with quality gating |
| Recognition | `recognizer.py` | SFace embeddings with alignment |
| Matching | `matching.py` | Cosine similarity with EMA updates |
| Tracking | `tracker.py` | State management + entry/exit logic |
| Database | `database.py` | SQLite storage for faces/events |
| Logging | `logger.py` | File + JSON event logging |
| Orchestration | `main.py` | Pipeline coordinator |

---

## 9. Output Structure

```
logs/
├── events.log
├── events_2026-03-22.jsonl
├── entries/
│   └── 2026-03-22/
│       ├── person_0001_20260322_112000_060624.jpg
│       └── ...
└── exits/
    └── 2026-03-22/
        ├── person_0001_20260322_112231_281434.jpg
        └── ...

face_tracker.db (SQLite database)
```

### Database Schema

**faces table:**
- `id`: Face unique identifier
- `embedding`: 128-dim vector (stored as blob)
- `created_at`: Registration timestamp

**events table:**
- `id`: Event ID
- `face_id`: Face identifier
- `timestamp`: ISO 8601 timestamp
- `event_type`: ENTRY or EXIT
- `image_path`: Path to saved face image
- `frame_number`: Frame number

---

## 10. Troubleshooting

### No faces detected
- Check video format and quality
- Lower `yunet_confidence` to 0.6
- Reduce `min_face_size` to 40

### Same face registered multiple times
- Lower `similarity_threshold` to 0.45
- Increase `confirm_frames`

### Too many false positives
- Increase `yunet_confidence` to 0.85
- Increase `blur_threshold` to 4.0
- Increase `min_face_size` to 60

### Performance issues
- Increase `detection_skip` to 2
- Reduce `max_frame_width` to 960
- Use GPU acceleration

---

## 11. Demo Video

link: https://www.loom.com/share/e5b5158d685546caad183d1e42259818

To see the system in action:
1. Run: `python main.py --video video_sample1.mp4 --display`
2. Watch the green bounding boxes track faces
3. Check logs/ directory for entry/exit events

---


This project is a part of a hackathon run by https://katomaran.com
