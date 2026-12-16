# FaceAttend – Face Recognition Attendance Management System

[![Python](https://img.shields.io/badge/python-3.10%2B%20%7C%203.14-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-green)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A production-ready, real-time **Face Recognition Attendance Management System** with multi-camera support, gesture-based sign-out, anti-spoofing liveness detection, FAISS-accelerated face matching, intelligent alert detection, and an admin dashboard.

**Tested on:** Windows 11 with Python 3.14.3, ACTIVE Pixel 3.0 IP camera (RTSP over LAN).

---

## ✅ Features Developed (Phase 1 – Complete)

| Feature | Status | Description |
|---|---|---|
| **Face Recognition** | ✅ Done | 128-d ResNet (dlib) embeddings, HOG/CNN detection, tolerance-tunable matching |
| **Multi-Camera Support** | ✅ Done | Thread-per-camera RTSP/webcam/file streams with CameraManager singleton |
| **RTSP Resilience** | ✅ Done | Exponential backoff reconnection (5s→30s cap), TCP transport, read timeouts |
| **Live WebSocket Stream** | ✅ Done | MJPEG over WebSocket with non-blocking face recognition (ThreadPoolExecutor) |
| **Gesture Sign-Out** | ✅ Done | MediaPipe hand wave detection (4+ wrist oscillations) for clock-out |
| **Anti-Spoofing** | ✅ Done | Laplacian variance heuristic + optional ONNX model mode |
| **FAISS Vector Index** | ✅ Done | Optional FAISS flat-L2 nearest-neighbour, auto-falls back to numpy linear scan |
| **Attendance Engine** | ✅ Done | Cooldown-based dedup, auto-IN on face detect, wave gesture → OUT |
| **Alert System** | ✅ Done | Unknown face, spoof attempt, zone entry, gesture sign-out alerts |
| **JWT Authentication** | ✅ Done | Stateless token auth on all API endpoints |
| **Admin Dashboard** | ✅ Done | Bootstrap 5 SPA: persons, cameras, attendance, alerts tabs |
| **Excel/PDF/CSV Reports** | ✅ Done | Date-filtered attendance reports via openpyxl/ReportLab/stdlib csv |
| **Email Notifications** | ✅ Done | SMTP/TLS alert emails (configurable) |
| **Geo-Fencing API** | ✅ Done | Zone management + radius-based fence checking |
| **Edge Sync API** | ✅ Done | Endpoints for edge device synchronisation |
| **Person Tagging** | ✅ Done | Pin a person so they stay highlighted on screen (live + playback) until the tag is removed |
| **Playback** | ✅ Done | Play recorded video files/URLs through the same annotated pipeline; tags apply there too |
| **Docker Deployment** | ✅ Done | Dockerfile + docker-compose with volume mounts |

## 🔜 Features Pending (Phase 2+)

| Feature | Phase | Notes |
|---|---|---|
| ArcFace / FaceNet model swap | Phase 2 | Replace dlib with higher-accuracy models |
| Mobile app (React Native) | Phase 2 | Employee attendance views, push notifications |
| Geo-fencing + face recognition combo | Phase 2 | Location-aware attendance verification |
| Cloud + Edge hybrid deployment | Phase 3 | ONNX runtime on edge devices, cloud aggregation |
| Late-arrival prediction (ML analytics) | Phase 3 | Time-series analysis on attendance patterns |
| Multi-tenant support | Phase 3 | Organisation isolation, per-tenant DB |
| Biometric multi-factor | Future | Combine face + fingerprint or voice |
| Real-time analytics dashboard | Future | Live charts, camera health monitoring |

---

## 📋 Software Requirements

| Requirement | Minimum | Tested / Recommended |
|---|---|---|
| **Python** | 3.10 | 3.14.3 (tested) |
| **Operating System** | Linux (Ubuntu 20.04+), macOS 12+, Windows 10+ | Windows 11 (tested) |
| **CMake** | 3.18+ | Latest |
| **C++ Compiler** | GCC 9+ / Clang 10+ / MSVC 2019+ | MSVC 2022 (tested) |
| **pip** | 21+ | Latest |
| **Docker** *(optional)* | 20.10+ | 24+ |
| **docker-compose** *(optional)* | 1.29+ | 2.20+ |
| **PostgreSQL** *(optional, for production)* | 13+ | 16+ |

> **Python 3.14 Note:** Requires `setuptools<81` for `pkg_resources` compatibility (used by `face_recognition_models`). Install with `pip install "setuptools<81"` before other packages.

### Python Libraries (see `requirements.txt`)

| Category | Package | Pinned | Tested |
|---|---|---|---|
| Web Framework | FastAPI + Uvicorn | 0.111 / 0.29 | 0.135 / 0.44 |
| WebSocket | websockets | 12.0 | 16.0 |
| Computer Vision | OpenCV (headless) | 4.9.0.80 | 4.12.0.86 |
| Face Recognition | face_recognition + dlib | 1.3.0 | 1.3.0 / 20.0.1 |
| Gesture Detection | MediaPipe | 0.10.11 | 0.10.33 (Tasks API) |
| Numerical | NumPy, Pillow | 1.26.4 / 12.1.1 | 2.4.4 / 12.1.1 |
| Vector Search | faiss-cpu *(optional)* | 1.8.0 | – |
| Liveness | onnxruntime *(optional)* | – | – |
| Database | SQLAlchemy 2.0 + aiosqlite | 2.0.29 / 0.20.0 | 2.0.49 / 0.22.1 |
| Config | Pydantic + pydantic-settings | 2.7.1 / 2.2.1 | 2.13.0 / 2.13.1 |
| Auth | python-jose, passlib | 3.4.0 / 1.7.4 | 3.4.0 / 1.7.4 |
| Reports | openpyxl, ReportLab | 3.1.2 / 4.1.0 | 3.1.2 / 4.1.0 |
| Notifications | aiosmtplib | 3.0.1 | 3.0.1 |
| Testing | pytest, pytest-asyncio, pytest-cov | 8.2 / 0.23 / 5.0 | 8.2 / 0.23 / 5.0 |

### System Libraries (Linux)

```bash
sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev \
    libx11-dev libgtk-3-dev libboost-python-dev libgl1 libglib2.0-0
```

### System Libraries (Windows)

- **Visual Studio Build Tools 2019+** with C++ Desktop workload (for dlib compilation)
- **CMake** (added to PATH)

---

## 🖥️ Hardware Requirements

### Minimum (Development / Small Deployment)

| Component | Specification |
|---|---|
| **CPU** | 4 cores (x86-64 with SSE4.2 / AVX) |
| **RAM** | 4 GB |
| **Storage** | 2 GB free disk space |
| **GPU** | Not required (HOG detection runs on CPU) |
| **Camera** | USB webcam (640×480 @ 15 FPS) |

### Recommended (Production / Multi-Camera)

| Component | Specification |
|---|---|
| **CPU** | 8+ cores (Intel i7 / AMD Ryzen 7 or better) |
| **RAM** | 8–16 GB |
| **Storage** | 10+ GB SSD (for face images, snapshots, database) |
| **GPU** | NVIDIA GPU with CUDA support *(optional – enables CNN face detection)* |
| **Camera** | IP / RTSP cameras (1080p @ 30 FPS); multiple cameras supported |
| **Network** | Gigabit Ethernet for RTSP streams |

### Tested Hardware

| Component | Details |
|---|---|
| **Camera** | ACTIVE Pixel 3.0 IP camera (3MP, 2288×1288 native, RTSP over LAN) |
| **OS** | Windows 11 |
| **CPU** | x86-64 (tested on consumer hardware) |
| **Network** | LAN Ethernet (camera connected via Ethernet cable) |

### Scaling Notes

- Each active camera stream uses ~1 CPU core and ~200–500 MB RAM.
- FAISS vector index (when installed) significantly speeds up face matching for 100+ registered persons.
- For 1000+ registered faces, consider GPU-accelerated detection (`FACE_DETECTION_MODEL=cnn`).
- For very large deployments (10k+ faces), consider FAISS IVF indexes (code supports flat L2 by default).

---

## 🧠 System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Admin Dashboard (SPA)                        │
│            HTML / Bootstrap 5 / Vanilla JS / WebSocket               │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ REST + WebSocket
┌──────────────────────────▼──────────────────────────────────────────┐
│                    FastAPI Backend (Python 3.10–3.14)                 │
│  /api/auth  /api/persons  /api/cameras  /api/attendance              │
│  /api/alerts  /api/reports  /ws/stream/{camera_id}                   │
└──────┬──────────────┬─────────────────┬────────────────┬────────────┘
       │              │                 │                │
┌──────▼──────┐ ┌─────▼──────┐ ┌───────▼──────┐ ┌──────▼────────┐
│    Face     │ │  Gesture   │ │  Attendance  │ │    Alert      │
│ Recognition │ │ Detection  │ │    Engine    │ │   Service     │
│  Pipeline   │ │ (MediaPipe)│ │  (cooldown,  │ │  (DB + Email) │
│(face_recog.)│ │            │ │  dedup)      │ │               │
└──────┬──────┘ └────────────┘ └──────────────┘ └───────────────┘
       │
┌──────▼──────┐ ┌─────────────┐
│  Liveness   │ │ Vector Index│
│  Checker    │ │ (FAISS /    │
│(anti-spoof) │ │  linear)    │
└─────────────┘ └─────────────┘
       │
┌──────▼──────────────────────────────────────────────────────────────┐
│               Camera Manager (threading, one thread/camera)          │
│  Webcam (cv2.VideoCapture)  ·  RTSP (TCP)  ·  HTTP  ·  File         │
│  Exponential backoff reconnection  ·  Crash-proof processing loop    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                  SQLite / PostgreSQL (SQLAlchemy async)               │
│  persons · cameras · attendance_logs · alerts                        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🧰 Tech Stack

| Layer | Technology | Reason |
|---|---|---|
| **Backend** | FastAPI + Uvicorn | Async, fast, auto-docs (OpenAPI) |
| **Face Detection** | dlib HOG / CNN (via `face_recognition`) | Battle-tested, good accuracy |
| **Face Recognition** | 128-d ResNet embeddings (dlib) | Low memory, fast CPU inference |
| **Liveness Detection** | Laplacian-variance heuristic + optional ONNX model | Anti-spoofing for photo/video attacks |
| **Vector Search** | FAISS (flat L2) with linear fallback | Fast nearest-neighbour matching |
| **Gesture Detection** | MediaPipe Hands (Tasks API + legacy) | Real-time, no GPU needed |
| **Video I/O** | OpenCV `VideoCapture` (RTSP TCP) | RTSP, webcam, files |
| **Database** | SQLAlchemy 2.0 async + SQLite / PostgreSQL | Async-native ORM |
| **Auth** | JWT (python-jose) | Stateless, easy to extend |
| **Reports** | openpyxl (Excel) + ReportLab (PDF) | Industry standard |
| **Notifications** | aiosmtplib (email) | Async SMTP/TLS |
| **Frontend** | Bootstrap 5 + WebSocket | Lightweight, no build step |
| **Container** | Docker + docker-compose | Easy deployment |

---

## 📁 Project Structure

```
faced/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI entry point, lifespan, route mounting
│   ├── api/                 # FastAPI routers + schemas + auth
│   │   ├── alerts.py        # Alert CRUD + acknowledge endpoint
│   │   ├── attendance.py    # Attendance log queries
│   │   ├── auth.py          # JWT token creation/verification
│   │   ├── auth_router.py   # Login endpoint
│   │   ├── cameras.py       # Camera CRUD + start/stop endpoints
│   │   ├── edge_sync.py     # Edge device sync API
│   │   ├── geo_zones.py     # Geo-fence zone management
│   │   ├── mobile.py        # Mobile API endpoints
│   │   ├── persons.py       # Person CRUD + photo upload + face encoding
│   │   ├── reports.py       # Excel/PDF report generation endpoints
│   │   ├── schemas.py       # Pydantic request/response models
│   │   └── websocket.py     # WebSocket MJPEG stream (ThreadPoolExecutor)
│   ├── core/                # CV / business logic
│   │   ├── attendance_logic.py       # Cooldown, dedup, IN/OUT state machine
│   │   ├── camera_stream.py          # Thread-per-camera with reconnection
│   │   ├── face_recognition_pipeline.py  # Detection + embedding + matching
│   │   ├── gesture_detection.py      # MediaPipe wave detector (Tasks API)
│   │   ├── liveness.py               # Anti-spoofing / liveness checker
│   │   ├── onnx_inference.py         # ONNX runtime edge inference
│   │   └── vector_index.py           # FAISS / linear nearest-neighbour
│   ├── models/              # SQLAlchemy ORM models + DB session
│   │   └── database.py      # Async engine, session factory, init_db()
│   └── services/            # Higher-level services
│       ├── alert_service.py          # Alert creation + email dispatch
│       ├── geo_fence_service.py      # Geo-fence checking logic
│       ├── recognition_service.py    # Per-camera processing worker
│       └── report_service.py         # Excel/PDF report generation
├── config/
│   └── __init__.py          # Pydantic Settings (env vars / .env)
├── data/                    # Runtime data (created on first run)
│   ├── attendance.db        # SQLite database
│   ├── encodings/           # Face encoding .pkl files
│   ├── faces/               # Uploaded face photos
│   ├── snapshots/           # Alert snapshot images
│   └── models/              # ML models
│       └── hand_landmarker.task  # MediaPipe hand model (7.8 MB)
├── frontend/                # Single-page admin dashboard
│   ├── index.html
│   └── static/
│       ├── css/style.css
│       └── js/app.js        # SPA logic + WebSocket auto-reconnect
├── scripts/
│   ├── init_db.py           # CLI: create database tables
│   └── register_face.py     # CLI: register a person from photo
├── tests/                   # pytest test suite
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_attendance_logic.py
│   ├── test_face_recognition.py
│   ├── test_geo_fence.py
│   ├── test_gesture_detection.py
│   ├── test_liveness.py
│   ├── test_new_features_api.py
│   ├── test_onnx_inference.py
│   └── test_vector_index.py
├── docker/
│   ├── Dockerfile
│   ├── Dockerfile.edge      # Edge device image
│   └── docker-compose.yml
├── requirements.txt
├── requirements-edge.txt    # Minimal deps for edge deployment
├── pyproject.toml           # pytest / coverage configuration
└── .gitignore
```

---

## ⚙️ Installation & Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/ShaktyThe1/faced.git
cd faced
```

### 2. Create Virtual Environment

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Windows (CMD)
.venv\Scripts\activate.bat
```

### 3. Install Dependencies

```bash
# Python 3.14+ only: install compatible setuptools first
pip install "setuptools<81"

# Install all requirements
pip install -r requirements.txt

# Also install face_recognition_models (required by face_recognition)
pip install face_recognition_models
```

> **Note:** `face_recognition` requires `dlib` which compiles from source.
> - **Linux:** `sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev`
> - **Windows:** Install Visual Studio Build Tools with C++ Desktop workload + CMake
> - **macOS:** `brew install cmake`

### 4. Download MediaPipe Hand Model

The gesture detection module requires the MediaPipe hand landmarker model:

```bash
mkdir -p data/models

# Download the model (7.8 MB)
curl -L -o data/models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

On Windows (PowerShell):
```powershell
New-Item -ItemType Directory -Force -Path data\models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "data\models\hand_landmarker.task"
```

### 5. Initialise the Database

```bash
python scripts/init_db.py
```

### 6. Run the Server

```bash
# Set PYTHONPATH so imports resolve correctly
# Linux / macOS:
PYTHONPATH=. uvicorn app.main:app --reload --reload-dir app --reload-dir config --host 0.0.0.0 --port 8000

# Windows (PowerShell):
$env:PYTHONPATH="."; uvicorn app.main:app --reload --reload-dir app --reload-dir config --host 0.0.0.0 --port 8000
```

> **Important:** Use `--reload-dir app --reload-dir config` to prevent the reload watcher from monitoring `.venv/` and `data/`.

Open **http://localhost:8000** in your browser.  
Default credentials: `admin` / `changeme` (override via `ADMIN_USERNAME` and `ADMIN_PASSWORD` environment variables in production).

API docs: **http://localhost:8000/api/docs**

---

## 🐳 Docker

```bash
cd docker
docker-compose up --build
```

The container exposes port **8000** and mounts `data/` and `reports/` as volumes for persistence.

---

## 🔧 Configuration

All settings can be overridden via environment variables or a `.env` file in the project root:

| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | `change-me-…` | JWT signing key |
| `ADMIN_USERNAME` | `admin` | Admin login username |
| `ADMIN_PASSWORD` | `changeme` | Admin login password |
| `LOGIN_MAX_ATTEMPTS` | `5` | Failed logins allowed per window before lockout (brute-force protection) |
| `LOGIN_WINDOW_SECONDS` | `300` | Sliding window (seconds) for login rate limiting |
| `ENCODINGS_KEY` | *(empty)* | AES-GCM key for encrypting face encodings at rest; auto-generates a dev key if unset |
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/attendance.db` | SQLAlchemy async URL |
| `FACE_RECOGNITION_TOLERANCE` | `0.55` | Distance threshold (lower = stricter) |
| `FACE_DETECTION_MODEL` | `hog` | `hog` (CPU) or `cnn` (GPU) |
| `ATTENDANCE_COOLDOWN_SECONDS` | `30` | Minimum gap between same-person events |
| `GESTURE_SIGNOUT_ENABLED` | `true` | Enable wave→sign-out |
| `GESTURE_MIN_DETECTION_CONFIDENCE` | `0.7` | MediaPipe hand detection confidence |
| `LIVENESS_ENABLED` | `true` | Enable anti-spoofing liveness checks |
| `LIVENESS_LAPLACIAN_THRESHOLD` | `40.0` | Laplacian variance threshold (tune per environment) |
| `LIVENESS_MODEL_PATH` | *(empty)* | Optional ONNX model path for model-based liveness |
| `VECTOR_INDEX_USE_FAISS` | `true` | Use FAISS for face matching (falls back to linear if unavailable) |
| `ALERT_UNKNOWN_FACE` | `true` | Alert on unknown face |
| `ALERT_THROTTLE_SECONDS` | `60` | Minimum gap between repeated alerts of the same type/camera/person (anti-spam) |
| `ALERT_EMAIL_ENABLED` | `false` | Send email alerts |
| `SMTP_HOST` | `smtp.gmail.com` | SMTP server |
| `SMTP_PORT` | `587` | SMTP port |
| `SMTP_USERNAME` / `SMTP_PASSWORD` | `` | SMTP credentials |
| `GEO_FENCE_ENABLED` | `true` | Enable geo-fencing |
| `GEO_FENCE_DEFAULT_RADIUS_METERS` | `100.0` | Default geo-fence radius |
| `PHOTO_MAX_UPLOAD_MB` | `10` | Maximum face-photo upload size (MB) |
| `PHOTO_ALLOWED_EXTENSIONS` | `.jpg,.jpeg,.png,.bmp,.webp` | Whitelisted photo upload extensions |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins |

---

## 📷 Camera Setup

### Add a Webcam

```bash
curl -X POST http://localhost:8000/api/cameras \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"name":"Front Door","source":"0","zone":"entrance"}'
```

### Add an IP / RTSP Camera

```bash
curl -X POST http://localhost:8000/api/cameras \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"name":"CCTV 1","source":"rtsp://admin:admin@192.168.1.10:554/stream1","zone":"lobby"}'
```

> **Tested RTSP Camera:** ACTIVE Pixel 3.0 at `rtsp://admin:admin@192.168.1.10:554/stream1` (2288×1288 native, downscaled to 1280×720). The system uses TCP transport for LAN reliability.

### Start a Camera

```bash
curl -X POST http://localhost:8000/api/cameras/<camera_id>/start \
  -H "Authorization: Bearer <token>"
```

### RTSP Resilience

The camera stream module includes automatic reconnection:
- **Exponential backoff:** 5s → 10s → 20s → 30s (capped) between reconnection attempts
- **TCP transport:** Configured for LAN stability (avoids UDP packet loss)
- **Read timeouts:** 15s connection timeout, 10s read timeout
- **Crash-proof processing:** Exceptions in the per-camera worker are caught and retried with a 1s cooldown
- **WebSocket keepalive:** Sends "reconnecting" status to the browser during camera downtime
- **Frontend auto-reconnect:** Browser automatically re-establishes the WebSocket after 2 seconds on disconnect

---

## 👤 Registering Persons

### Via CLI (quickest)

```bash
python scripts/register_face.py \
  --name "Alice Smith" \
  --employee-id EMP001 \
  --photo /path/to/alice.jpg
```

### Via API

```bash
# 1. Create a person
curl -X POST http://localhost:8000/api/persons \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"name":"Alice Smith","employee_id":"EMP001","department":"Engineering"}'

# 2. Upload face photo (registers the face encoding)
curl -X POST http://localhost:8000/api/persons/<person_id>/photo \
  -H "Authorization: Bearer <token>" \
  -F "file=@alice.jpg"
```

### Via Dashboard

1. Open **http://localhost:8000** → log in
2. Navigate to the **Persons** tab
3. Click **Add Person** → fill in name/details → upload a face photo

---

## 🏷️ Person Tagging (Live & Playback)

Tagging pins a person so they stay highlighted on screen — in the **live** camera
view and in **playback** — until the tag is removed. Tagged persons get a cyan
bounding box, a `★ TAGGED` badge on the video, and a pinned banner above the feed.

### Tag a person (dashboard)

1. Open the **Cameras** tab and start a camera.
2. Use the **Tag person…** dropdown on the camera card and pick a person.
3. The tagged person is now highlighted on that screen (and on playback) until you
   click the ✕ on their tag badge to remove the tag.

### Tag a person (API)

```bash
# Tag globally (applies to every camera and playback view)
curl -X POST http://localhost:8000/api/tags \
  -H "Authorization: ******" \
  -H "Content-Type: application/json" \
  -d '{"person_id":"<person_id>"}'

# Tag for one camera only
curl -X POST http://localhost:8000/api/tags \
  -H "Authorization: ******" \
  -H "Content-Type: application/json" \
  -d '{"person_id":"<person_id>","camera_id":"<camera_id>"}'

# List active tags (optionally scoped to a camera)
curl "http://localhost:8000/api/tags?camera_id=<camera_id>" \
  -H "Authorization: ******"

# Remove a tag
curl -X DELETE "http://localhost:8000/api/tags?person_id=<person_id>&camera_id=<camera_id>" \
  -H "Authorization: ******"
```

## ▶️ Playback

Playback runs a recorded video file (or any URL OpenCV can open) through the same
face-recognition annotation pipeline as live cameras, so person tags stay on screen
during playback too.

1. Open the **Cameras** tab → click **Playback**.
2. Enter a video file path or URL (e.g. `/data/clips/entrance.mp4` or `https://…`).
3. Press **Play**. Tags are highlighted exactly as in the live view; press **Stop**
   or close the dialog to end playback (the temporary playback stream is removed).

---

## 🗄 Database Schema

```sql
persons (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  employee_id TEXT UNIQUE,
  department TEXT,
  email TEXT,
  face_encoding_path TEXT,
  photo_path TEXT,
  is_active BOOLEAN,
  created_at DATETIME,
  updated_at DATETIME
)

cameras (
  id TEXT PRIMARY KEY,
  name TEXT,
  source TEXT,             -- device index or RTSP URL
  zone TEXT,
  location TEXT,
  status TEXT,             -- ACTIVE | INACTIVE | ERROR
  fps INTEGER,
  width INTEGER,
  height INTEGER,
  is_active BOOLEAN,
  created_at DATETIME
)

attendance_logs (
  id TEXT PRIMARY KEY,
  person_id TEXT → persons.id,
  camera_id TEXT → cameras.id,
  event TEXT,              -- IN | OUT
  timestamp DATETIME,
  confidence REAL,
  notes TEXT
)

alerts (
  id TEXT PRIMARY KEY,
  alert_type TEXT,         -- UNKNOWN_FACE | PERSON_IN_ZONE | GESTURE_SIGNOUT | SPOOF_ATTEMPT | SYSTEM
  person_id TEXT → persons.id,
  camera_id TEXT → cameras.id,
  message TEXT,
  snapshot_path TEXT,
  is_acknowledged BOOLEAN,
  created_at DATETIME
)
```

---

## 🛡️ Anti-Spoofing / Liveness Detection

The system includes built-in **anti-spoofing protection** to guard against printed-photo and video-replay attacks:

- **Heuristic mode (default):** Uses Laplacian variance analysis on the face ROI. Live faces have rich skin texture with high-frequency energy; flat printouts or screen replays have much lower variance and are flagged as spoof.
- **Model mode (optional):** If `LIVENESS_MODEL_PATH` is set to a valid ONNX binary classifier, the system uses a learned model (input: 64×64 BGR face crop, output: live/spoof score). Falls back to heuristic if the model cannot be loaded.

Spoof attempts are:
- Logged with a `SPOOF_ATTEMPT` alert (visible on the Alerts dashboard)
- Blocked from generating attendance events
- Annotated with an orange bounding box and `[SPOOF?]` label on the live camera feed

Configure via `LIVENESS_ENABLED`, `LIVENESS_LAPLACIAN_THRESHOLD`, and `LIVENESS_MODEL_PATH`.

---

## 🔍 FAISS Vector Index

Face matching uses a **FAISS flat L2 index** (when `faiss-cpu` is installed) for fast nearest-neighbour search with SIMD vectorisation:

- Automatically falls back to a pure-numpy linear scan if FAISS is not available.
- Both backends return identical distance metrics (L2 Euclidean), ensuring consistent matching behaviour.
- Configure via `VECTOR_INDEX_USE_FAISS=true|false`.

Install FAISS for better performance with many registered faces:
```bash
pip install faiss-cpu==1.8.0
```

---

## ✋ Gesture Detection

Uses **MediaPipe Hands** (supports both legacy `mp.solutions` API and the new `mp.tasks.vision` Tasks API for mediapipe >= 0.10.14).

A **wave** is detected when the wrist X-coordinate oscillates left↔right with at least 4 direction reversals within a 30-frame sliding window.

- Wave detected → `OUT` attendance event is marked for the most recently recognised person in the frame.
- Requires `data/models/hand_landmarker.task` model file (auto-downloaded during setup).
- Configurable via `GESTURE_SIGNOUT_ENABLED=false` to disable.

---

## 📊 Reports

| Format | Endpoint |
|---|---|
| Excel (XLSX) | `GET /api/reports/excel?start=2024-01-01&end=2024-01-31` |
| PDF | `GET /api/reports/pdf?start=2024-01-01&end=2024-01-31` |
| CSV | `GET /api/reports/csv?start=2024-01-01&end=2024-01-31` |

All report endpoints require a Bearer token and support optional `person_id` filtering.

---

## 🚨 Alert System

| Event | Trigger |
|---|---|
| `UNKNOWN_FACE` | Face detected but not in the known persons database |
| `SPOOF_ATTEMPT` | Face fails liveness / anti-spoofing check |
| `PERSON_IN_ZONE` | Specific person appears in a monitored camera zone |
| `GESTURE_SIGNOUT` | Wave gesture detected |
| `GEO_FENCE_VIOLATION` | Mobile check-in/out rejected for being outside every geo-zone |

Alerts are visible on the **Alerts** dashboard tab.  
Repeated alerts with the same type/camera/person are throttled
(`ALERT_THROTTLE_SECONDS`, default 60 s) so a stationary stranger cannot flood
the alert log or the SMTP channel.  
Email notifications are sent non-blockingly via `aiosmtplib` (with a
threaded `smtplib` fallback) and require SMTP configuration
(see [Configuration](#-configuration)).

---

## 🔐 Security

- **JWT authentication** on all API endpoints
- **Admin credentials** configurable via `ADMIN_USERNAME` / `ADMIN_PASSWORD` environment variables
- **Constant-time credential comparison** (`secrets.compare_digest`) against timing attacks
- **Startup warnings** when default `SECRET_KEY` / `ADMIN_PASSWORD` are still in use
- **Security response headers** via middleware — `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, a restrictive `Content-Security-Policy`, and `Strict-Transport-Security` on HTTPS
- **Photo upload validation** – image-extension whitelist, 10 MB size cap, and decodability check
- **Camera-source validation** – allow-list of stream schemes (`rtsp/rtsps/rtmp/http/https`), device index, and known video-file extensions; unexpected schemes (`file://`, `tcp://`, …) are rejected to mitigate SSRF / local-file-read abuse (e.g. FFmpeg RTSP-redirect CVE-2026-107698)
- **Anti-spoofing** liveness detection blocks photo/video replay attacks
- **Face encodings encrypted at rest** with AES-GCM (`app/core/secure_store.py`); legacy plaintext `.pkl` files are transparently migrated on first load.  Set `ENCODINGS_KEY` in production
- **Audit trail** — append-only JSONL log (`data/audit/audit.jsonl`) records logins, person/camera/geo-zone CRUD for accountability
- **Snapshot images** are saved to `data/snapshots/` (not served publicly)
- **Atomic file writes** for the encodings store (rename-on-write)
- **Passwords** should be set via environment variables (never hard-coded in production)
- **HTTPS** recommended via a reverse proxy (nginx/Caddy) in production

### Recommended next step: migrate to PyJWT

The project currently uses `python-jose`, which has algorithm-confusion and
empty-HMAC-secret vulnerabilities (CVE-2024-33663, CVE-2026-120459,
CVE-2026-85394).  Migrate to **PyJWT ≥ 2.15** (the current FastAPI-docs
standard):

```python
# before
from jose import JWTError, jwt
# after
import jwt
from jwt.exceptions import InvalidTokenError
```

`jwt.decode(...)` in PyJWT requires an explicit `algorithms=[...]` argument
and raises `InvalidTokenError` (not `JWTError`) — update the `except` clause
accordingly, otherwise invalid tokens return 500 instead of 401.

---

## 🧪 Tests

```bash
pytest tests/ -v
```

Coverage report:
```bash
pytest tests/ --cov=app --cov-report=html
```

---

## ⚡ Performance Tuning

| Scenario | Recommendation |
|---|---|
| GPU available | Set `FACE_DETECTION_MODEL=cnn` for higher accuracy |
| Many cameras | Increase process count or use separate worker processes |
| High FPS needed | Reduce `DEFAULT_FPS` and process every Nth frame |
| Large face DB | Install `faiss-cpu` for SIMD-accelerated nearest-neighbour search |
| Anti-spoof tuning | Adjust `LIVENESS_LAPLACIAN_THRESHOLD` (higher = stricter) |
| WebSocket lag | Reduce JPEG quality in `websocket.py` (default: 70) |

---

## 🚀 Production Deployment

```
Internet → nginx (TLS) → uvicorn (multiple workers) → SQLite / PostgreSQL
```

1. Set a strong `SECRET_KEY`
2. Set `ADMIN_USERNAME` and `ADMIN_PASSWORD` to secure values
3. Use PostgreSQL: `DATABASE_URL=postgresql+asyncpg://user:pass@host/db`
4. Run with multiple workers: `uvicorn app.main:app --workers 4`
5. Use a process manager (systemd / supervisor)
6. Set up log rotation
7. Use `--reload-dir app --reload-dir config` if running with `--reload` (avoids watching `.venv/`)

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/auth/login` | Authenticate, get JWT token |
| `GET` | `/api/persons` | List all persons |
| `POST` | `/api/persons` | Create a person |
| `POST` | `/api/persons/{id}/photo` | Upload face photo + register encoding |
| `GET` | `/api/cameras` | List all cameras |
| `POST` | `/api/cameras` | Add a camera |
| `POST` | `/api/cameras/{id}/start` | Start camera stream + processing |
| `POST` | `/api/cameras/{id}/stop` | Stop camera stream |
| `GET` | `/api/attendance` | Query attendance logs |
| `GET` | `/api/alerts` | Query alerts |
| `POST` | `/api/alerts/{id}/acknowledge` | Acknowledge an alert |
| `POST` | `/api/alerts/acknowledge-all` | Acknowledge all alerts |
| `DELETE` | `/api/alerts/{id}` | Delete an alert |
| `GET` | `/api/reports/excel` | Download Excel report |
| `GET` | `/api/reports/pdf` | Download PDF report |
| `GET` | `/api/reports/csv` | Download CSV report |
| `GET` | `/api/geo-zones` | List geo-fence zones |
| `POST` | `/api/geo-zones` | Create a geo-fence zone |
| `GET` | `/api/health` | Health check |
| `WS` | `/ws/stream/{camera_id}` | Live MJPEG WebSocket stream |

Full interactive docs at **http://localhost:8000/api/docs** (Swagger UI).

---

## 📦 Roadmap

- [x] Face recognition (dlib 128-d ResNet embeddings)
- [x] Multi-camera support with thread-per-camera design
- [x] RTSP resilience (exponential backoff, TCP transport)
- [x] WebSocket live stream (non-blocking face recognition)
- [x] Gesture-based sign-out (MediaPipe wave detection)
- [x] Anti-spoofing (Laplacian heuristic + optional ONNX model)
- [x] FAISS vector index with linear fallback
- [x] JWT authentication
- [x] Admin dashboard (Bootstrap 5 SPA)
- [x] Excel/PDF attendance reports
- [x] Email alert notifications
- [x] Geo-fencing API
- [x] Edge sync API
- [x] Docker deployment
- [x] Geo-fencing + mobile attendance combo (with geo-fence violation alerts)
- [x] Cloud + Edge hybrid deployment (ONNX runtime wired into the main pipeline)
- [x] Idempotent edge sync (retry-safe attendance merging)
- [ ] ArcFace / FaceNet model swap for improved accuracy
- [ ] Mobile app (React Native) for attendance views
- [ ] Late-arrival prediction (ML analytics)
- [ ] Multi-tenant support
- [ ] Biometric multi-factor (face + fingerprint / voice)
- [ ] Real-time analytics dashboard

---

## License

MIT
