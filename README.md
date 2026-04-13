# FaceAttend – Face Recognition Attendance Management System

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A production-ready, real-time **Face Recognition Attendance Management System** with multi-camera support, gesture-based sign-out, anti-spoofing liveness detection, FAISS-accelerated face matching, intelligent alert detection, and an admin dashboard.

---

## 📋 Software Requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| **Python** | 3.10 | 3.11+ |
| **Operating System** | Linux (Ubuntu 20.04+), macOS 12+, Windows 10+ | Ubuntu 22.04 LTS |
| **CMake** | 3.18+ | Latest |
| **C++ Compiler** | GCC 9+ / Clang 10+ / MSVC 2019+ | GCC 12+ |
| **pip** | 21+ | Latest |
| **Docker** *(optional)* | 20.10+ | 24+ |
| **docker-compose** *(optional)* | 1.29+ | 2.20+ |
| **PostgreSQL** *(optional, for production)* | 13+ | 16+ |

### Python Libraries (see `requirements.txt`)

| Category | Package | Version |
|---|---|---|
| Web Framework | FastAPI + Uvicorn | 0.111 / 0.29 |
| Computer Vision | OpenCV (headless), face_recognition, MediaPipe | 4.9 / 1.3 / 0.10 |
| AI / ML | dlib (via face_recognition), NumPy, Pillow | 1.26 (numpy) |
| Vector Search | faiss-cpu *(optional, recommended)* | 1.8 |
| Liveness | onnxruntime *(optional, for model-based liveness)* | – |
| Database | SQLAlchemy 2.0 (async) + aiosqlite | 2.0 / 0.20 |
| Auth | python-jose, passlib | 3.4 / 1.7 |
| Reports | openpyxl (Excel), ReportLab (PDF) | 3.1 / 4.1 |
| Notifications | aiosmtplib | 3.0 |
| Testing | pytest, pytest-asyncio, pytest-cov | 8.2 / 0.23 / 5.0 |

### System Libraries (Linux)

```bash
sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev \
    libx11-dev libgtk-3-dev libboost-python-dev libgl1 libglib2.0-0
```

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
│                    FastAPI Backend (Python 3.11)                      │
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
│  Webcam (cv2::VideoCapture 0)  ·  RTSP  ·  HTTP  ·  File            │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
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
| **Gesture Detection** | MediaPipe Hands | Real-time, no GPU needed |
| **Video I/O** | OpenCV `VideoCapture` | RTSP, webcam, files |
| **Database** | SQLAlchemy 2.0 async + SQLite / PostgreSQL | Async-native ORM |
| **Auth** | JWT (python-jose) | Stateless, easy to extend |
| **Reports** | openpyxl (Excel) + ReportLab (PDF) | Industry standard |
| **Notifications** | smtplib (email) | Built-in, SMTP/TLS |
| **Frontend** | Bootstrap 5 + WebSocket | Lightweight, no build step |
| **Container** | Docker + docker-compose | Easy deployment |

---

## 📁 Project Structure

```
faced/
├── app/
│   ├── api/             # FastAPI routers + schemas + auth
│   │   ├── attendance.py
│   │   ├── alerts.py
│   │   ├── auth.py
│   │   ├── auth_router.py
│   │   ├── cameras.py
│   │   ├── persons.py
│   │   ├── reports.py
│   │   ├── schemas.py
│   │   └── websocket.py
│   ├── core/            # CV / business logic
│   │   ├── attendance_logic.py   # Cooldown, dedup, IN/OUT state machine
│   │   ├── camera_stream.py      # Thread-per-camera stream reader
│   │   ├── face_recognition_pipeline.py  # Detection + embedding + matching
│   │   ├── gesture_detection.py  # MediaPipe wave detector
│   │   ├── liveness.py           # Anti-spoofing / liveness checker
│   │   └── vector_index.py       # FAISS / linear nearest-neighbour index
│   ├── models/          # SQLAlchemy ORM models + DB session
│   └── services/        # Higher-level services
│       ├── alert_service.py
│       ├── recognition_service.py  # Per-camera processing worker
│       └── report_service.py
├── config/              # Pydantic-settings configuration
├── frontend/            # Single-page admin dashboard
│   ├── index.html
│   └── static/
│       ├── css/style.css
│       └── js/app.js
├── scripts/
│   ├── init_db.py       # CLI: create tables
│   └── register_face.py # CLI: register a person from photo
├── tests/               # pytest test suite
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
└── pyproject.toml
```

---

## ⚙️ Quick Start

### 1. Install Dependencies

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

> **Note:** `face_recognition` requires `dlib`. On Linux you may need:
> ```bash
> sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev
> ```

### 2. Initialise the Database

```bash
python scripts/init_db.py
```

### 3. Run the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser.  
Default credentials: `admin` / `changeme` (override via `ADMIN_USERNAME` and `ADMIN_PASSWORD` environment variables in production).

API docs: **http://localhost:8000/api/docs**

---

## 🐳 Docker

```bash
cd docker
docker-compose up --build
```

---

## 🔧 Configuration

All settings can be overridden via environment variables or a `.env` file:

| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | `change-me-…` | JWT signing key |
| `ADMIN_USERNAME` | `admin` | Admin login username |
| `ADMIN_PASSWORD` | `changeme` | Admin login password |
| `DATABASE_URL` | `sqlite+aiosqlite:///…` | SQLAlchemy async URL |
| `FACE_RECOGNITION_TOLERANCE` | `0.55` | Distance threshold (lower = stricter) |
| `FACE_DETECTION_MODEL` | `hog` | `hog` (CPU) or `cnn` (GPU) |
| `ATTENDANCE_COOLDOWN_SECONDS` | `30` | Minimum gap between same-person events |
| `GESTURE_SIGNOUT_ENABLED` | `true` | Enable wave→sign-out |
| `LIVENESS_ENABLED` | `true` | Enable anti-spoofing liveness checks |
| `LIVENESS_LAPLACIAN_THRESHOLD` | `40.0` | Laplacian variance threshold (tune per environment) |
| `LIVENESS_MODEL_PATH` | *(empty)* | Optional ONNX model path for model-based liveness |
| `VECTOR_INDEX_USE_FAISS` | `true` | Use FAISS for face matching (falls back to linear if unavailable) |
| `ALERT_UNKNOWN_FACE` | `true` | Alert on unknown face |
| `ALERT_EMAIL_ENABLED` | `false` | Send email alerts |
| `SMTP_HOST` | `smtp.gmail.com` | SMTP server |
| `SMTP_USERNAME` / `SMTP_PASSWORD` | `` | SMTP credentials |

---

## 📷 Camera Setup

### Add a Webcam
```bash
# Via API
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
  -d '{"name":"CCTV 1","source":"rtsp://user:pass@192.168.1.100:554/stream","zone":"lobby"}'
```

Then start it:
```bash
curl -X POST http://localhost:8000/api/cameras/<camera_id>/start \
  -H "Authorization: Bearer <token>"
```

---

## 👤 Registering Persons

### Via CLI (quickest)
```bash
python scripts/register_face.py \
  --name "Alice Smith" \
  --employee-id EMP001 \
  --photo /path/to/alice.jpg
```

### Via Dashboard
1. Open the **Persons** section
2. Click **Add Person**
3. Fill in name/details and upload a face photo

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
  source TEXT,             -- device index or URL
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

A **wave** is detected when the wrist X-coordinate oscillates left↔right with at least 4 direction reversals within a 30-frame sliding window.

- Wave detected → `OUT` attendance event is marked for the most recently recognised person in the frame.
- Configurable via `GESTURE_SIGNOUT_ENABLED=false` to disable.

---

## 📊 Reports

| Format | Endpoint |
|---|---|
| Excel (XLSX) | `GET /api/reports/excel?start=2024-01-01&end=2024-01-31` |
| PDF | `GET /api/reports/pdf?start=2024-01-01&end=2024-01-31` |

Both endpoints require a Bearer token and support optional `person_id` filtering.

---

## 🚨 Alert System

| Event | Trigger |
|---|---|
| `UNKNOWN_FACE` | Face detected but not in the known persons database |
| `SPOOF_ATTEMPT` | Face fails liveness / anti-spoofing check |
| `PERSON_IN_ZONE` | Specific person appears in a monitored camera zone |
| `GESTURE_SIGNOUT` | Wave gesture detected |

Alerts are visible on the **Alerts** dashboard tab.  
Email notifications require SMTP configuration (see [Configuration](#-configuration)).

---

## 🔐 Security

- **JWT authentication** on all API endpoints
- **Admin credentials** configurable via `ADMIN_USERNAME` / `ADMIN_PASSWORD` environment variables
- **Anti-spoofing** liveness detection blocks photo/video replay attacks
- **Face encodings** are stored as binary `.pkl` files outside the web root (not served statically)
- **Snapshot images** are saved to `data/snapshots/` (not served publicly)
- **Atomic file writes** for the encodings store (rename-on-write)
- **Passwords** should be set via environment variables (never hard-coded in production)
- **HTTPS** recommended via a reverse proxy (nginx/Caddy) in production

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

---

## 📦 Roadmap

- [x] Anti-spoofing (liveness detection) – Laplacian heuristic + optional ONNX model
- [x] FAISS vector index for fast face search with linear fallback
- [ ] ArcFace / FaceNet model swap for improved accuracy
- [ ] Mobile app (React Native) for attendance views
- [ ] Geo-fencing + face recognition combo
- [ ] Cloud + Edge hybrid deployment (ONNX runtime on edge devices)
- [ ] Late-arrival prediction (ML analytics)
- [ ] Multi-tenant support

---

## License

MIT
