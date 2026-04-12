# FaceAttend – Face Recognition Attendance Management System

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A production-ready, real-time **Face Recognition Attendance Management System** with multi-camera support, gesture-based sign-out, intelligent alert detection, and an admin dashboard.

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
│   │   └── gesture_detection.py  # MediaPipe wave detector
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
Default credentials: `admin` / `changeme` (change via environment variables in production).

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
| `DATABASE_URL` | `sqlite+aiosqlite:///…` | SQLAlchemy async URL |
| `FACE_RECOGNITION_TOLERANCE` | `0.55` | Distance threshold (lower = stricter) |
| `FACE_DETECTION_MODEL` | `hog` | `hog` (CPU) or `cnn` (GPU) |
| `ATTENDANCE_COOLDOWN_SECONDS` | `30` | Minimum gap between same-person events |
| `GESTURE_SIGNOUT_ENABLED` | `true` | Enable wave→sign-out |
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
  alert_type TEXT,         -- UNKNOWN_FACE | PERSON_IN_ZONE | GESTURE_SIGNOUT | SYSTEM
  person_id TEXT → persons.id,
  camera_id TEXT → cameras.id,
  message TEXT,
  snapshot_path TEXT,
  is_acknowledged BOOLEAN,
  created_at DATETIME
)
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
| `PERSON_IN_ZONE` | Specific person appears in a monitored camera zone |
| `GESTURE_SIGNOUT` | Wave gesture detected |

Alerts are visible on the **Alerts** dashboard tab.  
Email notifications require SMTP configuration (see [Configuration](#-configuration)).

---

## 🔐 Security

- **JWT authentication** on all API endpoints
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
| Large face DB | Consider migrating to FAISS for ANN search |

---

## 🚀 Production Deployment

```
Internet → nginx (TLS) → uvicorn (multiple workers) → SQLite / PostgreSQL
```

1. Set a strong `SECRET_KEY`
2. Use PostgreSQL: `DATABASE_URL=postgresql+asyncpg://user:pass@host/db`
3. Run with multiple workers: `uvicorn app.main:app --workers 4`
4. Use a process manager (systemd / supervisor)
5. Set up log rotation

---

## 📦 Pro Enhancements (Future Roadmap)

- [ ] Anti-spoofing (liveness detection) to prevent photo/video attacks
- [ ] ArcFace / FaceNet model swap for improved accuracy
- [ ] FAISS vector index for 1M+ face search
- [ ] Mobile app (React Native) for attendance views
- [ ] Geo-fencing + face recognition combo
- [ ] Cloud + Edge hybrid deployment (ONNX runtime on edge devices)
- [ ] Late-arrival prediction (ML analytics)
- [ ] Multi-tenant support

---

## License

MIT
