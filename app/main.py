# app/main.py
# ------------------------------------------------------------
# College Attendance MVP — FastAPI (FULLY FIXED WITH TIMEZONE)
# Run: uvicorn app.main:app --reload
# ------------------------------------------------------------
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, Tuple
import os
import json
import base64
import sqlite3
import secrets

import numpy as np
import cv2

from fastapi import FastAPI, Request, Form, UploadFile, File, Depends, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from starlette.exceptions import HTTPException as StarletteHTTPException

# ---------------- Local timezone (FOR TIME CONVERSION) ----------------
try:
    from zoneinfo import ZoneInfo
    LOCAL_TZ = ZoneInfo("Asia/Karachi")  # <-- APNI COUNTRY KE HISAB SE CHANGE KAREIN
except Exception:
    LOCAL_TZ = None

# ---------------- Paths / Config ----------------
BASE_DIR = Path(__file__).resolve().parent.parent  # project root
APP_DIR = BASE_DIR / "app"
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "attendance.db"

FACES_DIR = DATA_DIR / "faces"
MODEL_PATH = DATA_DIR / "lbph_model.yml"
LABELS_PATH = DATA_DIR / "labels.json"
SNAPS_DIR = DATA_DIR / "snaps"

# Admin credentials (required via environment)
ADMIN_USERNAME = os.environ["ADMIN_USERNAME"]
ADMIN_PASSWORD = os.environ["ADMIN_PASSWORD"]
ADMIN_REALM = 'Basic realm="Attendance Admin", charset="UTF-8"'

# ---------------- Face recognition threshold settings ----------------
# LBPH "confidence" is actually a distance: LOWER = better match. ([opencv.org](https://answers.opencv.org/question/216200/how-to-calculate-face-recognition-rate-and-choose-threshold-when-using-lbphfacerecognizer-in-opencv/) [stackoverflow.com](https://stackoverflow.com/questions/39010477/confidence-in-opencv-facerecognizer-predict-method-output))
LEVEL_THRESHOLDS = {
    "low": 90.0,    # more tolerant (zyada matches accept karega)
    "medium": 60.0, # default (pehle static threshold ~60 tha)
    "high": 40.0,   # stricter (kam galat matches, lekin kabhi kabhi sahi face bhi reject)
}
DEFAULT_LEVEL = os.getenv("RECOG_LEVEL", "medium").strip().lower()
if DEFAULT_LEVEL not in LEVEL_THRESHOLDS:
    DEFAULT_LEVEL = "medium"

_current_level = DEFAULT_LEVEL
_current_threshold = LEVEL_THRESHOLDS[DEFAULT_LEVEL]

# Cooldowns (seconds)
MIN_GAP_SECONDS_GATE = int(os.getenv("MIN_GAP_SECONDS_GATE", str(20 * 60)))  # 20 min
MIN_GAP_SECONDS_CLASSROOM = int(os.getenv("MIN_GAP_SECONDS_CLASSROOM", "10"))
MIN_GAP_SECONDS_STAFF = int(os.getenv("MIN_GAP_SECONDS_STAFF", "10"))

# ---------------- App ----------------
app = FastAPI(title="College Attendance (MVP)")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# ---------------- ✅ UPDATED: Jinja Filter: 12-hour time format WITH TIMEZONE ----------------
def fmt_dt(value, fmt: str = "%I:%M %p  %d %b %Y") -> str:
    """
    Format datetime string/object to 12-hour format: e.g., "6:58 PM  24 Jan 2026"
    - Two spaces between time and date for visual spacing.
    - Converts UTC time to LOCAL_TZ (Asia/Karachi) before formatting.
    """
    if not value:
        return ""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
    
    # ✅ CONVERT TO LOCAL TIMEZONE (MAJOR FIX)
    if LOCAL_TZ is not None:
        try:
            value = value.astimezone(LOCAL_TZ)
        except Exception as e:
            print(f"⚠️ Timezone conversion error in fmt_dt: {e}")
    
    s = value.strftime(fmt)
    return s[1:] if s.startswith("0") else s  # Remove leading zero from hour

# Register filter
templates.env.filters["fmt_dt"] = fmt_dt

# ---------------- Auto-detect templates ----------------
HOME_TEMPLATE = "index.html" if (TEMPLATES_DIR / "index.html").exists() else (
    "home.html" if (TEMPLATES_DIR / "home.html").exists() else "index.html"
)
GATE_TEMPLATE = "gate.html" if (TEMPLATES_DIR / "gate.html").exists() else "kiosk.html"
CLASSROOM_TEMPLATE = "classroom.html" if (TEMPLATES_DIR / "classroom.html").exists() else "kiosk.html"

# ---------------- Admin Auth ----------------
security = HTTPBasic()

def require_admin(credentials: HTTPBasicCredentials = Depends(security)) -> bool:
    ok_user = secrets.compare_digest(credentials.username, ADMIN_USERNAME)
    ok_pass = secrets.compare_digest(credentials.password, ADMIN_PASSWORD)
    if not (ok_user and ok_pass):
        raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": ADMIN_REALM})
    return True

# ---------------- OpenCV ----------------
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_lbph_model = None
_label_to_person = None

# ---------------- Helpers ----------------
def now_iso_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def now_local_dt() -> datetime:
    return datetime.now(LOCAL_TZ) if LOCAL_TZ else datetime.now()

def parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts)

def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")  # ✅ Ensure FKs enabled
    return conn

def init_db() -> None:
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                person_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                type TEXT NOT NULL DEFAULT 'student'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                location TEXT NOT NULL,
                direction TEXT NOT NULL,
                ts TEXT NOT NULL,
                snapshot TEXT,
                FOREIGN KEY(person_id) REFERENCES persons(person_id)
            )
        """)
        # settings table for global configs (e.g., recognition_level)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        # ensure default recognition_level row exists
        cur = conn.execute("SELECT value FROM settings WHERE key='recognition_level'")
        row = cur.fetchone()
        if not row:
            conn.execute(
                "INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)",
                ("recognition_level", DEFAULT_LEVEL),
            )

        # Legacy ALTERs (safe-guard)
        try:
            conn.execute("ALTER TABLE events ADD COLUMN snapshot TEXT")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("ALTER TABLE persons ADD COLUMN type TEXT NOT NULL DEFAULT 'student'")
        except sqlite3.OperationalError:
            pass
        conn.commit()

# ---------- Threshold settings helpers ----------
def load_threshold_from_db():
    """Load current recognition_level from DB into in-memory globals."""
    global _current_level, _current_threshold
    with get_conn() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key='recognition_level'"
        ).fetchone()
    if row:
        level = str(row["value"]).strip().lower()
        if level in LEVEL_THRESHOLDS:
            _current_level = level
            _current_threshold = LEVEL_THRESHOLDS[level]
            print(f"✅ Loaded recognition_level from DB: {level} (threshold={_current_threshold})")
        else:
            print(f"⚠️ Unknown recognition_level '{row['value']}' in DB, keeping default '{_current_level}'")
    else:
        # nothing set, keep defaults
        print(f"ℹ️ No recognition_level row found, using default '{_current_level}' ({_current_threshold})")

def set_recognition_level(level: str):
    """Update recognition_level in DB + in-memory."""
    global _current_level, _current_threshold
    level = (level or "").strip().lower()
    if level not in LEVEL_THRESHOLDS:
        level = DEFAULT_LEVEL
    with get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)",
            ("recognition_level", level),
        )
        conn.commit()
    _current_level = level
    _current_threshold = LEVEL_THRESHOLDS[level]
    print(f"✅ recognition_level set to '{_current_level}' (threshold={_current_threshold})")

def get_current_threshold() -> float:
    return _current_threshold

def get_current_level() -> str:
    return _current_level

@app.on_event("startup")
def on_startup():
    init_db()
    # load recognition threshold settings
    load_threshold_from_db()

    FACES_DIR.mkdir(parents=True, exist_ok=True)
    SNAPS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with get_conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            fk_on = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            print(f"✅ Foreign Keys Enabled: {fk_on}")
    except sqlite3.Error as e:
        print(f"⚠️ PRAGMA setup error: {e}")

# ---------- Enrollment helpers ----------
def get_person_row(person_id: str):
    with get_conn() as conn:
        return conn.execute(
            "SELECT person_id, name, created_at, type FROM persons WHERE person_id=?",
            (person_id,),
        ).fetchone()

def create_person_if_missing(person_id: str, name: str, person_type: str) -> Tuple[bool, Optional[str]]:
    person_id = person_id.strip()
    name = name.strip()
    person_type = (person_type or "student").strip().lower()
    if person_type not in {"student", "staff"}:
        person_type = "student"
    row = get_person_row(person_id)
    if row:
        existing_name = (row["name"] or "").strip()
        existing_type = (row["type"] or "student").strip().lower()
        if existing_name.lower() != name.lower():
            return False, "already_enrolled"
        if existing_type != person_type:
            return False, "type_mismatch"
        return False, None
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO persons(person_id, name, created_at, type) VALUES (?, ?, ?, ?)",
            (person_id, name, now_iso_utc(), person_type),
        )
        conn.commit()
        print(f"✅ PERSON ENROLLED: {person_id} | {name} | {person_type}")
    return True, None

# ---------- Events / cooldown ----------
def min_gap_for_location(location: str) -> int:
    location = location.lower()
    if location == "gate": return MIN_GAP_SECONDS_GATE
    if location == "classroom": return MIN_GAP_SECONDS_CLASSROOM
    if location == "staff": return MIN_GAP_SECONDS_STAFF
    return MIN_GAP_SECONDS_CLASSROOM

def cooldown_remaining_seconds(person_id: str, location: str) -> int:
    location = location.lower()  # ✅ Always lowercase
    min_gap = min_gap_for_location(location)
    with get_conn() as conn:
        last = conn.execute(
            "SELECT ts FROM events WHERE person_id=? AND LOWER(location)=? ORDER BY id DESC LIMIT 1",
            (person_id, location),
        ).fetchone()
    if not last: return 0
    last_ts = parse_iso(last["ts"])
    now_ts = datetime.now(timezone.utc)
    return int(max(0, min_gap - (now_ts - last_ts).total_seconds()))

def insert_event(person_id: str, location: str, direction: str, snapshot: Optional[str] = None) -> Tuple[bool, Optional[str]]:
    location = location.lower()  # ✅ Always lowercase
    if cooldown_remaining_seconds(person_id, location) > 0:
        return False, "cooldown"
    with get_conn() as conn:
        try:
            conn.execute(
                "INSERT INTO events(person_id, location, direction, ts, snapshot) VALUES (?, ?, ?, ?, ?)",
                (person_id, location, direction, now_iso_utc(), snapshot),
            )
            conn.commit()
            print(f"✅ LOG SAVED: {person_id} | {location} | {direction}")
            return True, None
        except sqlite3.IntegrityError as e:
            print(f"❌ DB ERROR: Integrity failed | Error: {e}")
            return False, "integrity_error"

def next_direction(person_id: str, location: str) -> str:
    location = location.lower()  # ✅ Always lowercase
    with get_conn() as conn:
        row = conn.execute(
            "SELECT direction FROM events WHERE person_id=? AND LOWER(location)=? ORDER BY id DESC LIMIT 1",
            (person_id, location),
        ).fetchone()
    if not row: return "IN"
    return "OUT" if row["direction"] == "IN" else "IN"

# ---------- Gate label helpers ----------
def gate_passing_label(dt_local: datetime) -> str:
    h = dt_local.hour
    if 6 <= h < 11: return "MORNING"
    if 11 <= h < 14: return "AFTERNOON"
    if 14 <= h < 19: return "EVENING"
    return "OTHER"

def gate_passing_text(label: str) -> str:
    return {
        "MORNING": "Morning Passing",
        "AFTERNOON": "Afternoon Passing",
        "EVENING": "Evening Passing",
        "OTHER": "Passing (Other Time)",
    }.get(label, label)

# ---------- Image helpers ----------
def decode_upload_to_bgr(image_bytes: bytes):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def detect_largest_face_bbox(gray: np.ndarray):
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0: return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return int(x), int(y), int(w), int(h)

def crop_face_gray_200(gray: np.ndarray, bbox):
    x, y, w, h = bbox
    roi = gray[y:y + h, x:x + w]
    return cv2.resize(roi, (200, 200))

def crop_face_bgr_240(bgr: np.ndarray, bbox):
    x, y, w, h = bbox
    roi = bgr[y:y + h, x:x + w]
    return cv2.resize(roi, (240, 240))

def save_snapshot_bgr(face_bgr_240: np.ndarray, location: str, person_id: str) -> str:
    location = location.lower()  # ✅ Always lowercase
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = SNAPS_DIR / location / day
    folder.mkdir(parents=True, exist_ok=True)
    fname = f"{ts}_{person_id}.jpg"
    full_path = folder / fname
    cv2.imwrite(str(full_path), face_bgr_240)
    rel = full_path.relative_to(DATA_DIR)
    return str(rel).replace("\\", "/")

# ---------- Model ----------
def model_available() -> bool:
    return MODEL_PATH.exists() and LABELS_PATH.exists()

def load_model_if_needed():
    global _lbph_model, _label_to_person
    if _lbph_model is not None and _label_to_person is not None:
        return
    if not model_available():
        _lbph_model = None
        _label_to_person = None
        return
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(str(MODEL_PATH))
    _lbph_model = model
    _label_to_person = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

def train_model() -> dict:
    global _lbph_model, _label_to_person
    X, y = [], []
    label_to_person, person_to_label = {}, {}

    people = [p for p in FACES_DIR.iterdir() if p.is_dir()]
    people.sort(key=lambda p: p.name)
    for person_dir in people:
        pid = person_dir.name
        if pid not in person_to_label:
            person_to_label[pid] = len(person_to_label)
        lab = person_to_label[pid]
        for img_path in person_dir.glob("*.jpg"):
            img = cv2.imread(str(img_path))
            if img is None: continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            bbox = detect_largest_face_bbox(gray)
            if bbox is None: continue
            face200 = crop_face_gray_200(gray, bbox)
            X.append(face200); y.append(lab)

    if len(X) < 5:
        _lbph_model = None; _label_to_person = None
        return {"ok": False, "error": "not enough face samples (need >= 5 usable images)"}

    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(X, np.array(y, dtype=np.int32))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.write(str(MODEL_PATH))

    for pid, lab in person_to_label.items():
        label_to_person[str(lab)] = pid
    LABELS_PATH.write_text(json.dumps(label_to_person, ensure_ascii=False), encoding="utf-8")

    _lbph_model = model; _label_to_person = label_to_person
    return {"ok": True, "people": len(person_to_label), "samples_used": len(X)}

# =====================================================================
# Routes
# =====================================================================

@app.get("/", name="home", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.get("/gate", name="gate", response_class=HTMLResponse)
def gate_page(request: Request):
    ctx = {"request": request}
    if GATE_TEMPLATE == "kiosk.html":
        ctx["mode"] = "gate"
    return templates.TemplateResponse(GATE_TEMPLATE, ctx)

@app.get("/classroom", name="classroom", response_class=HTMLResponse)
def classroom_page(request: Request):
    if CLASSROOM_TEMPLATE == "kiosk.html":
        return templates.TemplateResponse("kiosk.html", {"request": request, "mode": "classroom"})
    return templates.TemplateResponse(CLASSROOM_TEMPLATE, {"request": request})

@app.get("/kiosk", name="kiosk", response_class=HTMLResponse)
def kiosk(request: Request, mode: Optional[str] = None):
    mode = (mode or "gate").lower()
    if mode == "staff":
        return RedirectResponse(url=request.url_for("staff_kiosk"))
    return templates.TemplateResponse("kiosk.html", {"request": request, "mode": mode})

@app.get("/staff", name="staff", response_class=HTMLResponse)
def staff_info_page(request: Request):
    return templates.TemplateResponse("staff.html", {"request": request})

@app.get("/staff/kiosk", name="staff_kiosk", response_class=HTMLResponse)
def staff_kiosk_page(request: Request, _admin: bool = Depends(require_admin)):
    return templates.TemplateResponse("kiosk.html", {"request": request, "mode": "staff"})

@app.get("/admin", name="admin", response_class=HTMLResponse)
def admin_home(request: Request, _admin: bool = Depends(require_admin)):
    # pass current recognition strictness to template
    ctx = {
        "request": request,
        "threshold_level": get_current_level(),
        "threshold_value": get_current_threshold(),
    }
    return templates.TemplateResponse("admin.html", ctx)

@app.post("/admin/settings/threshold", name="admin_update_threshold")
def admin_update_threshold(
    level: str = Form(...),
    _admin: bool = Depends(require_admin),
):
    """Update face recognition strictness (low / medium / high) from admin panel."""
    set_recognition_level(level)
    return RedirectResponse(url="/admin", status_code=303)

@app.get("/enroll", name="enroll", response_class=HTMLResponse)
def enroll_page(request: Request, _admin: bool = Depends(require_admin)):
    return templates.TemplateResponse("enroll.html", {"request": request})







# ---------- /logs route ----------
@app.get("/logs", name="logs", response_class=HTMLResponse)
def logs_page(request: Request, _admin: bool = Depends(require_admin)):
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                e.id                     AS id,
                e.ts                     AS timestamp,
                e.location               AS source,
                e.direction              AS action,
                e.snapshot               AS snapshot,
                e.person_id              AS person_id,
                COALESCE(p.name, 'Unknown') AS name,
                COALESCE(p.type, '')        AS role
            FROM events e
            LEFT JOIN persons p ON p.person_id = e.person_id
            ORDER BY e.id DESC
            LIMIT 200
            """
        ).fetchall()
    return templates.TemplateResponse("logs.html", {"request": request, "rows": rows})

# ---------- Admin Lists/Logs (LOCKED) ----------
@app.get("/admin/people", name="admin_people", response_class=HTMLResponse)
def admin_people(request: Request, _admin: bool = Depends(require_admin)):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT person_id, name, created_at, type FROM persons ORDER BY created_at DESC LIMIT 500"
        ).fetchall()
    return templates.TemplateResponse(
        "admin_list.html",
        {"request": request, "page": "people", "rows": rows},
    )

@app.get("/admin/gate-logs", name="admin_gate_logs", response_class=HTMLResponse)
def admin_gate_logs(request: Request, _admin: bool = Depends(require_admin)):
    with get_conn() as conn:
        db_rows = conn.execute(
            """
            SELECT e.id, e.ts, e.direction, e.snapshot, e.person_id,
                   p.name, p.type AS person_type
            FROM events e
            LEFT JOIN persons p ON p.person_id = e.person_id
            WHERE LOWER(e.location) = 'gate'
            ORDER BY e.id DESC
            LIMIT 200
            """
        ).fetchall()
    rows = []
    for r in db_rows:
        d = dict(r)
        d["thumb_data_uri"] = None
        if d.get("snapshot"):
            full = (DATA_DIR / d["snapshot"]).resolve()
            if full.exists():
                try:
                    b64 = base64.b64encode(full.read_bytes()).decode("ascii")
                    d["thumb_data_uri"] = f"data:image/jpeg;base64,{b64}"
                except Exception as e:
                    print(f"⚠️ Thumbnail encode error: {e}")
        rows.append(d)
    return templates.TemplateResponse(
        "admin_list.html",
        {"request": request, "page": "gate-logs", "rows": rows},
    )

@app.get("/admin/student-logs", name="admin_student_logs", response_class=HTMLResponse)
def admin_student_logs(request: Request, _admin: bool = Depends(require_admin)):
    with get_conn() as conn:
        db_rows = conn.execute(
            """
            SELECT e.id, e.ts, e.location, e.direction, e.snapshot, e.person_id,
                   p.name, p.type AS person_type
            FROM events e
            LEFT JOIN persons p ON p.person_id = e.person_id
            WHERE LOWER(e.location) = 'classroom' AND LOWER(p.type) = 'student'
            ORDER BY e.id DESC
            LIMIT 200
            """
        ).fetchall()
    rows = []
    for r in db_rows:
        d = dict(r)
        d["thumb_data_uri"] = None
        if d.get("snapshot"):
            full = (DATA_DIR / d["snapshot"]).resolve()
            if full.exists():
                try:
                    b64 = base64.b64encode(full.read_bytes()).decode("ascii")
                    d["thumb_data_uri"] = f"data:image/jpeg;base64,{b64}"
                except Exception as e:
                    print(f"⚠️ Thumbnail encode error: {e}")
        rows.append(d)
    return templates.TemplateResponse(
        "admin_list.html",
        {"request": request, "page": "student-logs", "rows": rows},
    )

@app.get("/admin/staff-logs", name="admin_staff_logs", response_class=HTMLResponse)
def admin_staff_logs(request: Request, _admin: bool = Depends(require_admin)):
    with get_conn() as conn:
        db_rows = conn.execute(
            """
            SELECT e.id, e.ts, e.location, e.direction, e.snapshot, e.person_id,
                   p.name, p.type AS person_type
            FROM events e
            LEFT JOIN persons p ON p.person_id = e.person_id
            WHERE LOWER(e.location) = 'staff' AND LOWER(p.type) = 'staff'
            ORDER BY e.id DESC
            LIMIT 200
            """
        ).fetchall()
    rows = []
    for r in db_rows:
        d = dict(r)
        d["thumb_data_uri"] = None
        if d.get("snapshot"):
            full = (DATA_DIR / d["snapshot"]).resolve()
            if full.exists():
                try:
                    b64 = base64.b64encode(full.read_bytes()).decode("ascii")
                    d["thumb_data_uri"] = f"data:image/jpeg;base64,{b64}"
                except Exception as e:
                    print(f"⚠️ Thumbnail encode error: {e}")
        rows.append(d)
    return templates.TemplateResponse(
        "admin_list.html",
        {"request": request, "page": "staff-logs", "rows": rows},
    )



@app.get("/admin/person/{person_id}", name="admin_person_detail", response_class=HTMLResponse)
def admin_person_detail(
    person_id: str,
    request: Request,
    _admin: bool = Depends(require_admin),
):
    """Per-person attendance profile page."""
    # Basic person info
    person = get_person_row(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    # Load latest events for this person
    with get_conn() as conn:
        events = conn.execute(
            """
            SELECT id, ts, location, direction, snapshot
            FROM events
            WHERE person_id = ?
            ORDER BY ts DESC
            LIMIT 300
            """,
            (person_id,),
        ).fetchall()

    # Build summary (in Python so template simple rahe)
    total_events = len(events)
    first_ts = events[-1]["ts"] if total_events > 0 else None
    last_ts = events[0]["ts"] if total_events > 0 else None

    def _loc_count(loc: str) -> int:
        return sum(
            1
            for e in events
            if (e["location"] or "").strip().lower() == loc
        )

    classroom_in = sum(
        1
        for e in events
        if (e["location"] or "").strip().lower() == "classroom"
        and (e["direction"] or "").strip().upper() == "IN"
    )

    summary = {
        "total_events": total_events,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "gate": _loc_count("gate"),
        "classroom": _loc_count("classroom"),
        "staff": _loc_count("staff"),
        "classroom_in": classroom_in,
    }

    ctx = {
        "request": request,
        "person": person,
        "events": events,
        "summary": summary,
    }
    return templates.TemplateResponse("student_profile.html", ctx)




















































# ---------- Admin APIs (LOCKED) ----------
@app.post("/api/enroll_face", name="api_enroll_face")
async def api_enroll_face(
    person_id: str = Form(...),
    name: str = Form(""),
    person_type: str = Form("student"),
    image: UploadFile = File(...),
    _admin: bool = Depends(require_admin),
):
    person_id = person_id.strip()
    name = name.strip()
    person_type = (person_type or "student").strip().lower()
    if person_type not in {"student", "staff"}:
        person_type = "student"

    if not person_id:
        return {"ok": False, "error": "person_id required"}
    if not name:
        return {"ok": False, "error": "name required"}

    b = await image.read()
    bgr = decode_upload_to_bgr(b)
    if bgr is None:
        return {"ok": False, "error": "invalid image"}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bbox = detect_largest_face_bbox(gray)
    if bbox is None:
        return {"ok": False, "error": "no face detected"}

    created, err = create_person_if_missing(person_id, name, person_type)
    if err == "already_enrolled":
        existing = get_person_row(person_id)
        return {"ok": False, "error": f"person_id already enrolled as '{existing['name']}'."}
    if err == "type_mismatch":
        existing = get_person_row(person_id)
        existing_type = (existing["type"] or "student").strip().lower()
        return {"ok": False, "error": f"type mismatch (already '{existing_type}')"}

    face200 = crop_face_gray_200(gray, bbox)
    person_dir = FACES_DIR / person_id
    person_dir.mkdir(parents=True, exist_ok=True)
    idx = len(list(person_dir.glob("*.jpg"))) + 1
    out_path = person_dir / f"{idx:03d}.jpg"
    cv2.imwrite(str(out_path), face200)

    return {"ok": True, "saved": out_path.name, "count": idx, "created_person": created, "person_type": person_type}

@app.post("/api/train", name="api_train")
def api_train(_admin: bool = Depends(require_admin)):
    return train_model()

# ---------- Public API (kiosks) ----------
@app.post("/api/recognize")
async def api_recognize(
    mode: str = Form(...),
    image: UploadFile = File(...),
    auto_punch: str = Form("1"),
    direction: str = Form(""),
):
    mode = mode.strip().lower()
    direction = direction.strip().upper()
    if mode not in {"gate", "classroom", "staff"}:
        return {"ok": False, "error": "invalid mode"}

    load_model_if_needed()
    if _lbph_model is None or _label_to_person is None:
        return {"ok": False, "error": "model not trained yet"}

    b = await image.read()
    bgr = decode_upload_to_bgr(b)
    if bgr is None:
        return {"ok": False, "error": "invalid image"}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bbox = detect_largest_face_bbox(gray)
    if bbox is None:
        return {"ok": True, "recognized": False, "reason": "no face"}

    face200 = crop_face_gray_200(gray, bbox)
    label, dist = _lbph_model.predict(face200)
    person_id = _label_to_person.get(str(label))

    threshold = get_current_threshold()

    # LBPH distance: LOWER = closer match. If distance > threshold, treat as unknown. ([stackoverflow.com](https://stackoverflow.com/questions/39010477/confidence-in-opencv-facerecognizer-predict-method-output))
    if person_id is None or float(dist) > threshold:
        return {
            "ok": True,
            "recognized": False,
            "distance": float(dist),
            "threshold": threshold,
        }

    row = get_person_row(person_id)
    if not row:
        return {"ok": True, "recognized": False, "reason": "recognized but not enrolled"}

    name = row["name"] or ""
    person_type = (row["type"] or "student").strip().lower()

    if mode == "classroom" and person_type != "student":
        return {"ok": True, "recognized": False, "reason": "not_student", "person_id": person_id, "name": name}
    if mode == "staff" and person_type != "staff":
        return {"ok": True, "recognized": False, "reason": "not_staff", "person_id": person_id, "name": name}

    punched = False
    used_dir = None
    reason = None
    passing_text = None
    cooldown_rem = 0

    if auto_punch == "1":
        location = mode  # Already lowercase
        cooldown_rem = cooldown_remaining_seconds(person_id, location)
        if cooldown_rem > 0:
            punched = False
            reason = "cooldown"
        else:
            if mode == "gate":
                used_dir = gate_passing_label(now_local_dt())
                passing_text = gate_passing_text(used_dir)
                face240 = crop_face_bgr_240(bgr, bbox)
                snap_rel = save_snapshot_bgr(face240, location, person_id)
                punched, reason = insert_event(person_id, location, used_dir, snapshot=snap_rel)
            elif mode == "classroom":
                used_dir = direction if direction else next_direction(person_id, location)
                punched, reason = insert_event(person_id, location, used_dir, snapshot=None)
            else:  # staff
                used_dir = direction if direction else next_direction(person_id, location)
                punched, reason = insert_event(person_id, location, used_dir, snapshot=None)
            cooldown_rem = cooldown_remaining_seconds(person_id, location)

    return {
        "ok": True,
        "recognized": True,
        "person_id": person_id,
        "name": name,
        "person_type": person_type,
        "distance": float(dist),
        "threshold": threshold,
        "punched": punched,
        "direction": used_dir,
        "location": mode,
        "reason": reason,
        "passing_text": passing_text,
        "min_gap_seconds": min_gap_for_location(mode),
        "cooldown_remaining_seconds": cooldown_rem,
    }

# ---------- ✅ Serve Snapshots (Admin Only) ----------
@app.get("/admin/media/{path:path}")
def serve_snapshot(path: str, _admin: bool = Depends(require_admin)):
    """✅ Serve snapshot images to admin - prevents directory traversal"""
    full_path = (DATA_DIR / path).resolve()
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    # Security: Prevent directory traversal attacks
    if not str(full_path).startswith(str(DATA_DIR.resolve())):
        raise HTTPException(status_code=403, detail="Access denied")
    return FileResponse(full_path)

# ---------- Small stubs ----------
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)

@app.get("/meta.json", include_in_schema=False)
def meta_json():
    return JSONResponse({"name": "Attendance System", "version": "mvp-1"})

# ---------- Redirect unknown URLs ----------
@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return RedirectResponse(url=request.url_for("home"))
    if exc.status_code == 401:
        return HTMLResponse("Unauthorized", status_code=401, headers={"WWW-Authenticate": ADMIN_REALM})
    return HTMLResponse(str(exc.detail), status_code=exc.status_code)