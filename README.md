# College Attendance System — Face Recognition

A local web app that marks student and staff attendance automatically using face recognition, instead of manual roll calls.

## Overview

The system runs three recognition kiosks plus an admin panel:

- **Gate Kiosk** — entry/exit scanning at the college gate, with time-of-day passing labels (Morning / Afternoon / Evening).
- **Classroom Kiosk** — in/out attendance capture for students during class.
- **Staff Kiosk** — in/out attendance capture for staff.
- **Admin Panel** — enroll people, train the recognition model, adjust recognition strictness, and review logs (with snapshot thumbnails for gate events).

All matches are logged to a local SQLite database with a timestamp, location, and direction (IN/OUT), and displayed in the admin UI in Asia/Karachi local time.

## Tech Stack

- **Backend:** Python, [FastAPI](https://fastapi.tiangolo.com/), Uvicorn (ASGI server)
- **Face detection:** OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`)
- **Face recognition:** OpenCV LBPH (`cv2.face.LBPHFaceRecognizer_create`) — *not* `face_recognition`/dlib
- **Database:** SQLite via Python's built-in `sqlite3` (no ORM)
- **Frontend:** Jinja2 templates + vanilla JavaScript
- **Auth:** HTTP Basic (admin routes only), credentials from environment variables

## Features

- Face enrollment via webcam/upload, multiple samples per person (student or staff)
- LBPH model training from enrolled face images
- Real-time recognition with configurable strictness: **low / medium / high** thresholds, adjustable from the admin panel
- Automatic attendance logging with per-location cooldowns (gate/classroom/staff each have independent minimum-gap windows to prevent duplicate punches)
- Automatic IN/OUT direction toggling for classroom and staff kiosks
- Time-of-day passing labels for gate events (Morning/Afternoon/Evening)
- Admin log views with snapshot thumbnails, filterable by location (gate/classroom/staff)
- Per-person attendance profile page with summary counts
- Timezone-aware timestamps (Asia/Karachi) throughout the UI

## Project Structure

```
.
├── app/
│   ├── main.py              # FastAPI app — routes, recognition, DB, auth
│   ├── guide.txt            # quick local run notes
│   ├── static/
│   │   ├── style.css
│   │   └── img/
│   └── templates/           # Jinja2 templates (home, gate, classroom, kiosk,
│                             #   staff, admin, admin_list, logs, enroll,
│                             #   student_profile)
├── data/                     # runtime data — gitignored, created at runtime
│   ├── attendance.db         #   SQLite database
│   ├── labels.json           #   LBPH label → person_id map
│   ├── lbph_model.yml        #   trained LBPH model
│   ├── faces/                #   enrolled face images per person
│   └── snaps/                #   gate snapshot images
├── .env.example              # template for required environment variables
├── .gitignore
├── requirements.txt
└── reset_all_data.py          # dev utility: wipes all persons/events from the DB
```

## Setup & Installation

### 1. Create an environment

Using conda:

```bash
conda create -n attendance python=3.10
conda activate attendance
pip install -r requirements.txt
```

Or with plain `pip`/venv:

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Admin credentials have **no hardcoded defaults** — the app will fail to start unless they're set. Copy the example file and fill in real values:

```bash
cp .env.example .env
```

Required variables (see `.env.example`):

- `ADMIN_USERNAME` / `ADMIN_PASSWORD` — **required**, protect all `/admin*`, `/enroll`, and `/staff/kiosk` routes
- `RECOG_LEVEL` — optional, default `medium` (`low` / `medium` / `high`)
- `MIN_GAP_SECONDS_GATE` / `MIN_GAP_SECONDS_CLASSROOM` / `MIN_GAP_SECONDS_STAFF` — optional cooldown overrides, in seconds

Make sure these variables are actually exported into your shell/process environment before starting the server (e.g. via your OS, a process manager, or a tool that loads `.env` for you — this project reads `os.environ` directly and does not load `.env` itself).

### 3. Run the server

```bash
cd app
uvicorn main:app --reload
```

### 4. Access the app

Open **http://localhost:8000** in your browser:

- `/` — home
- `/gate`, `/classroom` — public kiosks
- `/staff/kiosk`, `/admin`, `/enroll`, `/logs` — admin-protected (HTTP Basic)

## About the `data/` folder

`data/` (faces, snapshots, the trained model, and the SQLite database) is **gitignored and not included in this repository** — it contains real biometric images and personal records once you start using the app. A fresh clone starts with an empty `data/` folder; you generate your own data by enrolling people and training the model from the admin panel.

## Security Notes

This is a **local development / single-institution MVP**, not hardened for public internet deployment:

- Admin auth is HTTP Basic over whatever transport you run it on — put it behind HTTPS/a reverse proxy if exposed beyond localhost.
- There's no rate limiting, account lockout, or session management beyond HTTP Basic.
- Face recognition (LBPH) is a lightweight, classical method — suitable for a small enrolled population in a controlled environment, not adversarial/production-grade biometric security.
- Treat any deployment's `data/` folder as sensitive: it contains face images and attendance records tied to real people.

## License

MIT — see [LICENSE](LICENSE).
