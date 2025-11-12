# Smart Reminder (Demo Skeleton)

This is a **minimal** project skeleton for a face-recognition powered reminder demo:
- Recognize person → Fetch upcoming events (local JSON or Google Calendar) → Extract items → Notify → Confirm → Log.

## Structure
- `data/` — demo data & logs
- `embeddings/` — optional face images (e.g., phuc.jpg, linh.jpg)
- `frontend/index.html` — single-file UI (Tailwind + inline JS; you will paste code later)
- Python files:
  - `logic.py` — core logic (JSON IO, parse label/items, pick event)
  - `main.py` — CLI entrypoint (runs end-to-end without UI)
  - `notify.py` — console/TTS notification helper
  - `calendar_api.py` — optional Google Calendar integration
  - `voice_confirm.py` — optional voice confirmation
  - `face_recog.py` — optional camera face recognition
  - `server.py` — optional FastAPI to serve the UI

Fill these files with your implementation when ready.
