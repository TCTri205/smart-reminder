# smart-reminder/server.py
from __future__ import annotations

# Ẩn cảnh báo pkg_resources từ face_recognition_models (không ảnh hưởng chức năng)
import warnings
warnings.filterwarnings(
    "ignore",
    message=r"pkg_resources is deprecated as an API",
    category=UserWarning,
    module=r"face_recognition_models",
)

import os
import base64
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query, Path, Body, Response, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, EmailStr
import numpy as np

# Modules (đồng bộ cùng dự án)
from logic import (
    load_json,
    save_json,
    now_local,
    extract_label_from_title,
    extract_items_from_description,
    default_items_for,
    merge_items,
    pick_next_event,
    get_user_by_face_id,
    get_user_by_id,
)
from calendar_api import get_upcoming_events
from notify import compose_text, speak  # TTS bất đồng bộ (BackgroundTasks)
import devlog  # bộ đệm log + auto-flush nền

# ----------------- Env & paths -----------------
ENV = os.environ
DATA_DIR = ENV.get("DATA_DIR", "data")
USERS_PATH = os.path.join(DATA_DIR, "users.json")
LABELS_PATH = os.path.join(DATA_DIR, "labels.json")
LOG_PATH = os.path.join(DATA_DIR, ENV.get("LOG_FILENAME", "reminders_log.json"))
EMBEDDINGS_DIR = ENV.get("EMBEDDINGS_DIR", "embeddings")

DEFAULT_HOURS = float(ENV.get("HOURS_LOOKAHEAD", "2"))
DEFAULT_ENABLE_TTS = ENV.get("ENABLE_TTS", "true").lower() in ("1", "true", "yes", "on")
DEFAULT_USE_GOOGLE = ENV.get("USE_GOOGLE_CALENDAR", "true").lower() in ("1", "true", "yes", "on")

CAMERA_INDEX = int(ENV.get("CAMERA_INDEX", "0"))
RECOG_TOLERANCE = float(ENV.get("RECOG_TOLERANCE", "0.6"))  # 0.6 phổ biến
RECOG_MAX_FRAMES = int(ENV.get("RECOG_MAX_FRAMES", "120"))
RECOG_MIN_VOTES = int(ENV.get("RECOG_MIN_VOTES", "3"))

# Throttle/caching
EVENT_CACHE_TTL = int(ENV.get("EVENT_CACHE_TTL", "30"))            # giây
RESULT_CACHE_TTL_MS = int(ENV.get("RESULT_CACHE_TTL_MS", "900"))   # ms
TTS_COOLDOWN_SEC = int(ENV.get("TTS_COOLDOWN_SEC", "15"))          # fallback đơn giản
# Nếu >0: áp dụng cooldown = max(TTS_COOLDOWN_SEC, events_count * TTS_COOLDOWN_PER_EVENT)
TTS_COOLDOWN_PER_EVENT = int(ENV.get("TTS_COOLDOWN_PER_EVENT", "0"))

# Dev log buffer config
LOG_BUFFER_MAX = int(ENV.get("LOG_BUFFER_MAX", "200"))
LOG_INACTIVITY_FLUSH_SECS = int(ENV.get("LOG_INACTIVITY_FLUSH_SECS", "90"))
LOG_CHECK_INTERVAL_SECS = int(ENV.get("LOG_CHECK_INTERVAL_SECS", "5"))

# ----------------- FastAPI & CORS -----------------
app = FastAPI(title="Smart Reminder API", version="1.8.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"],  # mở file trực tiếp (origin null)
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",  # dev qua localhost/127.0.0.1
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- In-memory caches -----------------
# key: (email, hours) -> {"ts": epoch_sec, "events": list}
_EVENT_CACHE: Dict[tuple[str, float], Dict[str, Any]] = {}
# key: face_id -> {"ts_ms": epoch_ms, "payload": RunResponse-as-dict}
_RESULT_CACHE: Dict[str, Dict[str, Any]] = {}
# key: user_email -> last_tts_epoch_sec
_LAST_TTS: Dict[str, float] = {}

def _now_s() -> float:
    return time.time()

def _now_ms() -> int:
    return int(time.time() * 1000)

def _event_cache_get(email: str, hours: float) -> Optional[List[Dict[str, Any]]]:
    key = (email.strip().lower(), float(hours))
    row = _EVENT_CACHE.get(key)
    if not row:
        return None
    if (_now_s() - float(row.get("ts", 0))) > EVENT_CACHE_TTL:
        _EVENT_CACHE.pop(key, None)
        return None
    return row.get("events") or []

def _event_cache_set(email: str, hours: float, events: List[Dict[str, Any]]) -> None:
    key = (email.strip().lower(), float(hours))
    _EVENT_CACHE[key] = {"ts": _now_s(), "events": events}

def _result_cache_get(face_id: str) -> Optional[Dict[str, Any]]:
    row = _RESULT_CACHE.get(face_id)
    if not row:
        return None
    if (_now_ms() - int(row.get("ts_ms", 0))) > RESULT_CACHE_TTL_MS:
        _RESULT_CACHE.pop(face_id, None)
        return None
    return row.get("payload")

def _result_cache_set(face_id: str, payload: Dict[str, Any]) -> None:
    _RESULT_CACHE[face_id] = {"ts_ms": _now_ms(), "payload": payload}

# ----------------- Schemas -----------------
class RunRequest(BaseModel):
    image_b64: Optional[str] = Field(None, description="Ảnh base64 (data URL hoặc raw b64) từ trình duyệt")
    face_id: Optional[str] = Field(None, description="Nếu None và không có image_b64 → server cố gắng dùng camera")
    use_google: bool = Field(default=DEFAULT_USE_GOOGLE)
    hours: float = Field(default=DEFAULT_HOURS, gt=0)
    enable_tts: bool = Field(default=DEFAULT_ENABLE_TTS)
    fallback_local: bool = Field(default=False, description="(Tùy chọn) Không dùng trong demo này")

class RunResponse(BaseModel):
    user: Optional[Dict[str, Any]] = None
    event: Optional[Dict[str, Any]] = None
    items: List[str] = []
    say_text: str = ""
    hours_lookahead: float = DEFAULT_HOURS

class LabelUpsert(BaseModel):
    user_id: int
    label: str
    default_items: List[str] = []

class UserCreate(BaseModel):
    name: str
    email: EmailStr
    face_id: str = Field(..., pattern=r"^[A-Za-z0-9_\-\.]+$")
    role: str = Field("member", pattern=r"^(admin|member)$")

class UserUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[EmailStr] = None
    face_id: Optional[str] = Field(None, pattern=r"^[A-Za-z0-9_\-\.]+$")
    role: Optional[str] = Field(None, pattern=r"^(admin|member)$")

# Upload ảnh (tương thích cũ: lưu JPG/PNG)
class EmbeddingUpload(BaseModel):
    face_id: str = Field(..., pattern=r"^[A-Za-z0-9_\-\.]+$")
    image_b64: str  # chấp nhận data URL hoặc chỉ base64

# Thêm encoding mới từ ảnh → ghi vào encs.npy
class AddEncodingRequest(BaseModel):
    face_id: str = Field(..., pattern=r"^[A-Za-z0-9_\-\.]+$")
    image_b64: str

# ----------------- Utilities (IO: users/labels) -----------------
def _load_users() -> List[Dict[str, Any]]:
    users = load_json(USERS_PATH, default=[])
    return users if isinstance(users, list) else []

def _save_users(users: List[Dict[str, Any]]) -> None:
    save_json(USERS_PATH, users)

def _load_labels() -> List[Dict[str, Any]]:
    labels = load_json(LABELS_PATH, default=[])
    return labels if isinstance(labels, list) else []

def _save_labels(labels: List[Dict[str, Any]]) -> None:
    save_json(LABELS_PATH, labels)

def _next_user_id(users: List[Dict[str, Any]]) -> int:
    max_id = 0
    for u in users:
        try:
            max_id = max(max_id, int(u.get("id", 0)))
        except Exception:
            continue
    return max_id + 1

def _ensure_unique_user(
    users: List[Dict[str, Any]],
    email: str,
    face_id: str,
    ignore_id: Optional[int] = None
) -> None:
    email_norm = (email or "").strip().lower()
    face_norm = (face_id or "").strip()
    for u in users:
        if ignore_id is not None and str(u.get("id")) == str(ignore_id):
            continue
        if str(u.get("email", "")).strip().lower() == email_norm:
            raise HTTPException(status_code=400, detail="EMAIL_EXISTS")
        if str(u.get("face_id", "")).strip() == face_norm:
            raise HTTPException(status_code=400, detail="FACE_ID_EXISTS")

# ----------------- Camera guard (chống gọi chồng) -----------------
_CAM_LOCK = threading.Lock()

# ----------------- Helpers (ảnh/nhận diện & encodings) -----------------
def _decode_data_url(data_url: str) -> Tuple[bytes, str]:
    if not data_url:
        raise HTTPException(status_code=400, detail="MISSING_IMAGE")
    ext = "jpg"
    payload = data_url
    if "," in data_url and data_url.startswith("data:"):
        header, payload = data_url.split(",", 1)
        if "image/png" in header:
            ext = "png"
        elif "image/webp" in header:
            ext = "webp"
        else:
            ext = "jpg"
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="BAD_IMAGE_BASE64")
    if len(raw) < 1024:
        raise HTTPException(status_code=400, detail="IMAGE_TOO_SMALL")
    return raw, ext

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

# ---------- Per-face NPY helpers ----------
def _face_dir(face_id: str) -> str:
    return os.path.join(EMBEDDINGS_DIR, face_id)

def _face_npy(face_id: str) -> str:
    return os.path.join(_face_dir(face_id), "encs.npy")

def _face_meta(face_id: str) -> str:
    return os.path.join(_face_dir(face_id), "meta.json")

def _append_encoding_npy(face_id: str, vec128: "np.ndarray") -> int:
    """
    Append 1 vector 128D vào embeddings/<face_id>/encs.npy (float32).
    Trả về tổng số vectors sau khi thêm.
    """
    import numpy as np
    d = _face_dir(face_id)
    _ensure_dir(d)
    p = _face_npy(face_id)
    v = vec128.astype(np.float32, copy=False).reshape(1, 128)

    if os.path.isfile(p):
        try:
            arr = np.load(p, allow_pickle=False)
            if arr.ndim == 1 and arr.shape == (128,):
                arr = arr.reshape(1, 128)
            if arr.ndim != 2 or arr.shape[1] != 128:
                # file hỏng → thay mới
                arr = v
            else:
                arr = arr.astype(np.float32, copy=False)
                arr = np.vstack([arr, v])
        except Exception:
            arr = v
    else:
        arr = v

    np.save(p, arr, allow_pickle=False)

    # cập nhật meta.json
    meta = {"updated_at": now_local().isoformat(), "count": int(arr.shape[0]), "dims": 128}
    try:
        save_json(_face_meta(face_id), meta)
    except Exception:
        pass
    return int(arr.shape[0])

def _list_faces_with_counts() -> List[Dict[str, Any]]:
    """
    Liệt kê các face có encs.npy và số vector tương ứng.
    """
    import numpy as np
    out: List[Dict[str, Any]] = []
    if not os.path.isdir(EMBEDDINGS_DIR):
        return out
    for name in os.listdir(EMBEDDINGS_DIR):
        d = os.path.join(EMBEDDINGS_DIR, name)
        if not os.path.isdir(d):
            continue
        p = os.path.join(d, "encs.npy")
        if not os.path.isfile(p):
            continue
        try:
            arr = np.load(p, allow_pickle=False)
            if arr.ndim == 1 and arr.shape == (128,):
                cnt = 1
            elif arr.ndim == 2 and arr.shape[1] == 128:
                cnt = int(arr.shape[0])
            else:
                cnt = 0
        except Exception:
            cnt = 0
        out.append({"face_id": name, "vectors": cnt})
    return out

def _delete_face_all(face_id: str) -> int:
    """
    Xoá toàn bộ vectors của face_id (xoá encs.npy & meta.json nếu có).
    Trả: 1 nếu có xoá, 0 nếu không.
    """
    removed = 0
    p = _face_npy(face_id)
    if os.path.isfile(p):
        try:
            os.remove(p)
            removed = 1
        except Exception:
            pass
    pm = _face_meta(face_id)
    if os.path.isfile(pm):
        try:
            os.remove(pm)
        except Exception:
            pass
    # Giữ lại ảnh JPG (nếu có) để tương thích cũ; không xoá thư mục.
    return removed

def _delete_vector_by_idx(face_id: str, idx: int) -> int:
    """
    Xoá 1 vector theo index trong encs.npy. Trả về số lượng còn lại.
    """
    import numpy as np
    p = _face_npy(face_id)
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="VECTOR_NOT_FOUND")
    arr = np.load(p, allow_pickle=False)
    if arr.ndim == 1 and arr.shape == (128,):
        if idx != 0:
            raise HTTPException(status_code=404, detail="VECTOR_NOT_FOUND")
        # xoá file luôn
        try:
            os.remove(p)
        except Exception:
            pass
        try:
            os.remove(_face_meta(face_id))
        except Exception:
            pass
        return 0

    if arr.ndim != 2 or arr.shape[1] != 128:
        raise HTTPException(status_code=500, detail="ENC_FILE_CORRUPTED")

    n = arr.shape[0]
    if idx < 0 or idx >= n:
        raise HTTPException(status_code=404, detail="VECTOR_NOT_FOUND")
    arr = np.delete(arr, idx, axis=0)
    if arr.shape[0] == 0:
        try:
            os.remove(p)
        except Exception:
            pass
        try:
            os.remove(_face_meta(face_id))
        except Exception:
            pass
        return 0
    np.save(p, arr, allow_pickle=False)
    meta = {"updated_at": now_local().isoformat(), "count": int(arr.shape[0]), "dims": 128}
    try:
        save_json(_face_meta(face_id), meta)
    except Exception:
        pass
    return int(arr.shape[0])

# ---------- Nhận diện từ ảnh (client) dùng vectors .npy ----------
def _recognize_from_image_b64_npy(image_b64: str, tol: float) -> Optional[str]:
    """
    Dùng ảnh client gửi để nhận diện. Trả face_id nếu khớp, None nếu không.
    Nguồn vectors: face_recog.load_known_faces(EMBEDDINGS_DIR)
    """
    try:
        import numpy as np
        import cv2
        import face_recognition as fr
        from face_recog import load_known_faces
    except Exception:
        raise HTTPException(status_code=500, detail="FACE_LIBS_MISSING")

    raw, _ = _decode_data_url(image_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="BAD_IMAGE_DECODE")

    # Resize nhỏ cho nhanh
    h, w = bgr.shape[:2]
    target_w = 320
    if w > target_w:
        scale = target_w / float(w)
        bgr = cv2.resize(bgr, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    boxes = fr.face_locations(rgb, model="hog")
    if not boxes:
        return None
    encs = fr.face_encodings(rgb, boxes)
    if not encs:
        return None
    q = encs[0]

    known = load_known_faces(EMBEDDINGS_DIR)  # {fid: [np.ndarray(128), ...]}
    if not known:
        return None

    best_face_id = None
    best_dist = 9e9
    for fid, vecs in known.items():
        if not vecs:
            continue
        dists = fr.face_distance(vecs, q)
        if dists.size == 0:
            continue
        d = float(dists.min())
        if d < best_dist:
            best_dist = d
            best_face_id = fid

    if best_face_id is not None and best_dist <= tol:
        return best_face_id
    return None

# ----------------- App lifecycle (devlog) -----------------
@app.on_event("startup")
def _on_startup():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
    # Cấu hình & bật auto-flush (90s không có log mới sẽ tự flush)
    devlog.configure(data_dir=DATA_DIR, log_filename=os.path.basename(LOG_PATH), buffer_max=LOG_BUFFER_MAX)
    devlog.start_auto_flusher(inactivity_secs=LOG_INACTIVITY_FLUSH_SECS, check_interval_secs=LOG_CHECK_INTERVAL_SECS)

@app.on_event("shutdown")
def _on_shutdown():
    # Dừng thread + ép flush nếu còn đệm
    try:
        devlog.stop_auto_flusher()
    except Exception:
        pass

# ----------------- Health & Embeddings -----------------
@app.get("/health")
def health():
    # đếm số face có encs.npy (nhanh, không tải toàn bộ vectors)
    encs = _list_faces_with_counts()
    dstat = devlog.status()
    return {
        "status": "ok",
        "ts": now_local().isoformat(),
        "event_cache_keys": len(_EVENT_CACHE),
        "result_cache_keys": len(_RESULT_CACHE),
        "enc_faces": len(encs),
        "devlog": dstat,
    }

@app.get("/health/camera")
def health_camera():
    try:
        import cv2
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_ANY)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return {"status": "unavailable", "index": CAMERA_INDEX}
        h, w = frame.shape[:2]
        return {"status": "ok", "width": w, "height": h, "index": CAMERA_INDEX}
    except Exception:
        return {"status": "error", "index": CAMERA_INDEX}

# ==== DEV LOG ENDPOINTS (phục vụ dev; UI không bắt buộc gọi) ====
@app.get("/dev/logs/status")
def dev_logs_status():
    return devlog.status()

@app.get("/dev/logs/buffer")
def dev_logs_buffer():
    """Xem nhanh bộ đệm log (không chạm đĩa)."""
    return {"status": "ok", **devlog.status(), "preview": devlog.preview(5)}

@app.post("/dev/logs/flush")
def dev_logs_flush():
    """Flush bộ đệm xuống file JSON (ngay lập tức)."""
    total = devlog.flush_if_inactive(force=True)  # ép flush nếu có
    if total is None:
        existing = load_json(LOG_PATH, default=[])
        total = len(existing) if isinstance(existing, list) else 0
    return {"status": "ok", "total_records": int(total), "flushed_now": True}

# ========== ẢNH (tương thích cũ) ==========
@app.options("/embeddings/upload")
def embeddings_upload_options():
    return Response(status_code=204)

@app.post("/embeddings/upload")
def embeddings_upload(data: EmbeddingUpload):
    raw, ext = _decode_data_url(data.image_b64)
    face_id = data.face_id.strip()
    target_dir = _face_dir(face_id)
    os.makedirs(target_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{ts}.{ext}"
    fpath = os.path.join(target_dir, fname)
    try:
        with open(fpath, "wb") as f:
            f.write(raw)
    except Exception:
        raise HTTPException(status_code=500, detail="SAVE_FAILED")

    return {"status": "ok", "face_id": face_id, "path": fpath.replace("\\", "/"), "filename": fname}

# ========== ENCODINGS .NPY (khuyến nghị) ==========
@app.post("/embeddings/add-encoding")
def embeddings_add_encoding(req: AddEncodingRequest):
    """
    Nhận image_b64 → tính vector 128D → append -> embeddings/<face_id>/encs.npy
    """
    try:
        import numpy as np
        import cv2
        import face_recognition as fr
    except Exception:
        raise HTTPException(status_code=500, detail="FACE_LIBS_MISSING")

    raw, _ = _decode_data_url(req.image_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="BAD_IMAGE_DECODE")

    # Resize nhanh
    h, w = bgr.shape[:2]
    target_w = 320
    if w > target_w:
        scale = target_w / float(w)
        bgr = cv2.resize(bgr, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    boxes = fr.face_locations(rgb, model="hog")
    if not boxes:
        raise HTTPException(status_code=422, detail="NO_FACE_IN_IMAGE")
    encs = fr.face_encodings(rgb, boxes)
    if not encs:
        raise HTTPException(status_code=422, detail="NO_FACE_ENCODING")

    vec = encs[0].astype("float32")
    face_id = req.face_id.strip()
    total = _append_encoding_npy(face_id, vec)
    return {"status": "ok", "face_id": face_id, "count_after": total, "dims": 128}

@app.get("/embeddings/list")
def embeddings_list():
    return {"items": _list_faces_with_counts()}

@app.delete("/embeddings/{face_id}")
def embeddings_delete_face(face_id: str = Path(..., pattern=r"^[A-Za-z0-9_\-\.]+$")):
    removed = _delete_face_all(face_id)
    return {"status": "ok", "removed_faces": removed}

@app.delete("/embeddings/{face_id}/{idx}")
def embeddings_delete_vector(
    face_id: str = Path(..., pattern=r"^[A-Za-z0-9_\-\.]+$"),
    idx: int = Path(...)
):
    remaining = _delete_vector_by_idx(face_id, idx)
    return {"status": "ok", "face_id": face_id, "remaining": remaining}

# ----------------- /run -----------------
@app.post("/run", response_model=RunResponse)
def run(req: RunRequest, background_tasks: BackgroundTasks):
    """
    Luồng xử lý:
      - Nếu có req.image_b64: nhận diện từ ảnh trình duyệt (không mở webcam server).
      - Ngược lại: nếu req.face_id == None → thử dùng camera server (có lock).
        * Nếu camera bận/không mở được → trả 200 với payload rỗng để vòng lặp client không lỗi.
      - Tìm user theo face_id → nếu không có: trả 200 payload 'nhẹ' (không 4xx để auto-run không đứt).
      - Lấy Google Calendar events (cache theo email+hours trong EVENT_CACHE_TTL giây)
      - Chọn event gần nhất → trích label, items → merge
      - Dựng say_text ngay (compose_text) và TRẢ JSON NGAY.
      - Nếu enable_tts & hết cooldown → background_tasks.add_task(speak, say_text)
      - Tránh 429: cache result theo face_id trong RESULT_CACHE_TTL_MS.
    """
    users = _load_users()
    labels_cfg = _load_labels()

    # 1) Xác định face_id
    face_id: Optional[str] = req.face_id

    # 1a) Có ảnh từ client → nhận diện theo ảnh (nhanh, không mở webcam server)
    if req.image_b64:
        try:
            from face_recog import load_known_faces  # để đảm bảo libs sẵn sàng
        except Exception:
            return RunResponse(user=None, event=None, items=[], say_text="(Face libs missing)", hours_lookahead=req.hours)

        known = load_known_faces(EMBEDDINGS_DIR)
        if not known:
            return RunResponse(user=None, event=None, items=[], say_text="(No encodings yet)", hours_lookahead=req.hours)

        matched = _recognize_from_image_b64_npy(req.image_b64, RECOG_TOLERANCE)
        if not matched:
            return RunResponse(user=None, event=None, items=[], say_text="(Unknown person)", hours_lookahead=req.hours)
        face_id = matched

    # 1b) Không có ảnh & không có face_id → dùng camera server (chỉ khi thật sự cần)
    if not req.image_b64 and not face_id:
        try:
            from face_recog import load_known_faces, recognize_once
        except Exception:
            return RunResponse(user=None, event=None, items=[], say_text="(Face libs missing)", hours_lookahead=req.hours)

        known_faces = load_known_faces(EMBEDDINGS_DIR)
        if not known_faces:
            return RunResponse(user=None, event=None, items=[], say_text="(No encodings yet)", hours_lookahead=req.hours)

        if not _CAM_LOCK.acquire(blocking=False):
            return RunResponse(user=None, event=None, items=[], say_text="(Camera busy)", hours_lookahead=req.hours)

        try:
            try:
                detected = recognize_once(
                    known_faces=known_faces,
                    tolerance=RECOG_TOLERANCE,
                    max_frames=RECOG_MAX_FRAMES,
                    camera_index=CAMERA_INDEX,
                    min_votes=RECOG_MIN_VOTES,
                )
            except Exception:
                return RunResponse(user=None, event=None, items=[], say_text="(Camera open failed)", hours_lookahead=req.hours)

            if not detected:
                return RunResponse(user=None, event=None, items=[], say_text="(Unknown person)", hours_lookahead=req.hours)
            face_id = detected
        finally:
            if _CAM_LOCK.locked():
                try:
                    _CAM_LOCK.release()
                except Exception:
                    pass

    # 2) Nếu vẫn chưa có face_id → trả 200 'nhẹ'
    if not face_id:
        return RunResponse(user=None, event=None, items=[], say_text="(No face)", hours_lookahead=req.hours)

    # 2.5) Result cache (đỡ dội khi auto-run 1s)
    cached = _result_cache_get(face_id)
    if cached is not None:
        return RunResponse(**cached)

    # 3) Tìm user
    user = get_user_by_face_id(face_id, users)
    if not user:
        return RunResponse(user=None, event=None, items=[], say_text="(Face not registered)", hours_lookahead=req.hours)

    # 4) Lấy events (Google) với cache
    events: List[Dict[str, Any]] = []
    if req.use_google:
        c = _event_cache_get(user["email"], req.hours)
        if c is not None:
            events = c
        else:
            try:
                events = get_upcoming_events(user_email=user["email"], hours_ahead=req.hours, data_dir=DATA_DIR)
            except Exception:
                events = []
            _event_cache_set(user["email"], req.hours, events)

    # 5) Chọn event gần nhất
    event = pick_next_event(events, now_local())

    # 6) Parse label & items
    label = extract_label_from_title(event.get("title") if event else None)
    defaults = default_items_for(user.get("id"), label, labels_cfg)
    extras = extract_items_from_description(event.get("description") if event else None)
    items = merge_items(defaults, extras)

    # 7) Dựng payload và câu nói (compose_text) NGAY LẬP TỨC
    payload_dict = {
        "user": user,
        "event": event,
        "items": items,
        "hours_lookahead": req.hours,
        "say_text": "",
    }
    say_text = compose_text(payload_dict)
    payload_dict["say_text"] = say_text

    # 7.1) Tính cooldown TTS
    cooldown = TTS_COOLDOWN_SEC
    if TTS_COOLDOWN_PER_EVENT > 0:
        events_count = len(events or [])
        cooldown = max(TTS_COOLDOWN_SEC, events_count * TTS_COOLDOWN_PER_EVENT)

    do_tts = bool(req.enable_tts)
    last = _LAST_TTS.get(user["email"], 0.0)
    if do_tts and (_now_s() - last) < cooldown:
        do_tts = False

    # 7.2) Nếu TTS được phép → chạy NỀN (không chặn response)
    if do_tts and say_text:
        _LAST_TTS[user["email"]] = _now_s()
        background_tasks.add_task(speak, say_text)

    # 8) Ghi log vào RAM (devlog; không chạm đĩa)
    devlog.append(
        {
            "user_email": user.get("email"),
            "event_id": (event or {}).get("id"),
            "items": items,
            "confirmed": False,
            "confirm_mode": "none",
            "say_text": say_text,
        }
    )

    # 9) Cache và trả response
    _result_cache_set(face_id, payload_dict)
    return RunResponse(**payload_dict)

# ----------------- Member APIs (labels) -----------------
@app.get("/labels/all")
def labels_all(user_id: int = Query(..., description="ID của user")):
    labels = _load_labels()
    out = []
    for row in labels:
        if str(row.get("user_id")) == str(user_id):
            out.append({"label": row.get("label"), "default_items": row.get("default_items") or []})
    return {"items": out, "user_id": user_id}

@app.post("/labels/set-defaults")
def labels_set_defaults(data: LabelUpsert):
    labels = _load_labels()
    user_id = data.user_id
    norm_label = data.label.strip()

    # upsert theo (user_id, label)
    found = False
    for row in labels:
        if str(row.get("user_id")) == str(user_id) and str(row.get("label", "")).strip() == norm_label:
            row["default_items"] = list(dict.fromkeys([it.strip() for it in data.default_items if it.strip()]))
            found = True
            break
    if not found:
        new_id = 1 + max([int(x.get("id", 0)) for x in labels] + [0])
        labels.append(
            {
                "id": new_id,
                "user_id": user_id,
                "label": norm_label,
                "default_items": list(dict.fromkeys([it.strip() for it in data.default_items if it.strip()])),
            }
        )
    _save_labels(labels)
    return {"status": "ok"}

@app.delete("/labels/remove")
def labels_remove(user_id: int = Query(...), label: str = Query(...)):
    labels = _load_labels()
    norm_label = (label or "").strip()
    new_labels = [row for row in labels if not (str(row.get("user_id")) == str(user_id) and str(row.get("label", "")).strip() == norm_label)]
    _save_labels(new_labels)
    return {"status": "ok", "removed": len(labels) - len(new_labels)}

# ----------------- Admin APIs (users) -----------------
@app.get("/users")
def users_list():
    return {"items": _load_users()}

@app.post("/users")
def users_create(data: UserCreate):
    users = _load_users()
    _ensure_unique_user(users, email=data.email, face_id=data.face_id)

    new_user = {
        "id": _next_user_id(users),
        "name": data.name.strip(),
        "email": data.email.strip().lower(),
        "face_id": data.face_id.strip(),
        "role": data.role,
    }
    users.append(new_user)
    _save_users(users)
    return new_user

@app.put("/users/{user_id}")
def users_update(
    user_id: int = Path(...),
    data: UserUpdate = Body(...),
):
    users = _load_users()
    user = get_user_by_id(user_id, users)
    if not user:
        raise HTTPException(status_code=404, detail="NOT_FOUND")

    # Chuẩn bị giá trị mới
    new_email = data.email.strip().lower() if data.email else user["email"]
    new_face = data.face_id.strip() if (data.face_id is not None) else user["face_id"]

    # Đảm bảo unique (bỏ qua chính user_id hiện tại)
    _ensure_unique_user(users, email=new_email, face_id=new_face, ignore_id=user_id)

    if data.name is not None:
        user["name"] = data.name.strip()
    if data.email is not None:
        user["email"] = new_email
    if data.face_id is not None:
        user["face_id"] = new_face
    if data.role is not None:
        user["role"] = data.role

    _save_users(users)
    return user

@app.delete("/users/{user_id}")
def users_delete(user_id: int = Path(...)):
    users = _load_users()
    user = get_user_by_id(user_id, users)
    if not user:
        raise HTTPException(status_code=404, detail="NOT_FOUND")

    # Xoá user
    new_users = [u for u in users if str(u.get("id")) != str(user_id)]
    _save_users(new_users)

    # Đồng thời xoá labels thuộc user này (đơn giản hoá demo)
    labels = _load_labels()
    new_labels = [row for row in labels if str(row.get("user_id")) != str(user_id)]
    _save_labels(new_labels)

    return {"status": "ok", "deleted_user_id": user_id, "removed_labels": len(labels) - len(new_labels)}

# ----------------- Run dev -----------------
if __name__ == "__main__":
    import uvicorn
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
    # Đảm bảo devlog hoạt động cả khi chạy trực tiếp (không qua ASGI server)
    devlog.configure(data_dir=DATA_DIR, log_filename=os.path.basename(LOG_PATH), buffer_max=LOG_BUFFER_MAX)
    devlog.start_auto_flusher(inactivity_secs=LOG_INACTIVITY_FLUSH_SECS, check_interval_secs=LOG_CHECK_INTERVAL_SECS)

    host = ENV.get("HOST", "127.0.0.1")
    port = int(ENV.get("PORT", "8000"))
    uvicorn.run("server:app", host=host, port=port, reload=True)
