# smart-reminder/devlog.py
"""
Dev Log Buffer for Smart Reminder
---------------------------------
Gom log vào RAM để tránh ghi đĩa liên tục (dễ gây auto-reload khi dev).
Cung cấp API thread-safe để append/preview/flush kèm auto-flush theo thời gian
"không có log mới".

Cách dùng (trong server.py):
    from devlog import (
        configure, append, flush_to_disk, buffer_len, preview, status,
        start_auto_flusher, stop_auto_flusher
    )

    configure(data_dir="data", log_filename="reminders_log.json", buffer_max=200)
    start_auto_flusher(inactivity_secs=90, check_interval_secs=5)  # chạy nền
    append({"user_email": "a@b", "event_id": "...", "items": ["..."], "say_text": "..."})


ENV (tuỳ chọn, nếu không gọi configure()/start_auto_flusher()):
    DATA_DIR=data
    LOG_FILENAME=reminders_log.json
    LOG_BUFFER_MAX=200
    LOG_INACTIVITY_FLUSH_SECS=90
    LOG_CHECK_INTERVAL_SECS=5
"""

from __future__ import annotations

import os
import json
import threading
import time
from typing import Any, Dict, List, Optional
from datetime import datetime

# ---- optional import from project logic (prefer) ----
try:
    from logic import load_json as _load_json, save_json as _save_json, now_local as _now_local
except Exception:
    # Fallback an toàn nếu chưa có module logic (unit test độc lập)
    def _load_json(path: str, default: Any = None) -> Any:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def _save_json(path: str, data: Any) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _now_local() -> datetime:
        return datetime.now()

# ---------------- Configuration ----------------
_ENV = os.environ

_DEFAULT_DATA_DIR = _ENV.get("DATA_DIR", "data")
_DEFAULT_LOG_FILENAME = _ENV.get("LOG_FILENAME", "reminders_log.json")
_DEFAULT_BUFFER_MAX = int(_ENV.get("LOG_BUFFER_MAX", "200"))

_DEFAULT_INACTIVITY_FLUSH_SECS = int(_ENV.get("LOG_INACTIVITY_FLUSH_SECS", "90"))
_DEFAULT_CHECK_INTERVAL_SECS = int(_ENV.get("LOG_CHECK_INTERVAL_SECS", "5"))

_LOG_PATH = os.path.join(_DEFAULT_DATA_DIR, _DEFAULT_LOG_FILENAME)
_BUFFER_MAX = _DEFAULT_BUFFER_MAX

# ---------------- State ----------------
_BUFFER: List[Dict[str, Any]] = []
_LOCK = threading.Lock()

# auto-flush thread state
_AUTO_THREAD: Optional[threading.Thread] = None
_STOP_EVENT = threading.Event()
_INACTIVITY_FLUSH_SECS = _DEFAULT_INACTIVITY_FLUSH_SECS
_CHECK_INTERVAL_SECS = _DEFAULT_CHECK_INTERVAL_SECS

# mốc thời gian lần cuối có log mới (monotonic seconds)
_LAST_APPEND_MONO: Optional[float] = None

# ---------------- Helpers ----------------
def _iso_now() -> str:
    return _now_local().isoformat()

def _coerce_jsonable(obj: Any) -> Any:
    """
    Cố gắng chuyển obj về dạng JSON-serializable để tránh lỗi khi ghi file.
    - dict/list/str/int/float/bool/None giữ nguyên
    - set/tuple -> list
    - các kiểu khác -> str(obj)
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _coerce_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_coerce_jsonable(x) for x in list(obj)]
    try:
        json.dumps(obj)  # thử xem có serialize được không
        return obj
    except Exception:
        return str(obj)

def _touch_last_append() -> None:
    global _LAST_APPEND_MONO
    _LAST_APPEND_MONO = time.monotonic()

# ---------------- Configuration API ----------------
def configure(
    data_dir: Optional[str] = None,
    log_filename: Optional[str] = None,
    buffer_max: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Thiết lập đường dẫn log & giới hạn bộ đệm.
    Có thể gọi 1 lần ở server.py khởi động.
    """
    global _LOG_PATH, _BUFFER_MAX
    if data_dir is None:
        data_dir = _DEFAULT_DATA_DIR
    if log_filename is None:
        log_filename = _DEFAULT_LOG_FILENAME
    if buffer_max is None:
        buffer_max = _DEFAULT_BUFFER_MAX

    _LOG_PATH = os.path.join(data_dir, log_filename)
    _BUFFER_MAX = max(1, int(buffer_max))
    return status()

def status() -> Dict[str, Any]:
    """Trả cấu hình & tình trạng hiện tại."""
    with _LOCK:
        since_last = None
        if _LAST_APPEND_MONO is not None:
            since_last = max(0.0, time.monotonic() - _LAST_APPEND_MONO)
        return {
            "log_path": _LOG_PATH,
            "buffer_max": _BUFFER_MAX,
            "buffer_len": len(_BUFFER),
            "auto_running": bool(_AUTO_THREAD and _AUTO_THREAD.is_alive()),
            "inactivity_secs": _INACTIVITY_FLUSH_SECS,
            "check_interval_secs": _CHECK_INTERVAL_SECS,
            "since_last_append_secs": since_last,
        }

# ---------------- Public Buffer API ----------------
def append(entry: Dict[str, Any]) -> int:
    """
    Thêm 1 bản ghi log vào bộ đệm RAM. Tự động thêm timestamp ISO 'ts'.
    Trả về độ dài bộ đệm sau khi thêm.
    """
    row = dict(_coerce_jsonable(entry))
    row.setdefault("ts", _iso_now())
    with _LOCK:
        _BUFFER.append(row)
        # trim nếu vượt quá giới hạn (giữ bản ghi mới nhất)
        if len(_BUFFER) > _BUFFER_MAX:
            del _BUFFER[0 : len(_BUFFER) - _BUFFER_MAX]
    _touch_last_append()
    return buffer_len()

def buffer_len() -> int:
    """Số phần tử trong bộ đệm."""
    with _LOCK:
        return len(_BUFFER)

def preview(n: int = 5) -> List[Dict[str, Any]]:
    """Xem nhanh n bản ghi cuối (mặc định 5)."""
    n = max(0, int(n))
    with _LOCK:
        if n == 0:
            return []
        return list(_BUFFER[-n:])

def get_all() -> List[Dict[str, Any]]:
    """Lấy bản sao toàn bộ bộ đệm (cẩn thận kích thước)."""
    with _LOCK:
        return list(_BUFFER)

def clear() -> int:
    """Xoá sạch bộ đệm. Trả về số phần tử đã xoá."""
    with _LOCK:
        n = len(_BUFFER)
        _BUFFER.clear()
        return n

def set_buffer_max(n: int) -> int:
    """
    Đổi giới hạn bộ đệm. Trả về buffer_len sau khi áp dụng.
    Nếu đang vượt, sẽ trim ngay.
    """
    global _BUFFER_MAX
    n = max(1, int(n))
    with _LOCK:
        _BUFFER_MAX = n
        if len(_BUFFER) > _BUFFER_MAX:
            del _BUFFER[0 : len(_BUFFER) - _BUFFER_MAX]
        return len(_BUFFER)

# ---------------- Flush API ----------------
def flush_to_disk(path: Optional[str] = None) -> int:
    """
    Flush toàn bộ bộ đệm RAM xuống file JSON dạng list (append).
    - Nếu file đang có list: nối thêm vào cuối.
    - Nếu file hỏng/không phải list: ghi đè list mới.
    Trả về tổng số bản ghi trong file sau khi flush.
    """
    if path is None:
        path = _LOG_PATH

    with _LOCK:
        if not _BUFFER:
            # Không cần đọc & ghi file nếu buffer trống
            existing = _load_json(path, default=[])
            if isinstance(existing, list):
                return len(existing)  # không đổi
        snapshot = list(_BUFFER)
        _BUFFER.clear()

    existing = _load_json(path, default=[])
    if not isinstance(existing, list):
        existing = []
    existing.extend(snapshot)
    _save_json(path, existing)
    return len(existing)

def flush_if_inactive(force: bool = False) -> Optional[int]:
    """
    Nếu buffer KHÔNG rỗng và đã quá _INACTIVITY_FLUSH_SECS kể từ lần append gần nhất,
    thì flush xuống đĩa. Trả về tổng số bản ghi trong file sau flush, hoặc None nếu
    không flush.
    - force=True: ép flush dù chưa đủ thời gian (nếu buffer không rỗng).
    """
    if force:
        if buffer_len() > 0:
            return flush_to_disk()
        return None

    # Không flush nếu không có gì để ghi
    if buffer_len() == 0:
        return None

    # Nếu chưa từng append, bỏ qua
    if _LAST_APPEND_MONO is None:
        return None

    elapsed = time.monotonic() - _LAST_APPEND_MONO
    if elapsed >= _INACTIVITY_FLUSH_SECS:
        return flush_to_disk()
    return None

# ---------------- Auto-flusher Thread ----------------
def _flusher_loop() -> None:
    try:
        while not _STOP_EVENT.wait(timeout=_CHECK_INTERVAL_SECS):
            try:
                flush_if_inactive(force=False)
            except Exception:
                # Không để thread chết vì lỗi flush; bỏ qua để lần sau thử lại
                pass
    finally:
        # best-effort flush khi dừng (nếu còn trong buffer)
        try:
            flush_if_inactive(force=True)
        except Exception:
            pass

def start_auto_flusher(
    inactivity_secs: Optional[int] = None,
    check_interval_secs: Optional[int] = None,
) -> bool:
    """
    Khởi động thread auto-flush (daemon). Trả True nếu đã start hoặc đang chạy.
    Gọi nhiều lần sẽ chỉ cập nhật tham số nếu thread đã chạy.
    """
    global _AUTO_THREAD, _INACTIVITY_FLUSH_SECS, _CHECK_INTERVAL_SECS

    if inactivity_secs is not None:
        _INACTIVITY_FLUSH_SECS = max(1, int(inactivity_secs))
    if check_interval_secs is not None:
        _CHECK_INTERVAL_SECS = max(1, int(check_interval_secs))

    # Nếu đã có thread sống → chỉ cập nhật tham số
    if _AUTO_THREAD and _AUTO_THREAD.is_alive():
        return True

    # Reset stop event & spawn thread
    _STOP_EVENT.clear()
    _AUTO_THREAD = threading.Thread(target=_flusher_loop, name="devlog-auto-flush", daemon=True)
    _AUTO_THREAD.start()
    return True

def stop_auto_flusher() -> None:
    """
    Yêu cầu dừng thread auto-flush và chờ kết thúc (nếu có).
    """
    global _AUTO_THREAD
    if _AUTO_THREAD and _AUTO_THREAD.is_alive():
        _STOP_EVENT.set()
        try:
            _AUTO_THREAD.join(timeout=_CHECK_INTERVAL_SECS + 1)
        except Exception:
            pass
    _AUTO_THREAD = None

# ---------------- Module init (đảm bảo có cấu hình mặc định) ----------------
# Cho phép dùng ngay mà không cần gọi configure()
configure(
    data_dir=_DEFAULT_DATA_DIR,
    log_filename=_DEFAULT_LOG_FILENAME,
    buffer_max=_DEFAULT_BUFFER_MAX,
)

# Không auto-start thread tại import để kiểm soát rõ ràng từ server.py

if __name__ == "__main__":
    # Smoke test đơn giản (chạy độc lập)
    print("[devlog] status(before) =", status())
    start_auto_flusher(inactivity_secs=5, check_interval_secs=1)
    append({"msg": "hello", "items": {"a", "b"}})
    append({"user_email": "u@example.com", "event_id": "e1"})
    print("[devlog] len =", buffer_len())
    print("[devlog] preview =", preview(2))
    print("[devlog] waiting 6s to trigger auto-flush...")
    time.sleep(6.5)
    print("[devlog] status(after) =", status())
    stop_auto_flusher()
