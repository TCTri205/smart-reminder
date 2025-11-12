# smart-reminder/logic.py
"""
Core logic utilities for Smart Reminder.

Nhiệm vụ (B1):
- IO JSON + log.
- Thời gian/TZ (Asia/Ho_Chi_Minh, fail-safe nếu thiếu ZoneInfo).
- Parse nhãn [#Label] từ title; parse "Vật dụng:" (hoặc tương đương) trong description.
- Gộp items (unique, giữ thứ tự).
- Chọn sự kiện sắp tới nhất trong HOURS_LOOKAHEAD.

Hàm public:
- IO:
  load_json(path, default=None)
  save_json(path, data)
  append_log(record, path="data/reminders_log.json")

- Time:
  now_local()
  parse_dt(s) -> aware datetime
  within_window(start, now, hours) -> bool

- User:
  get_user_by_face_id(face_id, users) -> dict|None
  get_user_by_email(email, users) -> dict|None
  get_user_by_id(uid, users) -> dict|None

- Parse:
  extract_label_from_title(title) -> str|None
  extract_items_from_description(desc) -> list[str]
  default_items_for(user_id, label, labels_cfg) -> list[str]
  merge_items(*lists) -> list[str]

- Event:
  pick_next_event(events, now) -> dict|None
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from datetime import datetime, timedelta, timezone

# --- TZ handling (fail-safe for environments without zoneinfo) ---
try:
    from zoneinfo import ZoneInfo  # py>=3.9
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore

# ---------- Environment / defaults ----------
ENV = os.environ
DEFAULT_DATA_DIR = ENV.get("DATA_DIR", "data")
DEFAULT_LOG_PATH = os.path.join(DEFAULT_DATA_DIR, "reminders_log.json")
TZ_NAME = ENV.get("TZ", "Asia/Ho_Chi_Minh")

def _get_tz():
    """Return tzinfo for configured TZ, fallback to UTC+7 when zoneinfo not available."""
    if ZoneInfo is not None:
        try:
            return ZoneInfo(TZ_NAME)
        except Exception:
            pass
    # Fallback UTC+7 (Asia/Ho_Chi_Minh)
    return timezone(timedelta(hours=7))

LOCAL_TZ = _get_tz()

def _ensure_dir(path: Union[str, Path]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

# ---------- IO JSON ----------
def load_json(path: Union[str, Path], default: Any = None) -> Any:
    """
    Load JSON from path.
    - If file not found or invalid JSON: return `default`.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def save_json(path: Union[str, Path], data: Any) -> None:
    """Save JSON to path (atomic-ish)."""
    _ensure_dir(path)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def append_log(record: Dict[str, Any], path: Union[str, Path] = DEFAULT_LOG_PATH) -> None:
    """
    Append one log record into reminders_log.json.
    Auto-add 'ts' (ISO) if missing.
    """
    logs = load_json(path, default=[])
    if not isinstance(logs, list):
        logs = []
    if "ts" not in record:
        record["ts"] = now_local().isoformat()
    logs.append(record)
    save_json(path, logs)

# ---------- Time helpers ----------
def now_local() -> datetime:
    """Current time with configured timezone."""
    return datetime.now(LOCAL_TZ)

def _coerce_dt(value: Any) -> Optional[datetime]:
    """Coerce calendar API datetime variant to aware datetime in LOCAL_TZ when naive."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=LOCAL_TZ)
    if isinstance(value, str):
        s = value.strip()
        # Normalize 'Z' to +00:00 for fromisoformat
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        # Try ISO parse
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=LOCAL_TZ)
            return dt
        except Exception:
            # Try bare date "YYYY-MM-DD" -> treat as local midnight
            m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
            if m:
                y, mth, d = map(int, m.groups())
                return datetime(y, mth, d, 0, 0, 0, tzinfo=LOCAL_TZ)
            return None
    # Unknown type -> ignore
    return None

def parse_dt(s: Any) -> Optional[datetime]:
    """Public wrapper for coercing to aware datetime (LOCAL_TZ for naive)."""
    return _coerce_dt(s)

def within_window(start: datetime, now: datetime, hours: Union[int, float]) -> bool:
    """True if start is in (now, now + hours]."""
    if start.tzinfo is None:
        start = start.replace(tzinfo=LOCAL_TZ)
    if now.tzinfo is None:
        now = now.replace(tzinfo=LOCAL_TZ)
    return (start > now) and (start <= now + timedelta(hours=float(hours)))

# ---------- User helpers ----------
def _iter_dicts(seq: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(seq, list):
        for x in seq:
            if isinstance(x, dict):
                yield x

def get_user_by_face_id(face_id: str, users: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    face_id = (face_id or "").strip()
    for u in _iter_dicts(users):
        if str(u.get("face_id", "")).strip() == face_id:
            return u
    return None

def get_user_by_email(email: str, users: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    email = (email or "").strip().lower()
    for u in _iter_dicts(users):
        if str(u.get("email", "")).strip().lower() == email:
            return u
    return None

def get_user_by_id(uid: Union[int, str], users: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for u in _iter_dicts(users):
        if str(u.get("id")) == str(uid):
            return u
    return None

# ---------- Text normalization ----------
def _strip_accents(s: str) -> str:
    # Remove diacritics for accent-insensitive matching
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))

def _norm_text(s: str) -> str:
    return " ".join(_strip_accents(s or "").lower().split())

def _clean_item(s: str) -> str:
    # Trim common bullets / punctuation
    s = s.strip()
    s = re.sub(r"^[\-\–\—•\*]+\s*", "", s)       # leading bullets
    s = re.sub(r"[\s,;·]+$", "", s)              # trailing separators
    return s.strip()

# ---------- Parse label & items ----------
_LABEL_RE = re.compile(r"\[\s*#\s*([^\]]+?)\s*\]")

def extract_label_from_title(title: Optional[str]) -> Optional[str]:
    """
    Tìm nhãn trong title theo cú pháp: "[#Label]"
    - Trả về chuỗi label đã strip hoặc None nếu không tìm thấy.
    """
    if not title:
        return None
    m = _LABEL_RE.search(title)
    if not m:
        return None
    label = m.group(1).strip()
    return label or None

# Accepted keywords for "items" (accent-insensitive)
_ITEM_KEYS = [
    "vat dung", "vật dụng", "do vat", "đồ vật", "do dung", "đồ dùng", "items", "item"
]

def _find_items_segment(desc: str) -> Optional[str]:
    """
    Tìm đoạn text sau "Vật dụng:" (hoặc tương đương), trả về toàn bộ phần sau đó.
    - So khớp không phân biệt dấu/hoa-thường.
    """
    if not desc:
        return None
    desc = desc.strip()
    desc_norm = _norm_text(desc)
    # Map index between norm and original by searching each keyword with ':'
    for key in _ITEM_KEYS:
        k = key + ":"
        idx = desc_norm.find(k)
        if idx != -1:
            # Recover approximate original index: rebuild normalized up to idx to count chars.
            # Simple approach: search case-insensitive on original as well.
            # Try multiple casings for robustness.
            patterns = [
                rf"{re.escape(key)}\s*:",
                rf"{re.escape(_strip_accents(key))}\s*:",
            ]
            for pat in patterns:
                m = re.search(pat, _strip_accents(desc), flags=re.IGNORECASE)
                if m:
                    # Determine start position after colon in the original text
                    after = m.end()
                    return desc[after:].strip()
            # Fallback: split on ':' first occurrence after keyword in normalized
            try:
                colon_pos = desc.lower().find(":")
                if colon_pos != -1:
                    return desc[colon_pos + 1 :].strip()
            except Exception:
                pass
    return None

def extract_items_from_description(desc: Optional[str]) -> List[str]:
    """
    Parse danh sách vật dụng từ description.
    Hỗ trợ các cách viết:
      - "Vật dụng: A, B, C"
      - "Vật dụng:\n- A\n- B\n- C"
      - "Items: A; B; C"
    Trả về list unique (giữ thứ tự), đã làm sạch bullet/punctuation.
    """
    if not desc:
        return []
    seg = _find_items_segment(desc)
    if not seg:
        return []

    # Tách theo dòng trước, sau đó tách tiếp theo dấu phẩy/chấm phẩy
    raw_items: List[str] = []
    for line in seg.splitlines() if "\n" in seg else [seg]:
        line = line.strip()
        if not line:
            continue
        # Nếu là bullet, loại bullet và dùng cả dòng như một item chunk (sau đó còn tách theo comma)
        # Cho phép " - A, B", "• A", "* A"
        line = re.sub(r"^[\-\–\—•\*]+\s*", "", line)
        # Một số người liệt kê nhiều item một dòng ngăn bởi , ; ·
        parts = re.split(r"[;,·]", line)
        for p in parts:
            p = _clean_item(p)
            if p:
                raw_items.append(p)

    # Unique by normalized text, giữ nguyên bản đầu tiên
    seen = set()
    uniq: List[str] = []
    for it in raw_items:
        key = _norm_text(it)
        if not key or key in seen:
            continue
        seen.add(key)
        uniq.append(it)
    return uniq

def default_items_for(user_id: Union[int, str], label: Optional[str], labels_cfg: Sequence[Dict[str, Any]]) -> List[str]:
    """
    Lấy default_items theo (user_id, label). So khớp label accent-insensitive.
    Nếu không có label hoặc không khớp, trả [].
    Nếu nhiều cấu hình cùng label, merge (unique, theo thứ tự xuất hiện).
    """
    if not label:
        return []
    want = _norm_text(label)
    out: List[str] = []
    seen = set()
    for row in _iter_dicts(labels_cfg):
        if str(row.get("user_id")) != str(user_id):
            continue
        lab = _norm_text(str(row.get("label", "")))
        if lab != want:
            continue
        items = row.get("default_items") or []
        if isinstance(items, list):
            for it in items:
                if not isinstance(it, str):
                    continue
                key = _norm_text(it)
                if not key or key in seen:
                    continue
                seen.add(key)
                out.append(it.strip())
    return out

def merge_items(*lists: Sequence[str]) -> List[str]:
    """Gộp nhiều danh sách item, unique theo accent-insensitive, giữ thứ tự xuất hiện đầu tiên."""
    result: List[str] = []
    seen = set()
    for seq in lists:
        for it in seq or []:
            if not isinstance(it, str):
                continue
            key = _norm_text(it)
            if not key or key in seen:
                continue
            seen.add(key)
            result.append(it.strip())
    return result

# ---------- Event helpers ----------
def _event_start(event: Dict[str, Any]) -> Optional[datetime]:
    """
    Trả về datetime bắt đầu của event từ các biến thể:
      - event["start"] là str hoặc datetime
      - event["start"] là dict {"dateTime": "..."} hoặc {"date": "YYYY-MM-DD"}
    """
    s = event.get("start")
    if isinstance(s, dict):
        return parse_dt(s.get("dateTime") or s.get("date"))
    return parse_dt(s)

def _event_end(event: Dict[str, Any]) -> Optional[datetime]:
    e = event.get("end")
    if isinstance(e, dict):
        return parse_dt(e.get("dateTime") or e.get("date"))
    return parse_dt(e)

def _hours_lookahead() -> float:
    try:
        return float(ENV.get("HOURS_LOOKAHEAD", "2"))
    except Exception:
        return 2.0

def pick_next_event(events: Sequence[Dict[str, Any]], now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """
    Chọn sự kiện gần nhất sắp diễn ra trong khoảng HOURS_LOOKAHEAD.
    - Bỏ qua event thiếu 'start' hợp lệ.
    - Nếu nhiều sự kiện: chọn start nhỏ nhất > now; tie-break theo end sớm hơn.
    - now: nếu None dùng now_local().
    """
    if now is None:
        now = now_local()
    hours = _hours_lookahead()

    candidates: List[Tuple[datetime, datetime, Dict[str, Any]]] = []
    for ev in _iter_dicts(events):
        st = _event_start(ev)
        if not st:
            continue
        if not within_window(st, now, hours):
            continue
        en = _event_end(ev) or st
        # Ensure tz-aware
        if st.tzinfo is None:
            st = st.replace(tzinfo=LOCAL_TZ)
        if en.tzinfo is None:
            en = en.replace(tzinfo=LOCAL_TZ)
        candidates.append((st, en, ev))

    if not candidates:
        return None

    candidates.sort(key=lambda t: (t[0], t[1]))
    return candidates[0][2]

# ---------- (Optional) Simple self-check when run directly ----------
if __name__ == "__main__":
    # Quick smoke test for parsing & selection
    sample_users = [
        {"id": 2, "name": "Phúc", "email": "phuc@example.com", "face_id": "phuc", "role": "member"},
        {"id": 3, "name": "Linh", "email": "linh@example.com", "face_id": "linh", "role": "member"},
    ]
    sample_labels = [
        {"id": 1, "user_id": 2, "label": "Di hoc", "default_items": ["Ba lô", "Sách", "Bút"]},
        {"id": 2, "user_id": 3, "label": "Di lam", "default_items": ["Thẻ nhân viên", "Laptop", "Sạc"]},
    ]

    _now = now_local()
    events = [
        {
            "id": "A",
            "title": "Họp sprint [#Di lam]",
            "description": "Vật dụng: Laptop, Sạc; Thẻ nhân viên\n- Chuẩn bị báo cáo",
            "start": (_now + timedelta(minutes=90)).isoformat(),
            "end": (_now + timedelta(minutes=150)).isoformat(),
        },
        {
            "id": "B",
            "title": "Lớp học tối [#Di hoc]",
            "description": "Items: Ba lô, Sách; Bút",
            "start": (_now + timedelta(minutes=30)).isoformat(),
            "end": (_now + timedelta(minutes=120)).isoformat(),
        },
    ]

    ev = pick_next_event(events, _now)
    label = extract_label_from_title(ev.get("title") if ev else None)
    defaults = default_items_for(2, label, sample_labels)
    extras = extract_items_from_description(ev.get("description") if ev else None)
    items = merge_items(defaults, extras)

    print("Picked event:", ev and ev["id"])
    print("Label:", label)
    print("Items:", items)
