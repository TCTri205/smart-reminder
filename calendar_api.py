# smart-reminder/calendar_api.py
"""
Google Calendar adapter (read-only) cho Smart Reminder.

Yêu cầu:
- data/credentials.json: OAuth Desktop App JSON lấy từ Google Cloud.
- Token theo user: data/token_<localpart>.json (tự tạo lần đầu đăng nhập).
- Scope: Calendar Readonly.

API chính:
    get_upcoming_events(user_email: str, hours_ahead: float, data_dir="data") -> list[dict]

Đặc tả đầu ra (EventDict):
{
  "id": "google_event_id",
  "title": "summary or ''",
  "description": "description or ''",
  "location": "location or ''",
  "htmlLink": "https://...",
  "start": {"dateTime": "<ISO local tz>"},
  "end":   {"dateTime": "<ISO local tz>"}
}

Ghi chú:
- All-day: nếu Google trả {"date": "YYYY-MM-DD"} → map thành
    start=YYYY-MM-DDT00:00:00+07:00
    end  =YYYY-MM-DDT23:59:00+07:00
- Sort theo start tăng dần; chỉ lấy events nằm trong (now, now+hours].
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timedelta

# Google API
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow

# Dùng lại tiện ích thời gian từ logic.py để đồng nhất
from logic import LOCAL_TZ, now_local, parse_dt, within_window

# ----------------- Cấu hình / hằng số -----------------
DEFAULT_DATA_DIR = os.environ.get("DATA_DIR", "data")
CREDENTIALS_FILE = "credentials.json"
# Cho phép override bằng env CALENDAR_SCOPES (phân tách dấu phẩy), mặc định read-only
SCOPES = [
    s.strip()
    for s in os.environ.get(
        "CALENDAR_SCOPES",
        "https://www.googleapis.com/auth/calendar.readonly",
    ).split(",")
    if s.strip()
]

# ----------------- Helpers -----------------
def _localpart(email: str) -> str:
    email = (email or "").strip()
    if "@" in email:
        lp = email.split("@", 1)[0]
    else:
        lp = email or "user"
    # làm sạch ký tự lạ để dùng làm tên file
    return "".join(ch for ch in lp if ch.isalnum() or ch in ("-", "_")).strip() or "user"

def _token_path_for(user_email: str, data_dir: str) -> str:
    return os.path.join(data_dir, f"token_{_localpart(user_email)}.json")

def _credentials_path(data_dir: str) -> str:
    return os.path.join(data_dir, CREDENTIALS_FILE)

def _load_credentials(user_email: str, data_dir: str) -> Optional[Credentials]:
    token_path = _token_path_for(user_email, data_dir)
    if not os.path.isfile(token_path):
        return None
    try:
        return Credentials.from_authorized_user_file(token_path, SCOPES)
    except Exception:
        return None

def _save_credentials(creds: Credentials, user_email: str, data_dir: str) -> None:
    token_path = _token_path_for(user_email, data_dir)
    Path(token_path).parent.mkdir(parents=True, exist_ok=True)
    with open(token_path, "w", encoding="utf-8") as f:
        f.write(creds.to_json())

def _ensure_credentials(user_email: str, data_dir: str) -> Optional[Credentials]:
    """
    Lấy/refresh credentials; nếu chưa có, mở trình duyệt local để đăng nhập.
    Trả về None nếu thiếu credentials.json hoặc người dùng huỷ đăng nhập.
    """
    creds = _load_credentials(user_email, data_dir)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            _save_credentials(creds, user_email, data_dir)
            return creds
        except Exception:
            pass  # sẽ thử flow đăng nhập lại ở dưới

    creds_file = _credentials_path(data_dir)
    if not os.path.isfile(creds_file):
        # Không có credentials.json → không thể đăng nhập
        return None

    # Lần đầu: mở trình duyệt để đăng nhập (port=0 tự chọn)
    flow = InstalledAppFlow.from_client_secrets_file(creds_file, SCOPES)
    creds = flow.run_local_server(port=0)
    _save_credentials(creds, user_email, data_dir)
    return creds

def _normalize_all_day(date_str: str) -> Tuple[datetime, datetime]:
    """
    Map all-day (YYYY-MM-DD) về 00:00 → 23:59 (cùng ngày) theo LOCAL_TZ.
    """
    dt0 = parse_dt(date_str)  # parse_dt sẽ tạo local midnight nếu chỉ có YYYY-MM-DD
    if dt0 is None:
        # fallback: today local
        dtn = now_local()
        dt0 = datetime(dtn.year, dtn.month, dtn.day, 0, 0, 0, tzinfo=LOCAL_TZ)
    start = dt0
    end = datetime(dt0.year, dt0.month, dt0.day, 23, 59, 0, tzinfo=LOCAL_TZ)
    return start, end

def _normalize_event(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Chuẩn hoá 1 event của Google thành EventDict nội bộ (mọi thời gian ở LOCAL_TZ).
    """
    # Lấy start/end (ưu tiên dateTime; nếu chỉ có date → all-day)
    start_raw = (raw.get("start") or {})
    end_raw = (raw.get("end") or {})

    start_dt: Optional[datetime] = None
    end_dt: Optional[datetime] = None

    if "dateTime" in start_raw or "date" in start_raw:
        if "dateTime" in start_raw:
            start_dt = parse_dt(start_raw.get("dateTime"))
        elif "date" in start_raw:
            s, _ = _normalize_all_day(start_raw.get("date"))
            start_dt = s

    if "dateTime" in end_raw or "date" in end_raw:
        if "dateTime" in end_raw:
            end_dt = parse_dt(end_raw.get("dateTime"))
        elif "date" in end_raw:
            _, e = _normalize_all_day(end_raw.get("date"))
            end_dt = e

    if not start_dt:
        return None
    if not end_dt:
        end_dt = start_dt

    # Đảm bảo tz-aware & về LOCAL_TZ nếu cần
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=LOCAL_TZ)
    if end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=LOCAL_TZ)

    # Chuẩn hoá output
    ev = {
        "id": raw.get("id"),
        "title": raw.get("summary", "") or "",
        "description": raw.get("description", "") or "",
        "location": raw.get("location", "") or "",
        "htmlLink": raw.get("htmlLink", "") or "",
        "start": {"dateTime": start_dt.astimezone(LOCAL_TZ).isoformat()},
        "end": {"dateTime": end_dt.astimezone(LOCAL_TZ).isoformat()},
        # Giữ lại gốc nếu cần debug thêm
        "_raw": None,  # có thể gán raw nếu muốn; để None tránh trả payload quá nặng
    }
    return ev

# ----------------- Hàm chính -----------------
def get_upcoming_events(user_email: str, hours_ahead: float, data_dir: str = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    """
    Lấy các sự kiện sắp tới trong (now, now+hours_ahead] từ Calendar 'primary' của user.
    - Lần đầu sẽ mở trình duyệt local để đăng nhập (token lưu tại data/token_<localpart>.json).
    - Trả về list EventDict đã chuẩn hoá TZ VN & sort theo start tăng dần.
    """
    creds = _ensure_credentials(user_email, data_dir)
    if not creds:
        # Thiếu credentials.json hoặc user huỷ → trả rỗng để hệ thống fallback
        return []

    try:
        service = build("calendar", "v3", credentials=creds)
    except Exception:
        return []

    now = now_local()
    tmin = now.isoformat()
    tmax = (now + timedelta(hours=float(hours_ahead))).isoformat()

    events_out: List[Dict[str, Any]] = []

    try:
        page_token: Optional[str] = None
        while True:
            resp = (
                service.events()
                .list(
                    calendarId="primary",
                    singleEvents=True,            # expand recurring
                    orderBy="startTime",          # order server-side
                    timeMin=tmin,
                    timeMax=tmax,
                    pageToken=page_token,
                    maxResults=100,
                )
                .execute()
            )
            for item in resp.get("items", []):
                norm = _normalize_event(item)
                if not norm:
                    continue
                # Lọc theo within_window lần nữa (phòng khi API trả khác TZ)
                start_dt = parse_dt(norm["start"].get("dateTime"))
                if not start_dt:
                    continue
                if within_window(start_dt, now, hours_ahead):
                    events_out.append(norm)

            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    except HttpError:
        # Quyền hạn/HTTP lỗi → trả rỗng cho an toàn
        return []
    except Exception:
        return []

    # Sort theo start (an toàn)
    def _start_key(ev: Dict[str, Any]) -> datetime:
        dt = parse_dt((ev.get("start") or {}).get("dateTime"))
        return dt or now  # nếu lỗi parse thì đẩy về sau

    events_out.sort(key=_start_key)
    return events_out


# ----------------- Smoke test -----------------
if __name__ == "__main__":
    # Ví dụ chạy nhanh: thay email bên dưới bằng email trong data/users.json
    email = "phuc@example.com"
    hours = 2
    events = get_upcoming_events(email, hours, data_dir=DEFAULT_DATA_DIR)
    print(f"Found {len(events)} upcoming event(s) in next {hours}h for {email}:")
    for ev in events:
        print("-", ev["start"]["dateTime"], "|", ev["title"])
