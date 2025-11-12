# smart-reminder/notify.py
"""
Thông báo nhắc nhở + TTS (Edge TTS) cho Smart Reminder.

API CHÍNH (dùng cho /run bất đồng bộ):
    compose_text(payload: dict) -> str
    speak(text: str) -> None

Ghi chú tham số TTS:
- rate/volume: chấp nhận dạng phần trăm (+-NN%) hoặc mức ('default','medium'...).
- pitch: KHÔNG chấp nhận %; dùng 'default' | 'x-low|low|medium|high|x-high'
         hoặc giá trị tương đối theo Hz/st, ví dụ '+0Hz', '-2st'.
"""

from __future__ import annotations

import os
import sys
import re
import time
import uuid
import tempfile
import subprocess
import asyncio
import threading
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

from logic import LOCAL_TZ, now_local, parse_dt

# ---------------- Env (Edge TTS) ----------------
ENV = os.environ
_DEF_ENABLE_TTS = ENV.get("ENABLE_TTS", "true").lower() in ("1", "true", "yes", "on")

_EDGE_VOICE = (ENV.get("EDGE_TTS_VOICE", "vi-VN-HoaiMyNeural") or "vi-VN-HoaiMyNeural").strip()
_EDGE_RATE = (ENV.get("EDGE_TTS_RATE", "+0%") or "+0%").strip()
_EDGE_PITCH = (ENV.get("EDGE_TTS_PITCH", "+0%") or "+0%").strip()
_EDGE_VOLUME = (ENV.get("EDGE_TTS_VOLUME", "+0%") or "+0%").strip()
_EDGE_PROXY = (ENV.get("EDGE_TTS_PROXY", "") or "").strip() or None

try:
    import edge_tts  # type: ignore
    _HAS_EDGE_TTS = True
except Exception:
    edge_tts = None  # type: ignore
    _HAS_EDGE_TTS = False


# ---------------- helpers ----------------
def _fmt_time(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LOCAL_TZ)
    dt = dt.astimezone(LOCAL_TZ)
    return dt.strftime("%H:%M, %d/%m/%Y")


def _event_times(event: Dict[str, Any]) -> Tuple[Optional[datetime], Optional[datetime]]:
    if not event:
        return None, None
    s = (event.get("start") or {}).get("dateTime")
    e = (event.get("end") or {}).get("dateTime")
    return parse_dt(s), parse_dt(e)


def _items_to_text(items: List[str]) -> str:
    if not items:
        return "Không có vật dụng cụ thể."
    if len(items) == 1:
        return f"{items[0]}."
    *head, last = items
    return f"{', '.join(head)} và {last}."


# ---------------- public: build_reminder_text ----------------
def build_reminder_text(
    user: Optional[Dict[str, Any]],
    event: Optional[Dict[str, Any]],
    items: Optional[List[str]],
    now: Optional[datetime] = None,
) -> str:
    now = now or now_local()
    name = (user or {}).get("name") or "bạn"
    items = items or []

    if not event:
        return f"Xin chào {name}. Hiện tại bạn không có sự kiện nào sắp diễn ra."

    title = event.get("title") or "sự kiện"
    start_dt, _ = _event_times(event)
    when_str = _fmt_time(start_dt) or "không rõ thời gian"
    items_str = _items_to_text(items)

    text = (
        f"Xin chào {name}. "
        f"Sắp tới bạn có {title} lúc {when_str}. "
        f"Nhớ mang: {items_str}"
    )
    return text


# ---------------- public (mới): compose_text ----------------
def compose_text(payload: Dict[str, Any]) -> str:
    user = payload.get("user")
    event = payload.get("event")
    items = payload.get("items") or []
    hours = payload.get("hours_lookahead")

    text = build_reminder_text(user, event, items, now_local())
    if not event and isinstance(hours, (int, float)):
        text = text.rstrip(".") + f" Trong {int(hours)} giờ tới bạn không có lịch nào."
    return text


# ---------------- validate/sanitize Edge TTS params ----------------
_RATE_LEVELS = {"default", "x-slow", "slow", "medium", "fast", "x-fast"}
_VOL_LEVELS = {"default", "silent", "x-soft", "soft", "medium", "loud", "x-loud"}
_PCT_RE = re.compile(r"^[+-]?\d{1,3}%$")  # cho rate/volume
_PITCH_RE = re.compile(
    r"^(default|x-low|low|medium|high|x-high|[+-]?\d+(\.\d+)?(hz|st))$",
    re.IGNORECASE,
)

def _valid_rate(s: str) -> bool:
    s = (s or "").strip().lower()
    return s in _RATE_LEVELS or bool(_PCT_RE.match(s))

def _valid_volume(s: str) -> bool:
    s = (s or "").strip().lower()
    return s in _VOL_LEVELS or bool(_PCT_RE.match(s))

def _valid_pitch(s: str) -> bool:
    s = (s or "").strip()
    return bool(_PITCH_RE.match(s))

def _edge_kwargs() -> Dict[str, Any]:
    """
    Trả kwargs an toàn cho edge_tts.Communicate().
    - Luôn có voice
    - rate/volume hợp lệ; nếu không → '+0%'
    - pitch: chỉ truyền khi hợp lệ; nếu không → bỏ (dùng mặc định)
    """
    kw: Dict[str, Any] = {"voice": _EDGE_VOICE}
    if _valid_rate(_EDGE_RATE):
        kw["rate"] = _EDGE_RATE
    else:
        kw["rate"] = "+0%"
    if _valid_volume(_EDGE_VOLUME):
        kw["volume"] = _EDGE_VOLUME
    else:
        kw["volume"] = "+0%"
    if _EDGE_PITCH and _valid_pitch(_EDGE_PITCH):
        kw["pitch"] = _EDGE_PITCH
    if _EDGE_PROXY:
        kw["proxy"] = _EDGE_PROXY
    return kw


# ---------------- Edge TTS synth helpers ----------------
async def _edge_tts_save_mp3(text: str, path_mp3: str) -> None:
    tts = edge_tts.Communicate(text, **_edge_kwargs())
    await tts.save(path_mp3)


def _ensure_async_run(coro) -> None:
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            new_loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(new_loop)
                new_loop.run_until_complete(coro)
            finally:
                new_loop.close()
                asyncio.set_event_loop(loop)
        else:
            loop.run_until_complete(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(coro)
        finally:
            loop.close()
            try:
                asyncio.set_event_loop(None)
            except Exception:
                pass


# ---------------- xóa file an toàn ----------------
def _safe_unlink(p: str) -> None:
    try:
        if p and os.path.exists(p):
            os.remove(p)
            try:
                print(f"[notify] deleted tmp: {p}")
            except Exception:
                pass
    except Exception:
        # Nuốt lỗi xóa để không ảnh hưởng luồng chính
        pass

def _schedule_delete_after(path: str, seconds: int = 300) -> None:
    """Đặt hẹn giờ xóa file (dùng cho các fallback không biết lúc nào phát xong)."""
    try:
        abs_path = os.path.abspath(path)
        t = threading.Timer(seconds, _safe_unlink, args=[abs_path])
        t.daemon = True
        t.start()
    except Exception:
        pass


# ---------------- Windows WMP COM playback ----------------
_WMP_GUARDS: Dict[str, Dict[str, Any]] = {}  # rid -> {"thread": Thread, "path": str}

def _play_via_wmp_async(path: str) -> bool:
    """
    Phát MP3 bằng Windows Media Player COM trong thread riêng.
    Khi phát xong: xóa file tạm NGAY (Cách 1).
    """
    if not sys.platform.startswith("win"):
        return False
    try:
        import pythoncom  # type: ignore
        import win32com.client  # type: ignore
    except Exception:
        return False

    rid = f"{uuid.uuid4()}"
    abs_path = os.path.abspath(path)

    def _worker():
        try:
            pythoncom.CoInitialize()
        except Exception:
            return
        try:
            wmp = None
            for progid in ("WMPlayer.OCX.7", "WMPlayer.OCX"):
                try:
                    wmp = win32com.client.Dispatch(progid)
                    break
                except Exception:
                    wmp = None
            if wmp is None:
                return
            try:
                try:
                    wmp.settings.mute = False
                    wmp.settings.volume = 90
                except Exception:
                    pass

                media = None
                try:
                    media = wmp.newMedia(abs_path)
                except Exception:
                    media = None
                if media is not None:
                    pl = wmp.newPlaylist(f"smartreminder_{rid}", "")
                    pl.appendItem(media)
                    wmp.currentPlaylist = pl
                else:
                    wmp.URL = abs_path

                wmp.controls.play()

                # đợi bắt đầu phát
                t0 = time.time()
                while True:
                    state = int(getattr(wmp, "playState", 0))
                    if state in (3, 10):  # Playing/Ready
                        break
                    pythoncom.PumpWaitingMessages()
                    time.sleep(0.05)
                    if time.time() - t0 > 5.0:
                        break

                # đợi phát xong
                t0 = time.time()
                while True:
                    state = int(getattr(wmp, "playState", 0))
                    if state == 1:  # Stopped
                        break
                    pythoncom.PumpWaitingMessages()
                    time.sleep(0.1)
                    if time.time() - t0 > 600.0:
                        break
            finally:
                try:
                    wmp.close()
                except Exception:
                    pass
                # XÓA FILE TẠM NGAY SAU KHI PHÁT XONG
                _safe_unlink(abs_path)
        except Exception:
            # Nuốt lỗi playback/xóa
            pass
        finally:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass
            _WMP_GUARDS.pop(rid, None)

    th = threading.Thread(target=_worker, name=f"WMPPlay-{rid}", daemon=True)
    th.start()
    _WMP_GUARDS[rid] = {"thread": th, "path": abs_path}
    return True


# ---------------- non-blocking playback (cross-platform) ----------------
def _play_file_nonblocking(path: str) -> None:
    """
    - Windows: ưu tiên WMP COM (xóa NGAY sau phát). Nếu fallback → hẹn xóa sau 300s.
    - macOS/Linux: phát qua afplay/mpg123/ffplay → hẹn xóa sau 300s.
    """
    try:
        if sys.platform.startswith("win"):
            if _play_via_wmp_async(path):
                try:
                    print("[notify] playing via Windows Media Player COM")
                except Exception:
                    pass
                return

            # Fallback 1: os.startfile (không biết khi nào dừng) → hẹn xóa
            try:
                abs_path = os.path.abspath(path)
                os.startfile(abs_path)  # type: ignore[attr-defined]
                _schedule_delete_after(abs_path, 300)
                try:
                    print("[notify] playing via os.startfile (scheduled delete in 300s)")
                except Exception:
                    pass
                return
            except Exception:
                # Fallback 2: cmd start → hẹn xóa
                abs_path = os.path.abspath(path)
                quoted = f'"{abs_path}"'
                subprocess.Popen(
                    ['cmd', '/c', 'start', '', quoted],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                )
                _schedule_delete_after(abs_path, 300)
                try:
                    print("[notify] playing via cmd start (scheduled delete in 300s)")
                except Exception:
                    pass
                return

        elif sys.platform == "darwin":
            abs_path = os.path.abspath(path)
            subprocess.Popen(['afplay', abs_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _schedule_delete_after(abs_path, 300)
            try:
                print("[notify] playing via afplay (scheduled delete in 300s)")
            except Exception:
                pass

        else:
            abs_path = os.path.abspath(path)
            try:
                subprocess.Popen(['mpg123', '-q', abs_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                _schedule_delete_after(abs_path, 300)
                try:
                    print("[notify] playing via mpg123 (scheduled delete in 300s)")
                except Exception:
                    pass
            except Exception:
                try:
                    subprocess.Popen(
                        ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'quiet', abs_path],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    _schedule_delete_after(abs_path, 300)
                    try:
                        print("[notify] playing via ffplay (scheduled delete in 300s)")
                    except Exception:
                        pass
                except Exception:
                    pass
    except Exception:
        # Không để lỗi playback làm vỡ luồng server
        pass


# ---------------- public: speak ----------------
def speak(text: str) -> None:
    ts = now_local().strftime("%Y-%m-%d %H:%M:%S")
    try:
        print(f"[{ts}] [notify] {text}")
    except Exception:
        pass

    if not text:
        return

    if not _HAS_EDGE_TTS:
        try:
            print("[notify] edge-tts not available. Install 'edge-tts' to enable Vietnamese neural voices.")
        except Exception:
            pass
        return

    tmp_dir = tempfile.gettempdir()
    fname = f"smartreminder_tts_{int(time.time()*1000)}.mp3"
    out_path = os.path.join(tmp_dir, fname)

    try:
        _ensure_async_run(_edge_tts_save_mp3(text, out_path))
    except Exception as e:
        try:
            print(f"[notify] edge-tts synthesis failed: {type(e).__name__}: {e}")
        except Exception:
            pass
        return

    try:
        size = os.path.getsize(out_path) if os.path.exists(out_path) else -1
        print(f"[notify] synth to: {out_path} size={size}")
        if size <= 0:
            print("[notify] synthesized file is empty or missing → skip playback")
            _safe_unlink(out_path)
            return
    except Exception:
        pass

    _play_file_nonblocking(out_path)


# ---------------- tương thích cũ ----------------
def say_or_print(text: str, enable_tts: bool = True) -> None:
    if enable_tts:
        speak(text)
    else:
        ts = now_local().strftime("%Y-%m-%d %H:%M:%S")
        try:
            print(f"[{ts}] [notify] {text}")
        except Exception:
            pass


def notify(payload: Dict[str, Any], enable_tts: Optional[bool] = None) -> str:
    if enable_tts is None:
        enable_tts = _DEF_ENABLE_TTS
    text = compose_text(payload)
    if enable_tts:
        speak(text)
    else:
        ts = now_local().strftime("%Y-%m-%d %H:%M:%S")
        try:
            print(f"[{ts}] [notify] {text}")
        except Exception:
            pass
    return text


# ---------------- smoke test ----------------
if __name__ == "__main__":
    demo_user = {"id": 2, "name": "Phúc", "email": "phuc@example.com", "role": "member"}
    now = now_local().replace(second=0, microsecond=0)
    demo_event = {
        "id": "evt123",
        "title": "Họp sprint [#Đi làm]",
        "description": "Vật dụng: Laptop, Sạc; Thẻ nhân viên",
        "start": {"dateTime": now.isoformat()},
        "end": {"dateTime": (now.replace(minute=(now.minute + 30) % 60)).isoformat()},
    }
    demo_items = ["Laptop", "Sạc", "Thẻ nhân viên"]

    print("== Case 1: compose_text (có sự kiện) ==")
    payload = {"user": demo_user, "event": demo_event, "items": demo_items, "hours_lookahead": 2}
    txt = compose_text(payload)
    print("TEXT:", txt)

    print("== Case 2: compose_text (không có sự kiện, có hours) ==")
    payload2 = {"user": demo_user, "event": None, "items": [], "hours_lookahead": 2}
    txt2 = compose_text(payload2)
    print("TEXT:", txt2)

    print("== speak (Edge TTS, phát & tự xóa file tạm) ==")
    speak(txt2)
