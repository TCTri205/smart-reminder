# smart-reminder/main.py
"""
Smart Reminder - CLI Runner (B9)

Chức năng:
- Chạy pipeline giống /run nhưng qua CLI: nhận diện (camera nếu không nhập face_id),
  lấy sự kiện Google trong khung giờ, trích nhãn & vật dụng, nói (TTS) và ghi log.

Cách dùng:
    python main.py --face-id phuc --use-google --hours 2 --enable-tts
    python main.py --hours 3 --no-use-google --enable-tts
    python main.py --face-id linh --hours 1.5 --no-enable-tts

Tham số:
- --face-id:    Chuỗi face_id; nếu bỏ trống → dùng camera để nhận diện.
- --use-google: Bật/tắt lấy lịch Google Calendar (mặc định theo .env hoặc true).
- --hours:      Số giờ lookahead (float), mặc định theo .env hoặc 2.
- --enable-tts: Bật/tắt phát giọng nói (mặc định theo .env hoặc true).
- --data-dir:   Thư mục dữ liệu (mặc định 'data' hoặc env DATA_DIR).

Yêu cầu:
- Đã cấu hình các file trong data/ (users.json, labels.json, reminders_log.json, credentials.json nếu dùng Calendar)
- Ảnh embeddings/ trùng face_id (vd. embeddings/phuc.jpg) nếu dùng nhận diện.
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from typing import Any, Dict, List, Optional

# Tải .env nếu có (tuỳ chọn)
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass

# Modules nội bộ
from logic import (
    load_json,
    save_json,
    append_log,
    now_local,
    extract_label_from_title,
    extract_items_from_description,
    default_items_for,
    merge_items,
    pick_next_event,
    get_user_by_face_id,
)

from calendar_api import get_upcoming_events
from notify import notify as notify_say


def _env_bool(key: str, default_true: bool = True) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default_true
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _build_arg_parser() -> argparse.ArgumentParser:
    default_hours = float(os.environ.get("HOURS_LOOKAHEAD", "2"))
    default_use_google = _env_bool("USE_GOOGLE_CALENDAR", True)
    default_enable_tts = _env_bool("ENABLE_TTS", True)
    default_data_dir = os.environ.get("DATA_DIR", "data")

    p = argparse.ArgumentParser(description="Smart Reminder - CLI Runner")
    p.add_argument("--face-id", dest="face_id", default=None, help="Face ID; nếu bỏ trống sẽ dùng camera")
    # Python 3.11: BooleanOptionalAction
    p.add_argument("--use-google", dest="use_google", action=argparse.BooleanOptionalAction, default=default_use_google,
                   help="Bật/tắt lấy Google Calendar")
    p.add_argument("--hours", dest="hours", type=float, default=default_hours, help="Số giờ lookahead")
    p.add_argument("--enable-tts", dest="enable_tts", action=argparse.BooleanOptionalAction, default=default_enable_tts,
                   help="Bật/tắt phát giọng nói")
    p.add_argument("--data-dir", dest="data_dir", default=default_data_dir, help="Thư mục dữ liệu (mặc định: data)")
    p.add_argument("--print-payload", dest="print_payload", action=argparse.BooleanOptionalAction, default=True,
                   help="In payload kết quả ra console (mặc định: bật)")
    return p


def _paths(data_dir: str) -> Dict[str, str]:
    return {
        "users": os.path.join(data_dir, "users.json"),
        "labels": os.path.join(data_dir, "labels.json"),
        "log": os.path.join(data_dir, "reminders_log.json"),
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    data_dir = args.data_dir
    paths = _paths(data_dir)

    # 1) Load users & labels
    users = load_json(paths["users"], default=[])
    if not isinstance(users, list):
        print("Lỗi: data/users.json không đúng định dạng (phải là list).", file=sys.stderr)
        return 1

    labels_cfg = load_json(paths["labels"], default=[])
    if not isinstance(labels_cfg, list):
        labels_cfg = []

    # 2) Xác định face_id (nếu không có → dùng camera)
    face_id: Optional[str] = args.face_id
    if not face_id:
        try:
            from face_recog import load_known_faces, recognize_once  # lazy import
        except Exception:
            print("Lỗi: Không thể import face_recog (thiếu dependencies?). "
                  "Bạn có thể thử truyền --face-id để bỏ qua camera.", file=sys.stderr)
            return 1

        embed_dir = os.environ.get("EMBEDDINGS_DIR", "embeddings")
        tolerance = float(os.environ.get("RECOG_TOLERANCE", "0.5"))
        max_frames = int(os.environ.get("RECOG_MAX_FRAMES", "120"))
        camera_index = int(os.environ.get("CAMERA_INDEX", "0"))
        min_votes = int(os.environ.get("RECOG_MIN_VOTES", "3"))

        known_faces = load_known_faces(embed_dir)
        detected = recognize_once(
            known_faces=known_faces,
            tolerance=tolerance,
            max_frames=max_frames,
            camera_index=camera_index,
            min_votes=min_votes,
        )
        if not detected:
            print("UNKNOWN_PERSON: Không nhận diện được khuôn mặt đủ tự tin.", file=sys.stderr)
            return 2
        face_id = detected

    # 3) Tìm user theo face_id
    user = get_user_by_face_id(face_id, users)
    if not user:
        print(f"NOT_REGISTERED: face_id '{face_id}' chưa tồn tại trong users.json.", file=sys.stderr)
        return 3

    # 4) Lấy events (Google) trong khung giờ
    events: List[Dict[str, Any]] = []
    if args.use_google:
        try:
            events = get_upcoming_events(user_email=user["email"], hours_ahead=args.hours, data_dir=data_dir)
        except Exception as e:
            print(f"Cảnh báo: lỗi khi gọi Google Calendar: {e}", file=sys.stderr)
            events = []

    # (Tuỳ chọn) fallback_local nếu bạn có cài trong logic.py
    # if (not events) and _env_bool("FALLBACK_LOCAL", False):
    #     events = list_events_local(...)

    # 5) Chọn event gần nhất
    event = pick_next_event(events, now_local())

    # 6) Parse nhãn & vật dụng
    label = extract_label_from_title(event.get("title") if event else None)
    defaults = default_items_for(user.get("id"), label, labels_cfg)
    extras = extract_items_from_description(event.get("description") if event else None)
    items = merge_items(defaults, extras)

    # 7) Notify (TTS + console)
    payload = {
        "user": user,
        "event": event,
        "items": items,
        "hours_lookahead": float(args.hours),
    }
    say_text = notify_say(payload, enable_tts=bool(args.enable_tts))

    # 8) Append log
    append_log(
        {
            "user_email": user.get("email"),
            "event_id": (event or {}).get("id"),
            "items": items,
            "confirmed": False,
            "confirm_mode": "none",
        },
        path=paths["log"],
    )

    # 9) In payload (tuỳ chọn)
    if args.print_payload:
        out = dict(payload)
        out["say_text"] = say_text
        print(json.dumps(out, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
