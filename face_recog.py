# smart-reminder/face_recog.py
"""
Tiện ích nhận diện khuôn mặt (server-side camera).

Thiết kế tối ưu:
- Ưu tiên dùng embedding đã lưu sẵn theo từng face:
    embeddings/<face_id>/encs.npy      # dạng (N,128) float32
    embeddings/<face_id>/meta.json     # tuỳ chọn, để tracking mtime
- Bộ nhớ đệm (in-memory) theo mtime: chỉ reload face nào thay đổi.

Public API (được server.py gọi):
- load_known_faces(embeddings_dir) -> Dict[str, List[np.ndarray]]
- recognize_once(known_faces, tolerance=0.6, max_frames=120, camera_index=0, min_votes=3) -> Optional[str]

Fallbacks:
- Nếu không thấy .npy per face → thử embeddings/encodings.json (root)
- Nếu vẫn không có → quét ảnh trong embeddings/ và mã hoá (tương thích cũ)

Yêu cầu:
- numpy, opencv-python
- face_recognition (dlib) — chỉ cần khi phải mã hoá từ ảnh hoặc chạy nhận diện camera
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import os
import json
import time
import numpy as np


# ======================= Helpers: file & image utils =======================

def _safe_imread(path: str):
    """Unicode-safe imread using cv2.imdecode."""
    import numpy as np
    import cv2
    data = np.fromfile(path, dtype=np.uint8)
    if data is None or data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def _list_image_files(root: str) -> List[str]:
    out: List[str] = []
    for r, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                out.append(os.path.join(r, fn))
    return out


def _collect_face_images(embeddings_dir: str) -> Dict[str, List[str]]:
    """
    Hỗ trợ:
      - embeddings/<face_id>/...images...
      - embeddings/<face_id>.jpg|png|webp
    Trả: {face_id: [list file ảnh]}
    """
    result: Dict[str, List[str]] = {}
    if not os.path.isdir(embeddings_dir):
        return result

    # 1) Dạng thư mục
    for name in os.listdir(embeddings_dir):
        p = os.path.join(embeddings_dir, name)
        if os.path.isdir(p):
            imgs = _list_image_files(p)
            if imgs:
                result[name] = imgs

    # 2) Dạng file đơn
    for name in os.listdir(embeddings_dir):
        p = os.path.join(embeddings_dir, name)
        if os.path.isfile(p):
            base, ext = os.path.splitext(name)
            if ext.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                result.setdefault(base, []).append(p)

    return result


# ======================= Encodings JSON (fallback root) =======================

def _enc_json_path(embeddings_dir: str) -> str:
    return os.path.join(embeddings_dir, "encodings.json")


def _load_encodings_json(embeddings_dir: str):
    """
    Đọc encodings.json nếu có.
    Cấu trúc:
    {
      "schema": 1,
      "updated_at": "...",
      "items": { "<face_id>": [[128 floats], [128 floats], ...], ... }
    }
    """
    try:
        path = _enc_json_path(embeddings_dir)
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _json_to_numpy_vectors(data) -> Dict[str, List["np.ndarray"]]:
    import numpy as np
    if not isinstance(data, dict):
        return {}
    items = data.get("items") or {}
    out: Dict[str, List["np.ndarray"]] = {}
    for fid, arrs in items.items():
        vecs: List["np.ndarray"] = []
        for v in (arrs or []):
            try:
                a = np.asarray(v, dtype=np.float32)
                if a.shape == (128,):
                    vecs.append(a)
            except Exception:
                continue
        if vecs:
            out[str(fid)] = vecs
    return out


# ======================= Encodings NPY per-face (ưu tiên) =======================

def _face_dir(embeddings_dir: str, face_id: str) -> str:
    return os.path.join(embeddings_dir, face_id)


def _face_npy_path(embeddings_dir: str, face_id: str) -> str:
    return os.path.join(_face_dir(embeddings_dir, face_id), "encs.npy")


def _face_meta_path(embeddings_dir: str, face_id: str) -> str:
    return os.path.join(_face_dir(embeddings_dir, face_id), "meta.json")


def _face_latest_mtime(embeddings_dir: str, face_id: str) -> float:
    """Lấy mtime mới nhất trong {encs.npy, meta.json} — dùng để cache."""
    npy = _face_npy_path(embeddings_dir, face_id)
    meta = _face_meta_path(embeddings_dir, face_id)
    m = 0.0
    if os.path.isfile(npy):
        m = max(m, os.path.getmtime(npy))
    if os.path.isfile(meta):
        m = max(m, os.path.getmtime(meta))
    return m


def _load_face_npy(embeddings_dir: str, face_id: str) -> List["np.ndarray"]:
    """Đọc encs.npy -> List[np.ndarray(128,)]."""
    import numpy as np
    npy = _face_npy_path(embeddings_dir, face_id)
    if not os.path.isfile(npy):
        return []
    try:
        arr = np.load(npy, allow_pickle=False)
        # Hỗ trợ cả (128,) hoặc (N,128)
        if arr is None:
            return []
        if arr.ndim == 1 and arr.shape == (128,):
            arr = arr.reshape(1, 128)
        if arr.ndim != 2 or arr.shape[1] != 128:
            return []
        arr = arr.astype(np.float32, copy=False)
        return [arr[i] for i in range(arr.shape[0])]
    except Exception:
        return []


def _list_face_ids_with_npy(embeddings_dir: str) -> List[str]:
    """Liệt kê các face_id có file encs.npy."""
    out: List[str] = []
    if not os.path.isdir(embeddings_dir):
        return out
    for name in os.listdir(embeddings_dir):
        p = os.path.join(embeddings_dir, name)
        if os.path.isdir(p):
            if os.path.isfile(os.path.join(p, "encs.npy")):
                out.append(name)
    return out


# ======================= Encode từ ảnh (fallback) =======================

def _encodings_from_bgr(bgr_img) -> List["np.ndarray"]:
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"pkg_resources is deprecated as an API",
            category=UserWarning,
            module=r"face_recognition_models"
        )
    import face_recognition as fr
    import cv2
    if bgr_img is None:
        return []
    # Resize nhẹ cho tốc độ
    h, w = bgr_img.shape[:2]
    target_w = 640
    if w > target_w:
        scale = target_w / float(w)
        bgr_img = cv2.resize(bgr_img, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    boxes = fr.face_locations(rgb, model="hog")  # CPU
    if not boxes:
        return []
    return fr.face_encodings(rgb, boxes)


# ======================= In-memory cache =======================

# _CACHE:
# {
#   "dir": str | None,
#   "faces": Dict[str, List[np.ndarray]],
#   "mtimes": Dict[str, float],   # mtime theo face_id
#   "stamp": float                # last full scan epoch
# }
_CACHE: Dict[str, object] = {
    "dir": None,
    "faces": {},
    "mtimes": {},
    "stamp": 0.0,
}


def _cache_reset_for_dir(embeddings_dir: str) -> None:
    _CACHE["dir"] = embeddings_dir
    _CACHE["faces"] = {}
    _CACHE["mtimes"] = {}
    _CACHE["stamp"] = time.time()


def _cache_faces() -> Dict[str, List["np.ndarray"]]:
    return _CACHE.get("faces")  # type: ignore[return-value]


def _cache_mtimes() -> Dict[str, float]:
    return _CACHE.get("mtimes")  # type: ignore[return-value]


# ======================= Public: load_known_faces =======================

def load_known_faces(embeddings_dir: str) -> Dict[str, List["np.ndarray"]]:
    """
    Trả về {face_id: [encoding(np.ndarray), ...]}.

    Ưu tiên:
      1) encs.npy per face (nhanh nhất) — có cache theo mtime.
      2) encodings.json (root).
      3) Quét ảnh và mã hoá (tương thích cũ).
    """
    # Nếu đổi thư mục, reset cache
    if _CACHE["dir"] != embeddings_dir:
        _cache_reset_for_dir(embeddings_dir)

    faces_cache = _cache_faces()
    mtimes_cache = _cache_mtimes()

    # --- (1) encs.npy per-face ---
    face_ids = _list_face_ids_with_npy(embeddings_dir)
    if face_ids:
        # Xoá những face_id đã biến mất
        for fid in list(faces_cache.keys()):
            if fid not in face_ids:
                faces_cache.pop(fid, None)
                mtimes_cache.pop(fid, None)

        # Với face_id hiện hữu: cập nhật theo mtime
        updated_any = False
        for fid in face_ids:
            mtime = _face_latest_mtime(embeddings_dir, fid)
            if mtimes_cache.get(fid) != mtime:
                vecs = _load_face_npy(embeddings_dir, fid)
                if vecs:
                    faces_cache[fid] = vecs
                    mtimes_cache[fid] = mtime
                    updated_any = True
                else:
                    # nếu file lỗi → xoá khỏi cache để tránh dùng nhầm
                    faces_cache.pop(fid, None)
                    mtimes_cache.pop(fid, None)
                    updated_any = True

        # Nếu vẫn trống nhưng có face_ids (có thể file hỏng) → tiếp tục fallback
        if faces_cache:
            return faces_cache  # type: ignore[return-value]

    # --- (2) encodings.json ---
    data = _load_encodings_json(embeddings_dir)
    if data:
        vecs = _json_to_numpy_vectors(data)
        if vecs:
            _cache_reset_for_dir(embeddings_dir)
            # nạp toàn bộ vào cache
            _cache_faces().update(vecs)
            # set mtime chung = mtime của file json
            try:
                mt = os.path.getmtime(_enc_json_path(embeddings_dir))
            except Exception:
                mt = time.time()
            for k in vecs.keys():
                _cache_mtimes()[k] = mt
            return _cache_faces()  # type: ignore[return-value]

    # --- (3) Fallback: quét ảnh & mã hoá ---
    # (chỉ import face_recognition/cv2 khi cần)
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"pkg_resources is deprecated as an API",
            category=UserWarning,
            module=r"face_recognition_models"
        )
    import face_recognition as fr  # noqa: F401
    import cv2  # noqa: F401
    import numpy as np  # noqa: F401

    face_map_files = _collect_face_images(embeddings_dir)
    out: Dict[str, List["np.ndarray"]] = {}
    for fid, files in face_map_files.items():
        encs: List["np.ndarray"] = []
        for fp in files:
            img = _safe_imread(fp)
            if img is None:
                continue
            vecs = _encodings_from_bgr(img)
            if not vecs:
                continue
            encs.extend(vecs)
        if encs:
            out[fid] = encs

    # cập nhật cache
    _cache_reset_for_dir(embeddings_dir)
    _cache_faces().update(out)
    # gán mtime hiện tại (không chính xác theo file, nhưng đủ để marker)
    now = time.time()
    for k in out.keys():
        _cache_mtimes()[k] = now

    return _cache_faces()  # type: ignore[return-value]


# ======================= Matching =======================

def _best_match_id(
    encodings_in_frame: List["np.ndarray"],
    known_faces: Dict[str, List["np.ndarray"]],
) -> Tuple[Optional[str], float]:
    """
    Với các encoding trong frame, tìm khoảng cách nhỏ nhất tới mọi known encodings.
    Trả: (face_id tốt nhất hoặc None, best_dist)
    """
    import numpy as np
    best_id: Optional[str] = None
    best_dist: float = 9e9

    for fid, klist in known_faces.items():
        if not klist:
            continue
        for kvec in klist:
            dists = [np.linalg.norm(fv - kvec) for fv in encodings_in_frame]
            if not dists:
                continue
            d = float(min(dists))
            if d < best_dist:
                best_dist = d
                best_id = fid
    return best_id, best_dist


# ======================= Public: recognize_once =======================

def recognize_once(
    known_faces: Dict[str, List["np.ndarray"]],
    tolerance: float = 0.6,
    max_frames: int = 120,
    camera_index: int = 0,
    min_votes: int = 3,
) -> Optional[str]:
    """
    Mở webcam → đọc tối đa max_frames khung hình.
    Mỗi khung: trích encoding, tìm best match. Cộng phiếu cho face_id nếu dist <= tolerance.
    Khi face_id nào đủ min_votes → trả về ngay.
    Hết khung mà chưa đủ phiếu → nếu có ứng viên cao nhất và phiếu >= (min_votes-1), trả; ngược lại None.

    Lưu ý: dùng HOG (CPU), thưa mẫu khung hình để nhẹ CPU.
    """
    import cv2
    from collections import Counter

    if not known_faces:
        return None

    cap = cv2.VideoCapture(camera_index, cv2.CAP_ANY)
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    except Exception:
        pass

    if not cap.isOpened():
        # để server.py bắt và trả "(Camera open failed)"
        raise RuntimeError("Cannot open camera")

    votes = Counter()
    best_so_far: Tuple[Optional[str], float] = (None, 9e9)

    try:
        for i in range(max_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                # đọc lỗi — coi như camera không dùng được
                raise RuntimeError("Camera read failed")

            # thưa mẫu: chỉ xử lý mỗi 2 khung để giảm tải CPU
            if i % 2 == 1:
                continue

            encs = _encodings_from_bgr(frame)
            if not encs:
                continue

            fid, dist = _best_match_id(encs, known_faces)
            if fid is None:
                continue

            # theo dõi best-so-far
            if dist < best_so_far[1]:
                best_so_far = (fid, dist)

            if dist <= tolerance:
                votes[fid] += 1
                if votes[fid] >= min_votes:
                    return fid

        # hết vòng: cân nhắc trả best-so-far để giảm độ trễ khi gần đạt ngưỡng
        if best_so_far[0] is not None:
            if votes[best_so_far[0]] >= max(1, min_votes - 1) or best_so_far[1] <= (tolerance - 0.05):
                return best_so_far[0]

        return None
    finally:
        try:
            cap.release()
        except Exception:
            pass
