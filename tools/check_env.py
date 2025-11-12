# tools/check_env.py
import os, sys, glob, importlib, time
from pathlib import Path

def safe_import(name):
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", getattr(mod, "VERSION", ""))
        print(f"[OK] import {name} {ver}".strip())
        return mod
    except Exception as e:
        print(f"[FAIL] import {name}: {e}")
        return None

print("=== Python & OS ===")
print("python:", sys.version)
print("cwd:", os.getcwd())
print("env CAM_INDEX=", os.environ.get("CAMERA_INDEX", "0"))
print()

print("=== Modules check ===")
cv2 = safe_import("cv2")
dlib = safe_import("dlib")
fr  = safe_import("face_recognition")
tts = safe_import("pyttsx3")
print()

if dlib:
    try:
        print("dlib.DLIB_USE_CUDA =", getattr(dlib, "DLIB_USE_CUDA", False))
    except Exception as e:
        print("dlib cuda flag err:", e)

# Try TTS init
if tts:
    try:
        engine = tts.init()
        engine.setProperty("rate", int(float(os.environ.get("TTS_RATE", "180"))))
        engine.setProperty("volume", float(os.environ.get("TTS_VOLUME", "1.0")))
        voices = engine.getProperty("voices")
        print(f"pyttsx3 voices={len(voices)}")
    except Exception as e:
        print("pyttsx3 init FAIL:", e)

print("\n=== OpenCV camera test ===")
def test_cam(index, api_pref=None, read=False):
    if cv2 is None: return False
    if api_pref is not None:
        cap = cv2.VideoCapture(index, api_pref)
    else:
        cap = cv2.VideoCapture(index)
    opened = cap.isOpened()
    if not opened:
        return False
    ok, frame = cap.read() if read else (True, None)
    cap.release()
    if read:
        print(f"  cam {index} opened={opened}, read={ok}, shape={getattr(frame,'shape',None)} (api={api_pref})")
    else:
        print(f"  cam {index} opened={opened} (api={api_pref})")
    return opened and (ok if read else True)

# Try find a working camera index 0..3 with different backends
ok_any = False
if cv2:
    # try DirectShow first (Windows), then MSMF
    backends = []
    if hasattr(cv2, "CAP_DSHOW"): backends.append(cv2.CAP_DSHOW)
    if hasattr(cv2, "CAP_MSMF"):  backends.append(cv2.CAP_MSMF)
    if not backends: backends = [None]

    for idx in range(0, 4):
        for api in backends:
            if test_cam(idx, api_pref=api, read=True):
                ok_any = True
    if not ok_any:
        print("  [WARN] Không mở được camera nào. Kiểm tra: Settings > Privacy > Camera (Windows), thiết bị bận, quyền app, driver.")
else:
    print("  Bỏ qua (cv2 không import được).")

print("\n=== face_recognition quick test (nếu có ảnh) ===")
if fr:
    # tìm 1 ảnh trong embeddings/
    roots = [Path("embeddings")]
    candidates = []
    for root in roots:
        if root.exists():
            candidates += [p for ext in ("*.jpg","*.jpeg","*.png") for p in root.rglob(ext)]
    if not candidates:
        print("  Không tìm thấy ảnh trong embeddings/ → bỏ qua.")
    else:
        sample = str(candidates[0])
        try:
            img = fr.load_image_file(sample)
            enc = fr.face_encodings(img)
            print(f"  Sample: {sample} → faces_found={len(enc)}")
        except Exception as e:
            print(f"  Lỗi khi encode {sample}: {e}")
else:
    print("  Bỏ qua (face_recognition không import được).")

print("\n=== DONE ===")
