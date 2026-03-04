python - << "PY"
import cv2, time

def try_open(index, backend_name):
    backend = 0
    if backend_name == "dshow":
        backend = cv2.CAP_DSHOW
    elif backend_name == "msmf":
        backend = cv2.CAP_MSMF

    cap = cv2.VideoCapture(index, backend)
    opened = cap.isOpened()
    ok, frame = cap.read() if opened else (False, None)
    h = frame.shape[0] if ok else None
    w = frame.shape[1] if ok else None
    cap.release()
    return opened, ok, (w, h)

for backend in ["dshow", "msmf"]:
    for idx in range(0, 4):
        opened, ok, wh = try_open(idx, backend)
        print(f"{backend} idx={idx}: opened={opened} read_ok={ok} wh={wh}")
        time.sleep(0.1)
PY