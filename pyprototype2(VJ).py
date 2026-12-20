import time

import cv2

PROC_W, PROC_H = 320, 240
PIXEL_BLOCK = 12
CAMERA_INDEX = 0

FRONTAL_XML = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
PROFILE_XML = cv2.data.haarcascades + "haarcascade_profileface.xml"

PREPROC_MODES = ["none", "equalizeHist", "CLAHE"]


def preprocess(gray, mode, clahe):
    if mode == "equalizeHist":
        return cv2.equalizeHist(gray)
    if mode == "CLAHE":
        return clahe.apply(gray)
    return gray


def pixelate(img, x, y, w, h, block):
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    sw = max(1, (x1 - x0) // block)
    sh = max(1, (y1 - y0) // block)
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = cv2.resize(
        small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST
    )


def merge_boxes(boxes, iou_thresh=0.3):
    boxes = [list(map(int, b)) for b in boxes]
    merged = []
    for b in sorted(boxes, key=lambda r: r[2] * r[3], reverse=True):
        keep = True
        bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
        for m in merged:
            mx1, my1, mx2, my2 = m[0], m[1], m[0] + m[2], m[1] + m[3]
            iw = min(bx2, mx2) - max(bx1, mx1)
            ih = min(by2, my2) - max(by1, my1)
            if iw > 0 and ih > 0:
                inter = iw * ih
                union = b[2] * b[3] + m[2] * m[3] - inter
                if inter / union > iou_thresh:
                    keep = False
                    break
        if keep:
            merged.append(b)
    return merged


def detect_faces(gray, frontal, profile, scale, neighbors, min_size, use_profile):
    found = []
    ms = (min_size, min_size)

    f = frontal.detectMultiScale(
        gray, scaleFactor=scale, minNeighbors=neighbors, minSize=ms
    )
    found += [tuple(r) for r in f]

    if use_profile:
        p = profile.detectMultiScale(
            gray, scaleFactor=scale, minNeighbors=neighbors, minSize=ms
        )
        found += [tuple(r) for r in p]

        flipped = cv2.flip(gray, 1)
        pf = profile.detectMultiScale(
            flipped, scaleFactor=scale, minNeighbors=neighbors, minSize=ms
        )
        W = gray.shape[1]
        for (x, y, w, h) in pf:
            found.append((W - x - w, y, w, h))

    return merge_boxes(found)


def main():
    frontal = cv2.CascadeClassifier(FRONTAL_XML)
    profile = cv2.CascadeClassifier(PROFILE_XML)
    if frontal.empty() or profile.empty():
        print("Failed to load cascades. Check your OpenCV install.")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    win = "Face Anonymizer"
    cv2.namedWindow(win)
    cv2.createTrackbar("scale x100", win, 110, 150, lambda v: None)
    cv2.createTrackbar("neighbors", win, 4, 10, lambda v: None)
    cv2.createTrackbar("minSize", win, 24, 100, lambda v: None)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    mode_idx = 1
    anonymize = True
    use_profile = True
    snap_n = 0
    fps, t_prev = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        small = cv2.resize(frame, (PROC_W, PROC_H))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = preprocess(gray, PREPROC_MODES[mode_idx], clahe)

        scale = max(1.02, cv2.getTrackbarPos("scale x100", win) / 100.0)
        neighbors = max(1, cv2.getTrackbarPos("neighbors", win))
        min_size = max(20, cv2.getTrackbarPos("minSize", win))

        t0 = time.time()
        boxes = detect_faces(
            gray, frontal, profile, scale, neighbors, min_size, use_profile
        )
        det_ms = (time.time() - t0) * 1000

        fh, fw = frame.shape[:2]
        sx, sy = fw / PROC_W, fh / PROC_H
        for (x, y, w, h) in boxes:
            X, Y, W, H = int(x * sx), int(y * sy), int(w * sx), int(h * sy)
            if anonymize:
                pixelate(frame, X, Y, W, H, PIXEL_BLOCK)
            else:
                cv2.rectangle(frame, (X, Y), (X + W, Y + H), (0, 255, 0), 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        hud = (
            f"FPS {fps:4.1f} | detect {det_ms:4.1f} ms | faces {len(boxes)} | "
            f"preproc {PREPROC_MODES[mode_idx]} | profile {'on' if use_profile else 'off'}"
        )
        cv2.putText(frame, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            anonymize = not anonymize
        elif key == ord("e"):
            mode_idx = (mode_idx + 1) % len(PREPROC_MODES)
        elif key == ord("p"):
            use_profile = not use_profile
        elif key == ord("s"):
            cv2.imwrite(f"snapshot_{snap_n}.png", frame)
            snap_n += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()