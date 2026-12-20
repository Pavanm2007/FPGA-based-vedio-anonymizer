
import cv2
import numpy as np
import dlib
import time

# -----------------------------------------
# INITIALIZE HOG + LINEAR CLASSIFIER
# -----------------------------------------

detector = dlib.get_frontal_face_detector()

# -----------------------------------------
# START WEBCAM
# -----------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open laptop webcam")

# Optional webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -----------------------------------------
# FACE BLUR FUNCTION
# -----------------------------------------

def blur_face(frame, x1, y1, x2, y2):

    face_roi = frame[y1:y2, x1:x2]

    h, w = face_roi.shape[:2]

    # Kernel must be odd
    kernel_size = max(15, min(h, w) // 3)

    if kernel_size % 2 == 0:
        kernel_size += 1

    blurred = cv2.GaussianBlur(
        face_roi,
        (kernel_size, kernel_size),
        0
    )

    frame[y1:y2, x1:x2] = blurred

# -----------------------------------------
# MAIN LOOP
# -----------------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        print("Webcam frame unavailable")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    # Dlib detector expects RGB image
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    start = time.perf_counter()

    # 0 = no upsampling
    faces = detector(rgb, 0)

    detection_time = time.perf_counter() - start

    fps = 1.0 / max(detection_time, 1e-9)

    # -----------------------------------------
    # FACE DETECTION AND BLUR
    # -----------------------------------------

    for face in faces:

        x1 = max(0, face.left())
        y1 = max(0, face.top())

        x2 = min(frame.shape[1], face.right() + 1)
        y2 = min(frame.shape[0], face.bottom() + 1)

        if x2 <= x1 or y2 <= y1:
            continue

        # Blur detected face
        blur_face(frame, x1, y1, x2, y2)

        # Draw detection rectangle
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    # -----------------------------------------
    # DISPLAY INFORMATION
    # -----------------------------------------

    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Detection FPS: {fps:.2f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "FPGA Face Anonymizer - HOG SVM",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
