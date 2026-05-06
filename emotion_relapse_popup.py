import cv2
import numpy as np
import time
import tkinter as tk
from tkinter import messagebox

# ---------------- Settings ----------------
SAD_SCORE_THRESHOLD = 0.25     # LOWER = more sensitive (try 0.30 to 0.45)
SAD_SECONDS_REQUIRED = 1.0     # how long sadness must persist to trigger
POPUP_COOLDOWN_SEC = 10        # time between popups
CAM_INDEX = 0
# -----------------------------------------

def show_popup():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    messagebox.showwarning(
        "Relapse Risk Alert",
        "Sad emotion detected — high chance of relapse.\nConsult doctor immediately."
    )
    root.destroy()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError("Camera not found / cannot be opened.")

print("Running... Press 'q' to quit.")

last_popup = 0.0
sad_start_time = None
smoothed_score = 0.0  # moving average

def estimate_sadness(gray_face):
    """
    Offline heuristic sadness estimator (0..1).
    We compute edge patterns in brow vs mouth regions.
    """
    h, w = gray_face.shape

    upper = gray_face[int(0.12*h):int(0.45*h), int(0.18*w):int(0.82*w)]
    lower = gray_face[int(0.55*h):int(0.92*h), int(0.18*w):int(0.82*w)]

    upper_edges = cv2.Canny(upper, 30, 120)
    lower_edges = cv2.Canny(lower, 30, 120)

    upper_edge_density = float(np.mean(upper_edges > 0))
    lower_edge_density = float(np.mean(lower_edges > 0))

    # Sad score: more brow tension (upper edges) + less smile curve (lower edges)
    score = (0.70 * upper_edge_density) + (0.30 * (1.0 - lower_edge_density))
    return float(np.clip(score, 0.0, 1.0))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray_full, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100)
    )

    label = "No face"
    sad_score = 0.0

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face_gray = gray_full[y:y+h, x:x+w]

        sad_score = estimate_sadness(face_gray)

        # Smooth score (simple EMA)
        smoothed_score = 0.85 * smoothed_score + 0.15 * sad_score

        now = time.time()

        # Start timing when sadness goes above threshold
        if smoothed_score >= SAD_SCORE_THRESHOLD:
            if sad_start_time is None:
                sad_start_time = now
        else:
            sad_start_time = None

        # Trigger popup if sadness persists for required seconds
        if sad_start_time is not None:
            sad_duration = now - sad_start_time
            if sad_duration >= SAD_SECONDS_REQUIRED and (now - last_popup) >= POPUP_COOLDOWN_SEC:
                last_popup = now
                sad_start_time = None
                show_popup()

        # draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        label = f"SAD: {smoothed_score:.2f}  (thr {SAD_SCORE_THRESHOLD:.2f})"

        # Draw a simple meter bar
        bar_x, bar_y = 20, 70
        bar_w, bar_h = 250, 18
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 2)
        fill_w = int(bar_w * min(max(smoothed_score, 0.0), 1.0))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 255, 0), -1)

        # if timing, show seconds
        if sad_start_time is not None:
            cv2.putText(frame, "confirming...", (bar_x, bar_y + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Offline Emotion Detection (Popup)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



