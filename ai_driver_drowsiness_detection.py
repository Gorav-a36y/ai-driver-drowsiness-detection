"""
=======================================================
  SMART TRAFFIC SYSTEM — STEP 2: DROWSINESS DETECTOR
=======================================================
  Fixed version — works with new MediaPipe API
  Uses: mediapipe FaceLandmarker (new style)

  Install requirements (run once):
    python -m pip install mediapipe opencv-python numpy

  Usage:
    python drowsiness_detector.py
=======================================================
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
import time
import threading
import urllib.request
import os


# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────

EAR_THRESHOLD    = 0.25    # below this = eye closed
CLOSED_SECONDS   = 2.0     # seconds of closed eyes before alert
CAMERA_INDEX     = 0       # 0 = default laptop webcam
SHOW_LANDMARKS   = True    # show eye dots on face

# MediaPipe model file (auto downloaded if not found)
MODEL_PATH = "face_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


# ─────────────────────────────────────────────
#  EYE LANDMARK INDICES (MediaPipe 478 points)
# ─────────────────────────────────────────────

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]


# ─────────────────────────────────────────────
#  AUTO DOWNLOAD MODEL
# ─────────────────────────────────────────────

def download_model():
    if os.path.exists(MODEL_PATH):
        print(f"  Model found: {MODEL_PATH}\n")
        return
    print(f"  Downloading face landmark model (~3MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"  Model downloaded successfully.\n")
    except Exception as e:
        print(f"  [ERROR] Could not download model: {e}")
        print(f"  Download manually from:")
        print(f"  {MODEL_URL}")
        print(f"  Save as '{MODEL_PATH}' in the same folder as this script.")
        exit(1)


# ─────────────────────────────────────────────
#  CONTINUOUS ESCALATING ALARM
#  - Keeps beeping until eyes open
#  - Gets faster + higher pitch over time
# ─────────────────────────────────────────────

# Shared flag — main loop sets this to stop alarm
alarm_stop_flag = threading.Event()

def start_alarm():
    """Start continuous escalating alarm in background thread."""
    alarm_stop_flag.clear()

    def _alarm_loop():
        try:
            import winsound

            # Level 1 —  2s to  5s closed : slow low beeps
            # Level 2 —  5s to 10s closed : medium speed + higher pitch
            # Level 3 — 10s+       closed : rapid loud beeps (emergency)

            beep_count = 0

            while not alarm_stop_flag.is_set():
                beep_count += 1

                if   beep_count <= 6:      # Level 1  (first ~3s of alarm)
                    freq     = 800
                    duration = 400
                    gap      = 0.3

                elif beep_count <= 15:     # Level 2  (next ~5s)
                    freq     = 1200
                    duration = 300
                    gap      = 0.15

                else:                      # Level 3  (10s+ still closed)
                    freq     = 1800
                    duration = 200
                    gap      = 0.05

                # Only beep if eyes still closed
                if not alarm_stop_flag.is_set():
                    winsound.Beep(freq, duration)

                # Small gap between beeps — but check stop flag during gap
                alarm_stop_flag.wait(timeout=gap)

        except ImportError:
            # Linux / Mac fallback — just keep printing bell
            while not alarm_stop_flag.is_set():
                print("\a", end="", flush=True)
                alarm_stop_flag.wait(timeout=0.5)

    threading.Thread(target=_alarm_loop, daemon=True).start()


def stop_alarm():
    """Stop the alarm immediately — called when eyes open."""
    alarm_stop_flag.set()


# ─────────────────────────────────────────────
#  EAR CALCULATION
# ─────────────────────────────────────────────

def calculate_ear(landmarks, eye_indices, image_w, image_h):
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append((lm.x * image_w, lm.y * image_h))

    v1  = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2  = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    h   = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    ear = (v1 + v2) / (2.0 * h + 1e-6)
    return ear


# ─────────────────────────────────────────────
#  DRAW HELPERS
# ─────────────────────────────────────────────

def draw_eye_dots(frame, landmarks, eye_indices, image_w, image_h, color):
    for idx in eye_indices:
        lm = landmarks[idx]
        x  = int(lm.x * image_w)
        y  = int(lm.y * image_h)
        cv2.circle(frame, (x, y), 2, color, -1)


def draw_alert(frame, closed_duration):
    h, w = frame.shape[:2]

    # Red border
    cv2.rectangle(frame, (0, 0),     (w - 1, h - 1), (0, 0, 255), 12)
    cv2.rectangle(frame, (4, 4),     (w - 5, h - 5), (0, 0, 200), 4)

    # Dark banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h // 2 - 65), (w, h // 2 + 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, "DROWSY ALERT!",
                (w // 2 - 160, h // 2 - 10),
                cv2.FONT_HERSHEY_DUPLEX, 1.6, (0, 0, 255), 3, cv2.LINE_AA)

    cv2.putText(frame, "EYES CLOSED  WAKE UP!",
                (w // 2 - 160, h // 2 + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2, cv2.LINE_AA)

    cv2.putText(frame, f"Closed for: {closed_duration:.1f}s",
                (w // 2 - 100, h // 2 + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)


def draw_status_panel(frame, left_ear, right_ear, avg_ear, state, fps):
    panel_w, panel_h = 235, 152
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, "DROWSINESS DETECTOR", (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f"Left  EAR : {left_ear:.3f}", (18, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 230, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f"Right EAR : {right_ear:.3f}", (18, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 230, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f"Avg   EAR : {avg_ear:.3f}", (18, 104),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(frame, f"Threshold : {EAR_THRESHOLD}", (18, 126),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 120, 120), 1, cv2.LINE_AA)

    state_color = (0, 255, 100) if state == "OPEN" else (0, 80, 255)
    cv2.putText(frame, f"Eyes : {state}", (18, 152),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, state_color, 2, cv2.LINE_AA)

    fh, fw = frame.shape[:2]
    cv2.putText(frame, f"FPS: {fps:.1f}", (fw - 110, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────

def run():
    print(f"\n{'='*50}")
    print("  Smart Traffic System — Drowsiness Detector")
    print(f"  Camera    : Laptop webcam (index {CAMERA_INDEX})")
    print(f"  EAR limit : {EAR_THRESHOLD}  (below = closed)")
    print(f"  Alert at  : {CLOSED_SECONDS} seconds of closed eyes")
    print(f"{'='*50}")
    print("  Press  Q  to quit")
    print(f"{'='*50}\n")

    # Download model if not present
    download_model()

    # ── Setup FaceLandmarker (new MediaPipe API) ──
    options = FaceLandmarkerOptions(
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode = RunningMode.IMAGE,
        num_faces    = 1,
        min_face_detection_confidence         = 0.6,
        min_face_presence_confidence          = 0.6,
        min_tracking_confidence               = 0.6,
        output_face_blendshapes               = False,
        output_facial_transformation_matrixes = False,
    )
    detector = FaceLandmarker.create_from_options(options)

    # ── Open webcam ──
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam at index {CAMERA_INDEX}")
        return

    # ── State variables ──
    eyes_closed_start = None
    alert_active      = False
    alarm_started     = False     # tracks if continuous alarm is running
    prev_time         = time.time()
    closed_duration   = 0.0

    print("  Camera opened. Detecting face...\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)   # mirror for laptop cam
        h, w      = frame.shape[:2]
        curr_time = time.time()
        fps       = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time

        # Convert to MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run face landmark detection
        result = detector.detect(mp_image)

        left_ear = right_ear = avg_ear = 0.0
        eye_state      = "NO FACE"
        closed_duration = 0.0

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]

            left_ear  = calculate_ear(landmarks, LEFT_EYE,  w, h)
            right_ear = calculate_ear(landmarks, RIGHT_EYE, w, h)
            avg_ear   = (left_ear + right_ear) / 2.0

            if SHOW_LANDMARKS:
                dot_color = (0, 255, 100) if avg_ear >= EAR_THRESHOLD else (0, 80, 255)
                draw_eye_dots(frame, landmarks, LEFT_EYE,  w, h, dot_color)
                draw_eye_dots(frame, landmarks, RIGHT_EYE, w, h, dot_color)

            # ── Drowsiness logic ──
            if avg_ear < EAR_THRESHOLD:
                eye_state = "CLOSED"

                if eyes_closed_start is None:
                    eyes_closed_start = curr_time

                closed_duration = curr_time - eyes_closed_start

                if closed_duration >= CLOSED_SECONDS:
                    alert_active = True

                    # Start continuous alarm — only once per alert event
                    if not alarm_started:
                        start_alarm()
                        alarm_started = True
                        print(f"  [ALERT] Eyes closed for {closed_duration:.1f}s  at {time.strftime('%H:%M:%S')}")
            else:
                eye_state = "OPEN"
                if alert_active:
                    # Eyes opened — stop alarm immediately
                    stop_alarm()
                    alarm_started = False
                    print(f"  [OK]    Eyes opened — alarm stopped at {time.strftime('%H:%M:%S')}\n")
                eyes_closed_start = None
                alert_active      = False
                alarm_started     = False

        # ── Draw everything ──
        if alert_active:
            draw_alert(frame, closed_duration)

        draw_status_panel(frame, left_ear, right_ear, avg_ear, eye_state, fps)

        cv2.imshow("Drowsiness Detector  [Q to quit]", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    detector.close()
    stop_alarm()   # make sure alarm stops if Q pressed while alert active
    cap.release()
    cv2.destroyAllWindows()
    print("\n  [INFO] Drowsiness detector stopped.\n")


if __name__ == "__main__":
    run()