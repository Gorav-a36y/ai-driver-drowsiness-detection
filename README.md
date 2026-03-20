# 😴 AI Driver Drowsiness Detection System

A real-time driver eye monitoring system that detects drowsiness and fires an **escalating alarm** — built with Python and MediaPipe. Runs **100% locally**, no internet or paid API needed.

---

## 🎬 Demo

> Close your eyes for 2 seconds → alarm fires
> Keep eyes closed → alarm gets faster and louder
> Open eyes → alarm stops instantly

https://github.com/Gorav-a36y/ai-driver-drowsiness-detection/blob/main/demo.mp4
or
https://youtube.com/shorts/7wjkE9DE5iE

---

## 🚨 How The Alarm Works

| Eyes Closed Duration | Alarm Level                 |
| -------------------- | --------------------------- |
| 0 – 2 seconds        | Silent (waiting)            |
| 2 – 5 seconds        | 🔊 Slow beeps — 800Hz       |
| 5 – 10 seconds       | 🔊🔊 Fast beeps — 1200Hz    |
| 10+ seconds          | 🚨 Rapid emergency — 1800Hz |
| Eyes open            | 🔕 Stops instantly          |

---

## 🧠 How It Works (Technical)

```
Camera Frame
     ↓
MediaPipe FaceLandmarker
     ↓
478 Face Landmarks Detected
     ↓
Extract 6 Eye Points (each eye)
     ↓
Calculate EAR (Eye Aspect Ratio)
     ↓
EAR < 0.25 → Eye Closed
     ↓
Closed for 2+ seconds → ALARM 🚨
```

### EAR Formula:

```
EAR = (vertical_1 + vertical_2) / (2 × horizontal)

EAR >= 0.25  →  Eye OPEN  ✅
EAR <  0.25  →  Eye CLOSED ❌
```

---

## 🛠️ Installation

```bash
# Clone the repo
git clone https://github.com/YourUsername/ai-driver-drowsiness-system.git
cd ai-driver-drowsiness-system

# Install dependencies
python -m pip install mediapipe opencv-python numpy
```

---

## ▶️ Run

```bash
python ai_driver_drowsiness_detection.py
```

> On first run, the MediaPipe model (~3MB) will be **auto downloaded** and saved as `face_landmarker.task`. After that it works fully offline.

---

## 📺 What You See On Screen

- 🟢 **Green dots** on eyes → Eyes open
- 🔴 **Red dots** on eyes → Eyes closing
- 📊 **Live EAR values** for left eye, right eye and average
- 🚨 **Red border + alert text** when drowsiness detected
- ⏱️ **Timer** showing how long eyes have been closed
- 📈 **FPS counter** top right

---

## 📋 Requirements

- Python 3.8+
- Webcam (laptop camera works perfectly)
- Windows / Linux / Mac

### Python packages:

```
mediapipe
opencv-python
numpy
```

---

## 🔧 Configuration

You can tune these values at the top of the file:

```python
EAR_THRESHOLD  = 0.25   # sensitivity — lower = harder to trigger
CLOSED_SECONDS = 2.0    # seconds before alarm fires
CAMERA_INDEX   = 0      # 0 = default laptop webcam
SHOW_LANDMARKS = True   # show eye dots on face
```

---

## 🧰 Tech Stack

| Tool                     | Purpose                       |
| ------------------------ | ----------------------------- |
| Python                   | Core language                 |
| MediaPipe FaceLandmarker | 478-point face mesh detection |
| OpenCV                   | Camera access + live drawing  |
| NumPy                    | EAR mathematical calculation  |
| threading.Event          | Non-blocking escalating alarm |
| winsound                 | Windows beep alarm            |

---

## 📂 Project Structure

```
ai-driver-drowsiness-system/
│
├── ai_driver_drowsiness_detection.py   # Main script
├── face_landmarker.task                # MediaPipe model (auto downloaded)
└── README.md
```

---

## 🗺️ Part Of A Bigger Project

This is **Module 2** of a full Smart Traffic & Driver Safety System:

- [x] Object Counter → [See here](https://github.com/YourUsername/smart-traffic-system)
- [x] **Driver Drowsiness Detector** ← You are here
- [ ] Seatbelt Detector _(coming soon)_
- [ ] Traffic Signal Violation Detector _(coming soon)_
- [ ] Combined Web Dashboard _(coming soon)_

---

## 👨‍💻 Author

Built as a real-world computer vision safety project.
If this helped you, please drop a ⭐ — it really motivates!

---

## 📄 License

MIT License — free to use, modify and share.
