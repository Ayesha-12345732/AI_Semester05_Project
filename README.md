# AI-Powered Productivity Tracker 🚀

A real-time behavioral analytics tool that uses Computer Vision and Machine Learning to track focus, detect drowsiness, and generate detailed productivity reports.

## 🧠 Project Overview
This project transforms a standard webcam feed into a productivity engine. By analyzing 478 3D facial landmarks, the system distinguishes between deep work and various distractions (looking down, head turned, drowsiness) to help users optimize their "flow state."

## 🛠️ Tech Stack
- **Languages:** Python
- **Computer Vision:** MediaPipe (Face Mesh), OpenCV
- **Machine Learning:** Scikit-learn (Random Forest), XGBoost
- **Data:** NumPy, Pandas, JSON

## ✨ Key Features
- **478 3D Landmark Extraction:** High-fidelity tracking of facial biomechanics.
- **Geometric Normalization:** Uses zero-centering and scale invariance to ensure accuracy regardless of camera distance or lighting.
- **70% Confidence Gate:** Logic layer that prevents "flickering" by requiring high model certainty before changing states.
- **Automated Analytics:** Generates session-based JSON reports calculating a final Productivity Score.

## 📊 Productivity Logic
The system calculates your efficiency using the following formula:

$$Productivity\ Score = \left( \frac{Time\ Spent\ Focused}{Total\ Session\ Time} \right) \times 100$$

---

## 🚀 Day 0 Teammate Setup & Verification

> **Requirement:** **Python 3.10.x** (3.10.11 recommended). Do **not** use Python 3.13/3.14, as MediaPipe and the pinned v1.0 baseline models require Python 3.10.

Run the following commands in **Windows PowerShell**:

### 1. Clone the repository
```powershell
git clone <your-repo-url>
cd AI_Project_Semester05
```

### 2. Create a Python 3.10 `.venv` and install pinned dependencies
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 3. Run the pre-flight health check
```powershell
.\.venv\Scripts\python.exe verify_before_day1.py
```

### 4. Run the v1.0 Productivity Tracker
```powershell
# Default (Random Forest)
.\.venv\Scripts\python.exe run_v1.py

# Or with XGBoost
.\.venv\Scripts\python.exe run_v1.py --model xgb

# Headless smoke test (no webcam required)
.\.venv\Scripts\python.exe run_v1.py --smoke-test
```