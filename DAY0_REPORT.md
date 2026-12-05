# Day 0 Baseline Stabilization & Verification Report

## 1. Executive Status

- **Overall Verdict:** **PASS**
- **Branch:** `chore/day0-baseline` (branched from `main`; `main` untouched, nothing pushed to GitHub)
- **Baseline Commit:** `2105187` (`chore(day0): stabilize baseline env, gitignore, archive, and v1.0 runner`)
- **Python Runtime:** `Python 3.10.11` (`C:\Users\User\AppData\Local\Programs\Python\Python310\python.exe`) isolated in `.\.venv\`

---

## 2. Environment & Dependency Matrix

### Detected Python Interpreters

| Source | Path | Version | Status |
| :--- | :--- | :--- | :--- |
| `py -0p` (default) | `C:\Python314\python.exe` | 3.14.x | Not used (Guardrail #4) |
| `py -0p` | `C:\Python313\python.exe` | 3.13.x | Not used |
| Local AppData | `C:\Users\User\AppData\Local\Programs\Python\Python310\python.exe` | **3.10.11** | **Used to create `.venv`** |
| Local AppData | `C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe` | 3.11.x | Not used |
| External `OpenCV\venv` | `C:\Users\User\Desktop\OpenCV\venv\Scripts\python.exe` | N/A | **Not found** on disk |
| Existing repo `venv/` | `.\venv\Scripts\python.exe` | 3.10.11 | Read-only baseline reference |

### Package Versions (`.\venv` Baseline vs. New `.\.venv` + `requirements.txt`)

| Package | Existing `.\venv` (Read-Only) | New `.\.venv` (`requirements.txt`) | Notes |
| :--- | :--- | :--- | :--- |
| `mediapipe` | `0.10.14` | `0.10.18` | `0.10.14` is no longer available on PyPI for `cp310-win_amd64`; `0.10.18` is the closest 0.10.x release and preserves `mp.solutions.face_mesh` |
| `opencv-python` | `4.11.0.86` | `4.11.0.86` | Exact match |
| `scikit-learn` | `1.7.2` | `1.7.2` | Exact match |
| `xgboost` | `3.2.0` | `3.2.0` | Exact match |
| `joblib` | `1.5.3` | `1.5.3` | Exact match |
| `numpy` | `1.26.4` | `1.26.4` | Exact match |
| `pandas` | `2.3.3` | `2.3.3` | Exact match |
| `protobuf` | `4.25.8` | `4.25.8` | Exact match |
| `matplotlib` | `3.10.8` | `3.10.8` | Exact match |
| `ipykernel` | `7.2.0` | `7.2.0` | Exact match |

---

## 3. Model Integrity Audit

Both baseline `.pkl` files were verified read-only (never modified, retrained, or re-saved):

| Model | File Path | Size (Bytes) | Load Status | Warnings | Dummy Input Shape | Dummy Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Random Forest (`RandomForestClassifier`) | `RandomForest/Random_forest_focus_model.pkl` | `9,151,953` | PASS | `0` (`InconsistentVersionWarning`: none) | `(1, 1434)` | `pred=4`, `proba shape=(1, 5)` |
| XGBoost (`XGBClassifier`) | `XGBOOST/XGBoost_focus_model.pkl` | `1,454,802` | PASS | `0` | `(1, 1434)` | `pred=4`, `proba shape=(1, 5)` |

---

## 4. Week-1 Readiness Probe

- **`mediapipe.tasks.python.vision.FaceLandmarker`:** **Available (`[PASS]`)** in `mediapipe==0.10.18`.
  Member A can build against the MediaPipe Tasks `FaceLandmarker` API directly inside this pinned Python 3.10.11 environment without upgrading MediaPipe.

---

## 5. Repository Changes Log

- **Created:**
  - `requirements.txt` — Pinned v1.0 runtime + notebook kernel dependencies (`mediapipe==0.10.18`, `opencv-python==4.11.0.86`, `scikit-learn==1.7.2`, `xgboost==3.2.0`, `joblib==1.5.3`, `numpy==1.26.4`, `pandas==2.3.3`, `protobuf==4.25.8`, `matplotlib==3.10.8`, `ipykernel==7.2.0`).
  - `verify_before_day1.py` — Pre-flight health check for Python 3.10.x, core imports, RF/XGB model deserialization & dummy inference, MediaPipe `FaceMesh`, `FaceLandmarker` probe, and non-blocking webcam probe.
  - `run_v1.py` — Path-safe v1.0 CLI entrypoint supporting `--model rf|xgb` and `--smoke-test`, 478-landmark nose-tip zero-centering + inter-ocular normalization, 70% confidence gate, `Not Present` state handling, elapsed-time tracking, and `reports/report_YYYYMMDD_HHMMSS.json` export.
  - `.venv/` — Fresh local Python 3.10.11 virtual environment (gitignored).
  - `DAY0_REPORT.md` — This report.
- **Modified:**
  - `.gitignore` — Added `.venv/`, `reports/`, fixed `.env/` -> `.env` and `*.env`, and whitelisted `!RandomForest/Random_forest_focus_model.pkl` and `!XGBOOST/XGBoost_focus_model.pkl` while keeping `*.pkl` ignored.
  - `README.md` — Appended the **Day 0 Teammate Setup & Verification** section (existing content preserved).
- **Moved via `git mv` to `archive/experiments/`:**
  - `OpenCV_learning.ipynb` -> `archive/experiments/OpenCV_learning.ipynb`
  - `face_detector.ipynb` -> `archive/experiments/face_detector.ipynb`
  - `Detection_using_PretrainedModel.ipynb` -> `archive/experiments/Detection_using_PretrainedModel.ipynb`
  - `Testing_mediaPipe.ipynb` -> `archive/experiments/Testing_mediaPipe.ipynb`
  - `testing_cells.ipynb` -> `archive/experiments/testing_cells.ipynb`
- **Tracked Baseline Models (Newly Staged via `.gitignore` Whitelist):**
  - `RandomForest/Random_forest_focus_model.pkl`
  - `XGBOOST/XGBoost_focus_model.pkl`

---

## 6. Automated Test Outputs

### `.\.venv\Scripts\python.exe verify_before_day1.py`

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
W0000 00:00:1796479216.959824    3264 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
W0000 00:00:1796479216.976789   13192 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
[PASS] Python version: 3.10.11
[PASS] Import cv2: 4.11.0
[PASS] Import mediapipe: 0.10.18
[PASS] Import joblib: 1.5.3
[PASS] Import sklearn: 1.7.2
[PASS] Import xgboost: 3.2.0
[PASS] Import numpy: 1.26.4
[PASS] Import pandas: 2.3.3
[PASS] Import matplotlib: 3.10.8
[PASS] Random Forest loaded cleanly (Random_forest_focus_model.pkl); dummy pred=4, proba shape=(1, 5)
[PASS] XGBoost loaded cleanly (XGBoost_focus_model.pkl); dummy pred=4, proba shape=(1, 5)
[PASS] MediaPipe legacy mp.solutions.face_mesh.FaceMesh(refine_landmarks=True) initialized
[PASS] MediaPipe Tasks FaceLandmarker is importable (Week-1 ready)
[WARN] Webcam unavailable (cv2.VideoCapture(0) did not open)

PRE-FLIGHT CHECK PASSED: All required Day 0 checks succeeded.
```

### `.\.venv\Scripts\python.exe run_v1.py --smoke-test` & `--model xgb --smoke-test`

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
W0000 00:00:1796479216.898630   25804 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
W0000 00:00:1796479216.909140   15896 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
[PASS] Smoke test succeeded for model=rf (Random_forest_focus_model.pkl)
       Normalized shape : (1, 1434)
       Predicted state  : Focused (prob=0.3800, gated=False)
       JSON report bytes: 288
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
W0000 00:00:1796479219.821308   24360 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
W0000 00:00:1796479219.833883   16496 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
[PASS] Smoke test succeeded for model=xgb (XGBoost_focus_model.pkl)
       Normalized shape : (1, 1434)
       Predicted state  : Drowsy (prob=0.8907, gated=True)
       JSON report bytes: 287
```

---

## 7. Issues, Warnings & Recommendations

1. **`mediapipe==0.10.14` Unavailable on PyPI:** `0.10.14` is no longer hosted for `cp310-win_amd64` on PyPI, so `requirements.txt` pins `mediapipe==0.10.18`. All legacy `FaceMesh` and Tasks `FaceLandmarker` checks pass on `0.10.18`.
2. **External `C:\Users\User\Desktop\OpenCV\venv` Not Found:** The existing repository-local `.\venv` (Python 3.10.11) provided the exact working package baseline.
3. **`py -3.10` Launcher Registration:** `py -0p` on this machine only lists Python 3.13 and 3.14; Python 3.10.11 is installed at `C:\Users\User\AppData\Local\Programs\Python\Python310\python.exe`. Teammates whose `py` launcher includes 3.10 can use `py -3.10 -m venv .venv`; otherwise invoke their Python 3.10 executable directly.
4. **Webcam Probe `[WARN]`:** `cv2.VideoCapture(0)` did not open during the automated sandboxed check (expected when no camera is attached or accessible in the automated environment). Manual live-webcam verification is recommended before merging.
5. **Notebook Timing Bug (Preserved, Not Altered per Guardrail #3):** In `RandomForest/productivity_tool.ipynb`, `last_frame_time` is initialized once before the loop and never updated per frame. `run_v1.py` fixes this with per-frame `dt = now - last_t` tracking while leaving the original notebook untouched.

---

## 8. User Sign-Off Commands

Run these commands in PowerShell when ready to verify the live webcam and promote `chore/day0-baseline` to `main`:

```powershell
# 1. Manual live webcam test (press 'q' to quit and generate a report in reports/)
.\.venv\Scripts\python.exe run_v1.py

# 2. Merge chore/day0-baseline into main, tag v1.0-baseline, and push to GitHub
git checkout main
git merge --no-ff chore/day0-baseline -m "Merge chore/day0-baseline: Day 0 stabilization"
git tag v1.0-baseline
git push origin main --tags
```
