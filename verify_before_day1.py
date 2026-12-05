"""Pre-flight Day 0 health check for the AI-Powered Productivity Tracker."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
RF_MODEL_PATH = ROOT_DIR / "RandomForest" / "Random_forest_focus_model.pkl"
XGB_MODEL_PATH = ROOT_DIR / "XGBOOST" / "XGBoost_focus_model.pkl"
EXPECTED_FEATURES = 1434
EXPECTED_CLASSES = 5


def main() -> int:
    failures: list[str] = []

    # 1. Python Version Check
    ver = sys.version_info
    if ver.major == 3 and ver.minor == 10:
        print(f"[PASS] Python version: {ver.major}.{ver.minor}.{ver.micro}")
    else:
        msg = f"Python 3.10.x required, found {ver.major}.{ver.minor}.{ver.micro}"
        print(f"[FAIL] {msg}")
        failures.append(msg)

    # 2. Core Dependency Import Check
    imports: dict[str, object] = {}
    for mod_name in (
        "cv2",
        "mediapipe",
        "joblib",
        "sklearn",
        "xgboost",
        "numpy",
        "pandas",
        "matplotlib",
    ):
        try:
            mod = __import__(mod_name)
            imports[mod_name] = mod
            print(f"[PASS] Import {mod_name}: {getattr(mod, '__version__', 'unknown')}")
        except Exception as exc:
            msg = f"Failed to import {mod_name}: {exc}"
            print(f"[FAIL] {msg}")
            failures.append(msg)

    if failures:
        print("\nSummary: Required dependencies missing; aborting remaining checks.")
        return 1

    joblib = imports["joblib"]
    np = imports["numpy"]
    mp = imports["mediapipe"]
    cv2 = imports["cv2"]

    # 3. Random Forest Model Deserialization & Inference Check
    try:
        if not RF_MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing model file: {RF_MODEL_PATH}")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rf_model = joblib.load(RF_MODEL_PATH)

        inconsistent = [
            w for w in caught if w.category.__name__ == "InconsistentVersionWarning"
        ]
        if inconsistent:
            raise RuntimeError(
                f"InconsistentVersionWarning loading RF model: {inconsistent[0].message}"
            )

        dummy = np.zeros((1, EXPECTED_FEATURES), dtype=np.float64)
        rf_pred = rf_model.predict(dummy)
        rf_proba = rf_model.predict_proba(dummy)
        if rf_proba.shape != (1, EXPECTED_CLASSES):
            raise ValueError(
                f"Expected RF proba shape (1, {EXPECTED_CLASSES}), got {rf_proba.shape}"
            )
        print(
            f"[PASS] Random Forest loaded cleanly ({RF_MODEL_PATH.name}); "
            f"dummy pred={int(rf_pred[0])}, proba shape={rf_proba.shape}"
        )
    except Exception as exc:
        msg = f"Random Forest check failed: {exc}"
        print(f"[FAIL] {msg}")
        failures.append(msg)

    # 4. XGBoost Model Deserialization & Inference Check
    try:
        if not XGB_MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing model file: {XGB_MODEL_PATH}")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xgb_model = joblib.load(XGB_MODEL_PATH)

        if caught:
            for w in caught:
                print(f"[WARN] XGBoost load warning ({w.category.__name__}): {w.message}")

        dummy = np.zeros((1, EXPECTED_FEATURES), dtype=np.float32)
        xgb_pred = xgb_model.predict(dummy)
        xgb_proba = xgb_model.predict_proba(dummy)
        if xgb_proba.shape != (1, EXPECTED_CLASSES):
            raise ValueError(
                f"Expected XGB proba shape (1, {EXPECTED_CLASSES}), got {xgb_proba.shape}"
            )
        print(
            f"[PASS] XGBoost loaded cleanly ({XGB_MODEL_PATH.name}); "
            f"dummy pred={int(xgb_pred[0])}, proba shape={xgb_proba.shape}"
        )
    except Exception as exc:
        msg = f"XGBoost check failed: {exc}"
        print(f"[FAIL] {msg}")
        failures.append(msg)

    # 5. MediaPipe Legacy FaceMesh Check
    face_mesh = None
    try:
        face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
        print("[PASS] MediaPipe legacy mp.solutions.face_mesh.FaceMesh(refine_landmarks=True) initialized")
    except Exception as exc:
        msg = f"MediaPipe FaceMesh initialization failed: {exc}"
        print(f"[FAIL] {msg}")
        failures.append(msg)
    finally:
        if face_mesh is not None:
            face_mesh.close()

    # 6. MediaPipe Tasks FaceLandmarker Availability Probe (Informational / Non-Blocking)
    try:
        from mediapipe.tasks.python.vision import FaceLandmarker  # noqa: F401

        print("[PASS] MediaPipe Tasks FaceLandmarker is importable (Week-1 ready)")
    except Exception as exc:
        print(f"[WARN] MediaPipe Tasks FaceLandmarker not available: {exc}")

    # 7. Webcam Probe (Non-Blocking)
    cap = None
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"[PASS] Webcam probe succeeded: frame shape={frame.shape}")
            else:
                print("[WARN] Webcam opened but failed to read frame (busy or no signal)")
        else:
            print("[WARN] Webcam unavailable (cv2.VideoCapture(0) did not open)")
    except Exception as exc:
        print(f"[WARN] Webcam probe exception: {exc}")
    finally:
        if cap is not None:
            cap.release()

    if failures:
        print(f"\nPRE-FLIGHT CHECK FAILED ({len(failures)} required check(s) failed).")
        return 1

    print("\nPRE-FLIGHT CHECK PASSED: All required Day 0 checks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
