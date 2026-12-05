"""Path-safe v1.0 entrypoint for the AI-Powered Productivity Tracker."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2 as cv
import joblib
import mediapipe as mp
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATHS = {
    "rf": ROOT_DIR / "RandomForest" / "Random_forest_focus_model.pkl",
    "xgb": ROOT_DIR / "XGBOOST" / "XGBoost_focus_model.pkl",
}
REPORTS_DIR = ROOT_DIR / "reports"

CLASSES = {
    0: "Focused",
    1: "Head Turned",
    2: "Looking Down",
    3: "Eyes Distracted",
    4: "Drowsy",
}
NOT_PRESENT_STATE = "Not Present"
CONFIDENCE_THRESHOLD = 0.70


def normalize_landmarks(landmarks_flat: list[float] | np.ndarray) -> np.ndarray | None:
    """Zero-center at nose tip (#4) and scale by inter-ocular distance (#33, #263)."""
    landmarks = np.asarray(landmarks_flat, dtype=np.float64).reshape(-1, 3)
    if landmarks.shape[0] < 478:
        return None
    nose = landmarks[4]
    centered = landmarks - nose
    dist = float(np.linalg.norm(centered[33] - centered[263]))
    if dist <= 1e-9:
        return None
    normalized = centered / dist
    return normalized.flatten().reshape(1, -1)


def apply_confidence_gate(
    probabilities: np.ndarray,
    previous_state: str,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[str, float, bool]:
    """Return (next_state, max_prob, accepted) using the 70% confidence gate."""
    max_prob = float(np.max(probabilities))
    pred_idx = int(np.argmax(probabilities))
    if max_prob >= threshold:
        return CLASSES[pred_idx], max_prob, True
    return previous_state, max_prob, False


def build_report(
    session_start: datetime,
    stats: dict[str, float],
    model_key: str,
) -> dict[str, object]:
    """Build the session analytics JSON payload."""
    total_time = sum(stats.values())
    focused_time = stats.get("Focused", 0.0)
    productivity_score = (focused_time / total_time) * 100.0 if total_time > 0 else 0.0
    return {
        "session_date": session_start.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_key,
        "duration_minutes": round(total_time / 60.0, 4),
        "focus_percentage": round(productivity_score, 2),
        "state_time_seconds": {k: round(v, 2) for k, v in stats.items()},
    }


def run_smoke_test(model_key: str) -> int:
    """Run headless end-to-end verification without opening a webcam or GUI window."""
    model_path = MODEL_PATHS[model_key]
    if not model_path.is_file():
        print(f"[FAIL] Model file not found: {model_path}")
        return 1

    model = joblib.load(model_path)
    face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
    try:
        # Synthetic 478-landmark face with non-zero inter-ocular distance
        rng = np.random.default_rng(seed=42)
        synthetic = rng.normal(loc=0.5, scale=0.05, size=(478, 3))
        synthetic[4] = np.array([0.5, 0.5, 0.0])
        synthetic[33] = np.array([0.4, 0.4, 0.0])
        synthetic[263] = np.array([0.6, 0.4, 0.0])

        features = normalize_landmarks(synthetic.flatten())
        if features is None or features.shape != (1, 1434):
            print(f"[FAIL] Unexpected normalized feature shape: {None if features is None else features.shape}")
            return 1

        probas = model.predict_proba(features)[0]
        state, max_prob, accepted = apply_confidence_gate(probas, previous_state="Focused")

        # Verify confidence gate behavior on low-confidence uniform probabilities
        low_conf = np.full((5,), 0.20)
        held_state, _, low_accepted = apply_confidence_gate(low_conf, previous_state="Focused")
        if held_state != "Focused" or low_accepted:
            print("[FAIL] Confidence gate failed to hold previous state below threshold")
            return 1

        stats = {k: 0.0 for k in [*CLASSES.values(), NOT_PRESENT_STATE]}
        stats[state] += 1.5
        report = build_report(datetime.now(), stats, model_key)
        serialized = json.dumps(report, indent=2)

        print(f"[PASS] Smoke test succeeded for model={model_key} ({model_path.name})")
        print(f"       Normalized shape : {features.shape}")
        print(f"       Predicted state  : {state} (prob={max_prob:.4f}, gated={accepted})")
        print(f"       JSON report bytes: {len(serialized)}")
        return 0
    finally:
        face_mesh.close()


def run_live(model_key: str) -> int:
    """Run the real-time webcam productivity tracker."""
    model_path = MODEL_PATHS[model_key]
    if not model_path.is_file():
        print(f"[FAIL] Model file not found: {model_path}")
        return 1

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(model_path)
    face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
    cap = cv.VideoCapture(0)

    stats = {k: 0.0 for k in [*CLASSES.values(), NOT_PRESENT_STATE]}
    session_start = datetime.now()
    current_status = "Focused"
    last_t = time.time()

    try:
        if not cap.isOpened():
            print("[FAIL] Unable to open webcam (cv2.VideoCapture(0)).")
            return 1

        print(f"Starting AI Productivity Tracker (model={model_key}). Press 'q' to quit.")
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            now = time.time()
            dt = max(0.0, now - last_t)
            last_t = now

            frame = cv.flip(frame, 1)
            rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            display_prob = 0.0
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                raw_landmarks = []
                for lm in face_landmarks.landmark:
                    raw_landmarks.extend([lm.x, lm.y, lm.z])

                norm_features = normalize_landmarks(raw_landmarks)
                if norm_features is not None:
                    probabilities = model.predict_proba(norm_features)[0]
                    prev = "Focused" if current_status == NOT_PRESENT_STATE else current_status
                    current_status, display_prob, _ = apply_confidence_gate(probabilities, prev)
            else:
                current_status = NOT_PRESENT_STATE

            stats[current_status] += dt

            color = (0, 255, 0) if current_status == "Focused" else (0, 0, 255)
            label = (
                f"{current_status} ({display_prob:.2f})"
                if current_status != NOT_PRESENT_STATE
                else NOT_PRESENT_STATE
            )
            cv.putText(
                frame,
                label,
                (10, 35),
                cv.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
            )

            cv.imshow("AI Productivity Tracker v1.0", frame)
            if cv.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        face_mesh.close()
        cv.destroyAllWindows()

    report = build_report(session_start, stats, model_key)
    report_path = REPORTS_DIR / f"report_{session_start.strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")

    print(f"\nSession Complete! Report saved to {report_path}")
    print(f"Final Productivity Score: {report['focus_percentage']}%")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the v1.0 AI-Powered Productivity Tracker."
    )
    parser.add_argument(
        "--model",
        choices=("rf", "xgb"),
        default="rf",
        help="Baseline model to use: 'rf' (Random Forest, default) or 'xgb' (XGBoost).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run headless end-to-end verification without opening a webcam or GUI window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        return run_smoke_test(args.model)
    return run_live(args.model)


if __name__ == "__main__":
    raise SystemExit(main())
