
from pathlib import Path
import sys
import tempfile
import threading
import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
KIT_DIR = BASE_DIR / "words_numbers_kit"
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from hybrid_inference import AR_LABELS, BONES, HybridPredictor, load_from_project  # noqa: E402
from predict import Recognizer  # noqa: E402

LETTERS_LOCK = threading.Lock()
WORDS_LOCK = threading.Lock()


@st.cache_resource
def load_letters_shared(project_dir: str):
    pred = load_from_project(project_dir, use_crop=True, cnn_fallback_when_no_hand=False, smooth=0.5)
    return pred.cnn, pred.mlp, pred.scaler, pred.classes, pred.detector, pred.w


def get_session_letters_predictor(project_dir: str) -> HybridPredictor:
    key = f"hybrid_predictor::{project_dir}"
    if key not in st.session_state:
        cnn, mlp, scaler, classes, detector, w = load_letters_shared(project_dir)
        st.session_state[key] = HybridPredictor(
            w=w,
            use_crop=True,
            cnn_fallback_when_no_hand=False,
            smooth=0.5,
            detector=detector,
            cnn=cnn,
            mlp=mlp,
            scaler=scaler,
            classes=classes,
        )
    return st.session_state[key]


def predict_letter_rgb(project_dir: str, rgb: np.ndarray, top: int = 3) -> dict:
    predictor = get_session_letters_predictor(project_dir)
    rgb_clean = np.ascontiguousarray(rgb, dtype=np.uint8)
    with LETTERS_LOCK:
        return predictor.predict(rgb_clean, top=top)


def reset_letter_session(project_dir: str) -> None:
    key = f"hybrid_predictor::{project_dir}"
    if key in st.session_state:
        with LETTERS_LOCK:
            st.session_state[key].reset()


@st.cache_resource
def load_words_recognizer(weights_path: str, labels_path: str | None) -> Recognizer:
    return Recognizer(weights=weights_path, labels=labels_path)


def predict_word_video(uploaded_file, weights_path: Path, labels_path: Path | None, k: int = 5):
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = Path(tmp.name)
    try:
        rec = load_words_recognizer(
            str(weights_path),
            str(labels_path) if labels_path and labels_path.exists() else None,
        )
        with WORDS_LOCK:
            return rec.predict(str(tmp_path), k=k)
    finally:
        tmp_path.unlink(missing_ok=True)