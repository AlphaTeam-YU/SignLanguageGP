
from typing import Any, Dict, List, Optional


DEFAULT_LABELS = {
    0: "مرحباً",
    1: "شكراً",
    2: "نعم",
    3: "لا",
    4: "مساعدة",
}


def load_model(weights_path: Optional[str] = None, device: str = "cpu") -> Dict[str, Any]:
    """Placeholder loader until the final ArSL model is chosen."""
    return {
        "mode": "mock",
        "weights_path": weights_path,
        "device": device,
        "loaded": True,
    }


def predict_window(
    model: Any,
    frames_buffer: List[Any],
    labels_map: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Dummy predictor returning a fixed structure for UI and camera wiring."""
    labels = labels_map or DEFAULT_LABELS
    frames_count = len(frames_buffer) if frames_buffer is not None else 0

    if frames_count == 0:
        return {
            "label_ar": "بانتظار الحركة...",
            "class_id": -1,
            "confidence": 0.0,
            "top3": [],
            "frames_used": 0,
        }

    top3 = [
        {"label_ar": labels.get(0, "مرحباً"), "confidence": 0.72},
        {"label_ar": labels.get(1, "شكراً"), "confidence": 0.18},
        {"label_ar": labels.get(2, "نعم"), "confidence": 0.10},
    ]

    return {
        "label_ar": top3[0]["label_ar"],
        "class_id": 0,
        "confidence": top3[0]["confidence"],
        "top3": top3,
        "frames_used": frames_count,
    }