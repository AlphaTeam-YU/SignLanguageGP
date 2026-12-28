import re
import urllib.request
from pathlib import Path
from typing import Callable, Iterator, Optional

import cv2
import mediapipe as mp
import numpy as np
import yaml
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Pose indices used by the trimming logic (MediaPipe Pose topology)
_L_WRIST, _R_WRIST, _L_HIP, _R_HIP = 15, 16, 23, 24

DEFAULT_FACE_IDX = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
                    78, 82, 13, 312, 308, 317, 14, 87,
                    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
                    70, 105, 66, 107, 300, 334, 296, 336]


# ---------------------------------------------------------------- pure helpers
def trim_active_segment(seq: np.ndarray, mode: str = "wrist_raised", min_visibility: float = 0.5,
                        margin_frames: int = 3, min_active_frames: int = 5) -> np.ndarray:
    """Drop idle frames at the start/end of a raw (T, 378) sequence.

    mode:
      - "none"          : return seq unchanged
      - "hand_detected" : active = at least one hand detected
      - "wrist_raised"  : active = a wrist is above the hips (hands-down rest pose is inactive);
                          frames where hips are not visible fall back to hand_detected.
    Falls back to the full sequence when fewer than `min_active_frames` are active.
    """
    if mode == "none" or len(seq) == 0:
        return seq
    T = len(seq)
    lh_present = np.any(seq[:, 252:315] != 0, axis=1)
    rh_present = np.any(seq[:, 315:378] != 0, axis=1)
    hand_present = lh_present | rh_present

    if mode == "hand_detected":
        active = hand_present
    elif mode == "wrist_raised":
        pose = seq[:, :132].reshape(T, 33, 4)
        pose_ok = np.any(pose[..., :3] != 0, axis=(1, 2))
        hips_ok = (pose[:, _L_HIP, 3] >= min_visibility) & (pose[:, _R_HIP, 3] >= min_visibility) & pose_ok
        hip_y = 0.5 * (pose[:, _L_HIP, 1] + pose[:, _R_HIP, 1])
        lw_up = (pose[:, _L_WRIST, 3] >= min_visibility) & (pose[:, _L_WRIST, 1] < hip_y)
        rw_up = (pose[:, _R_WRIST, 3] >= min_visibility) & (pose[:, _R_WRIST, 1] < hip_y)
        active = np.where(hips_ok, lw_up | rw_up, hand_present)
    else:
        raise ValueError(f"Unknown trim mode: {mode}")

    idx = np.flatnonzero(active)
    if idx.size < int(min_active_frames):
        return seq
    lo = max(int(idx[0]) - int(margin_frames), 0)
    hi = min(int(idx[-1]) + int(margin_frames), T - 1)
    return seq[lo:hi + 1]


def resample_sequence(seq: np.ndarray, num_frames: int) -> np.ndarray:
    """Pick `num_frames` evenly spaced frames (nearest index; repeats frames if the clip is shorter).

    Nearest-frame (not interpolation) keeps 'missing = all zeros' semantics intact.
    """
    idx = np.linspace(0, len(seq) - 1, num_frames).round().astype(int)
    return seq[idx]


def select_key_frames(seq: np.ndarray, k: int = 9) -> np.ndarray:
    """Pick the `k` most informative frames of a (T, 378) raw sequence, in temporal order.

    Frames are chosen at equal steps of *cumulative hand/wrist motion* (arc length), so fast,
    information-rich parts of the sign get more frames than pauses. First and last frames
    are always kept. If there is no motion (or T <= k) it falls back to even spacing.
    Output frames are real frames (no interpolation), so 'missing = zeros' stays intact.
    """
    T = len(seq)
    if T <= k:
        return resample_sequence(seq, k)

    pose = seq[:, :132].reshape(T, 33, 4)
    parts = [pose[:, _L_WRIST, :3], pose[:, _R_WRIST, :3]]
    present = [np.ones(T, bool), np.ones(T, bool)]
    for lo in (252, 315):  # left / right hand, 21 points * xyz
        parts.append(seq[:, lo:lo + 63])
        present.append(np.any(seq[:, lo:lo + 63] != 0, axis=1))

    motion = np.zeros(T - 1, dtype=np.float64)
    for block, ok in zip(parts, present):
        valid = ok[1:] & ok[:-1]          # ignore jumps caused by a hand appearing/disappearing
        d = np.linalg.norm(np.diff(block, axis=0), axis=1)
        motion += np.where(valid, d, 0.0)

    cum = np.concatenate([[0.0], np.cumsum(motion)])
    if cum[-1] <= 1e-9:
        return resample_sequence(seq, k)

    targets = np.linspace(0.0, cum[-1], k)
    idx = np.searchsorted(cum, targets, side="left").clip(0, T - 1)
    idx[0], idx[-1] = 0, T - 1
    idx = np.maximum.accumulate(idx)

    # make indices unique (long pauses can map several targets to the same frame)
    used = set()
    for i in range(k):
        j = int(idx[i])
        while j in used and j < T - 1:
            j += 1
        while j in used and j > 0:
            j -= 1
        used.add(j)
        idx[i] = j
    return seq[np.sort(idx)]


class _SolutionsHolistic:
    """Adapter over the classic `mp.solutions.holistic` API (mediapipe<=0.10.14; bundled models, no download)."""

    def __init__(self, model_complexity: int = 1):
        self._h = mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=model_complexity,
            refine_face_landmarks=False, enable_segmentation=False)

    def detect_for_video(self, mp_image, timestamp_ms):
        return self._h.process(mp_image.numpy_view())

    def close(self):
        self._h.close()


# ------------------------------------------------------------------ extractor
class WordLandmarkExtractor:
    DEFAULT_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
        "holistic_landmarker/float16/latest/holistic_landmarker.task"
    )

    def __init__(self,
                 config_path: str = "configs/words.yaml",
                 num_frames: Optional[int] = None,
                 model_complexity: Optional[int] = None,
                 model_asset_path: str = "/content/holistic_landmarker.task",
                 landmarker_factory: Optional[Callable[[], object]] = None):
        cfg_file = Path(config_path)
        full_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        data_cfg = full_cfg.get("data", {})
        ext_cfg = full_cfg.get("extraction", {})
        self.trim_cfg = full_cfg.get("trim", {}) or {}
        ds_cfg = full_cfg.get("dataset", {}) or {}

        self.num_frames = int(num_frames if num_frames is not None else data_cfg.get("num_frames", 50))
        self.model_complexity = int(
            model_complexity if model_complexity is not None else ext_cfg.get("model_complexity", 1))
        self.num_pose = int(ext_cfg.get("pose_landmarks", 33))
        self.num_hand = int(ext_cfg.get("hand_landmarks", 21))
        self.face_indices = list(ext_cfg.get("face_indices") or DEFAULT_FACE_IDX)
        self.num_face = len(self.face_indices)
        self.frame_selection = ext_cfg.get("frame_selection", "motion")  # motion | uniform
        self.backend = ext_cfg.get("backend", "auto")  # auto | solutions | tasks
        self.max_side = ext_cfg.get("max_side", 640)
        self.frame_stride = max(int(ext_cfg.get("frame_stride", 1)), 1)
        self.video_exts = {e.lower() for e in ds_cfg.get("video_exts", [".mp4", ".avi", ".mov", ".mkv", ".webm"])}
        self.frame_exts = {e.lower() for e in ds_cfg.get("frame_exts", [".jpg", ".jpeg", ".png", ".bmp"])}

        self.model_path = Path(ext_cfg.get("model_asset_path", model_asset_path))
        self.model_url = ext_cfg.get("model_url", self.DEFAULT_MODEL_URL)
        self._factory = landmarker_factory
        self.landmarker = None

    # ----------------------------------------------------------- landmarker
    def _new_landmarker(self):
        if self._factory is not None:
            return self._factory()
        backend = self.backend
        if backend == "auto":
            backend = "solutions" if hasattr(mp, "solutions") else "tasks"
        if backend == "solutions":
            if not hasattr(mp, "solutions"):
                raise RuntimeError("mp.solutions not found. Install: pip install mediapipe==0.10.14")
            return _SolutionsHolistic(self.model_complexity)
        if not hasattr(vision, "HolisticLandmarker"):
            raise RuntimeError("This mediapipe has neither mp.solutions nor HolisticLandmarker. "
                               "Install: pip install mediapipe==0.10.14")
        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(self.model_url, self.model_path)
        options = vision.HolisticLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
        )
        return vision.HolisticLandmarker.create_from_options(options)

    # ---------------------------------------------------------- landmarks
    @staticmethod
    def _points(landmarks):
        if not landmarks:
            return []
        if hasattr(landmarks, "landmark"):
            return landmarks.landmark
        if isinstance(landmarks[0], (list, tuple)):
            return landmarks[0]
        return landmarks

    def extract_landmarks(self, results):
        pose = np.zeros(self.num_pose * 4, dtype=np.float32)
        face = np.zeros(self.num_face * 3, dtype=np.float32)
        left_hand = np.zeros(self.num_hand * 3, dtype=np.float32)
        right_hand = np.zeros(self.num_hand * 3, dtype=np.float32)

        pose_pts = self._points(results.pose_landmarks)
        if pose_pts:
            pose = np.array([v for lm in pose_pts for v in (lm.x, lm.y, lm.z, lm.visibility)],
                            dtype=np.float32)

        face_pts = self._points(results.face_landmarks)
        if face_pts:
            n = len(face_pts)
            face = np.array([v for i in self.face_indices if i < n
                             for v in (face_pts[i].x, face_pts[i].y, face_pts[i].z)], dtype=np.float32)
            if face.size != self.num_face * 3:  # mesh shorter than expected -> treat as missing
                face = np.zeros(self.num_face * 3, dtype=np.float32)

        lh_pts = self._points(results.left_hand_landmarks)
        if lh_pts:
            left_hand = np.array([v for lm in lh_pts for v in (lm.x, lm.y, lm.z)], dtype=np.float32)

        rh_pts = self._points(results.right_hand_landmarks)
        if rh_pts:
            right_hand = np.array([v for lm in rh_pts for v in (lm.x, lm.y, lm.z)], dtype=np.float32)

        return np.concatenate([pose, face, left_hand, right_hand])

    # --------------------------------------------------------------- frames
    def _resize(self, frame):
        if not self.max_side:
            return frame
        h, w = frame.shape[:2]
        s = float(self.max_side) / max(h, w)
        if s < 1.0:
            frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        return frame

    def _iter_frames(self, path: str) -> Iterator[tuple[int, np.ndarray, float]]:
        """Yield (frame_index, BGR frame, fps) sequentially. Works for a video file or a folder of frames."""
        p = Path(path)
        if p.is_dir():
            files = sorted((f for f in p.iterdir() if f.suffix.lower() in self.frame_exts),
                           key=lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", f.name)])
            if not files:
                raise ValueError(f"No frames in folder: {path}")
            for i, f in enumerate(files):
                if i % self.frame_stride:
                    continue
                img = cv2.imread(str(f))
                if img is None:
                    raise ValueError(f"Cannot read frame {f}")
                yield i, img, 30.0
            return

        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(fps) if fps and fps > 1 else 30.0
        try:
            i = 0
            while True:
                if i % self.frame_stride:
                    if not cap.grab():
                        break
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    yield i, frame, fps
                i += 1
        finally:
            cap.release()

    # ---------------------------------------------------------------- public
    def process_video_raw(self, path: str) -> np.ndarray:
        """All (strided) frames of a clip -> (T, 378) raw landmarks, no trimming/resampling."""
        landmarker = self._new_landmarker()
        seq = []
        last_ts = -1
        try:
            for i, frame, fps in self._iter_frames(path):
                rgb = cv2.cvtColor(self._resize(frame), cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = max(int(i * 1000.0 / fps), last_ts + 1)  # timestamps must strictly increase
                last_ts = ts
                seq.append(self.extract_landmarks(landmarker.detect_for_video(mp_image, ts)))
        finally:
            landmarker.close()
        if not seq:
            raise ValueError(f"No frames decoded: {path}")
        return np.asarray(seq, dtype=np.float32)

    def process_video(self, path: str) -> np.ndarray:
        """Clip -> trimmed to the signing segment -> resampled to (num_frames, 378)."""
        raw = self.process_video_raw(path)
        trimmed = trim_active_segment(
            raw,
            mode=self.trim_cfg.get("mode", "wrist_raised"),
            min_visibility=float(self.trim_cfg.get("min_visibility", 0.5)),
            margin_frames=int(self.trim_cfg.get("margin_frames", 3)),
            min_active_frames=int(self.trim_cfg.get("min_active_frames", 5)),
        )
        if self.frame_selection == "motion":
            return select_key_frames(trimmed, self.num_frames)
        return resample_sequence(trimmed, self.num_frames)

    def close(self):
        """Kept for API compatibility; landmarkers are created/closed per clip."""
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
