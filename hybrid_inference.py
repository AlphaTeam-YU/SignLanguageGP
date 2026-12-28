"""
hybrid_inference.py
===================
One-file inference pipeline for the Arabic Sign Language LETTERS model (31 sign classes). Words and numbers use other models.
It is a faithful copy of the code that was validated in notebooks 11 (hybrid) and 12 (live demo).
DO NOT "improve" the preprocessing: the models were trained with exactly these steps.

Per frame:
  1. pad the RGB frame to a square (black borders), resize to 128x128      -> `small`
  2. MediaPipe HandLandmarker on `small` (upsampled to 256, retry with a black border)  -> 21 image + 21 world landmarks
  3. no hand  -> return "no hand" (or the full-image CNN if cnn_fallback_when_no_hand=True)
  4. landmarks -> 597 features -> scaler -> MLP                              -> p_lm
  5. CNN input: crop of the ORIGINAL (padded) frame around the landmarks (25% margin)  (use_crop=True)
                or the whole padded frame (use_crop=False)                   -> p_cnn
  6. hybrid = w * p_lm + (1 - w) * p_cnn          (w = 0.5, from hybrid_config.json)
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE, DETECT_SIZE, DETECT_CONF = 128, 256, 0.2
CROP_MARGIN = 0.25
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'

# class name used by this (letters) model -> Arabic display text (display only)
AR_LABELS = {
    'Alef': 'ا', 'Beh': 'ب', 'Teh': 'ت', 'Theh': 'ث', 'Jeem': 'ج', 'Hah': 'ح', 'Khah': 'خ',
    'Dal': 'د', 'Thal': 'ذ', 'Reh': 'ر', 'Zain': 'ز', 'Seen': 'س', 'Sheen': 'ش', 'Sad': 'ص',
    'Dad': 'ض', 'Tah': 'ط', 'Zah': 'ظ', 'Ain': 'ع', 'Ghain': 'غ', 'Feh': 'ف', 'Qaf': 'ق',
    'Kaf': 'ك', 'Lam': 'ل', 'Meem': 'م', 'Noon': 'ن', 'Heh': 'ه', 'Waw': 'و', 'Yeh': 'ي',
    'Teh_Marbuta': 'ة', 'Al': 'ال', 'Laa': 'لا',
}

# ----------------------------------------------------------------------------------------------
# Landmark features (597 values) - identical to notebooks 09 / 11 / 12
# ----------------------------------------------------------------------------------------------
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
TIPS = [4, 8, 12, 16, 20]
IU = np.triu_indices(21, 1)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def hand_scale(L):
    return np.linalg.norm(L[:, 9] - L[:, 0], axis=-1) + 1e-8          # wrist -> middle finger base


def angle_features(L):
    out = []
    for ch in CHAINS:                                                    # cosine of the bend at each finger joint
        bones = [unit(L[:, ch[k + 1]] - L[:, ch[k]]) for k in range(4)]
        out += [(bones[k] * bones[k + 1]).sum(-1) for k in range(3)]
    dirs = [unit(L[:, c[4]] - L[:, c[1]]) for c in CHAINS]               # spread between neighbouring fingers
    out += [(dirs[a] * dirs[b]).sum(-1) for a, b in [(0, 1), (1, 2), (2, 3), (3, 4)]]
    return np.stack(out, 1)


def features_one(L, with_coords):
    L = L - L[:, :1]                                                     # wrist at the origin
    Ln = L / hand_scale(L)[:, None, None]                                # hand size = 1
    parts = []
    if with_coords:                                                      # image coordinates keep the hand orientation
        parts.append(Ln.reshape(len(L), -1))
        parts.append(np.concatenate([unit(Ln[:, c[k + 1]] - Ln[:, c[k]]) for c in CHAINS for k in range(4)], axis=1))
    parts.append(np.linalg.norm(Ln[:, IU[0]] - Ln[:, IU[1]], axis=-1))   # all pairwise distances
    parts.append(angle_features(Ln))
    palm = Ln[:, [0, 5, 9, 13, 17]].mean(1)
    parts.append(np.linalg.norm(Ln[:, TIPS] - palm[:, None], axis=-1))   # fingertip -> palm centre
    parts.append(unit(np.cross(Ln[:, 5] - Ln[:, 0], Ln[:, 17] - Ln[:, 0])))   # palm normal
    return np.concatenate(parts, 1)


def build_features(img, wrd):
    """img, wrd: (N, 21, 3) arrays (MediaPipe image landmarks and world landmarks) -> (N, 597) float32."""
    return np.concatenate([features_one(img, True), features_one(wrd, False)], 1).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Hand detector (MediaPipe Tasks HandLandmarker)
# ----------------------------------------------------------------------------------------------
class HandDetector:
    def __init__(self, model_path, conf=DETECT_CONF):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=conf, min_hand_presence_confidence=conf)
        self.lm = vision.HandLandmarker.create_from_options(opts)

    def _run(self, rgb):
        mp = self.mp
        res = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.hand_landmarks:
            return None
        img = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
        wrd = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]], dtype=np.float32)
        return img, wrd

    def __call__(self, rgb):
        """rgb: uint8 (H, W, 3) padded-square image (128x128). Returns (img_landmarks, world_landmarks) or None."""
        big = np.asarray(Image.fromarray(rgb).resize((DETECT_SIZE, DETECT_SIZE), Image.BICUBIC))   # small images detect better upscaled
        out = self._run(big)
        if out is None:                                                  # second try: add a black border (hand cut by the edge)
            p = DETECT_SIZE // 4
            out = self._run(np.pad(big, ((p, p), (p, p), (0, 0))))
            if out is not None:
                k = (DETECT_SIZE + 2 * p) / DETECT_SIZE
                out[0][:, :2] = out[0][:, :2] * k - p / DETECT_SIZE      # back to the un-bordered image
                out[0][:, 2] *= k
        return out


def crop_box(lm_img, size, margin=CROP_MARGIN):
    """Square box around the hand, in the padded-square frame of side `size` (landmarks are normalised to that frame)."""
    pts = lm_img[:, :2] * size
    lo, hi = pts.min(0), pts.max(0)
    c, half = (lo + hi) / 2, max(hi - lo) * (1 + 2 * margin) / 2
    return c[0] - half, c[1] - half, c[0] + half, c[1] + half


# ----------------------------------------------------------------------------------------------
# The predictor
# ----------------------------------------------------------------------------------------------
class HybridPredictor:
    def __init__(self, cnn_path=None, mlp_path=None, scaler_path=None, classes_path=None, landmarker_path=None,
                 w=0.5, use_crop=True, cnn_fallback_when_no_hand=False, smooth=0.5,
                 detector=None, cnn=None, mlp=None, scaler=None, classes=None):
        # the keyword overrides (detector, cnn, ...) exist only for tests
        if cnn is None:
            import keras
            cnn = keras.saving.load_model(cnn_path, compile=False)           # inference_model.keras (already includes its own preprocessing)
            mlp = keras.saving.load_model(mlp_path, compile=False)           # mlp.keras
        if scaler is None:
            import joblib
            scaler = joblib.load(scaler_path)['scaler']                      # scaler.joblib is a dict: {'scaler': StandardScaler, ...}
        if classes is None:
            classes = json.load(open(classes_path))
        if detector is None:
            landmarker_path = Path(landmarker_path)
            if not landmarker_path.exists():
                urllib.request.urlretrieve(MODEL_URL, landmarker_path)       # one-time download
            detector = HandDetector(landmarker_path)
        self.cnn, self.mlp, self.scaler, self.classes, self.detector = cnn, mlp, scaler, classes, detector
        self.w, self.use_crop, self.fallback, self.smooth = float(w), use_crop, cnn_fallback_when_no_hand, float(smooth)
        self.state = {}                                                      # smoothed probabilities per model name

    def reset(self):
        self.state = {}

    # -- CNN -------------------------------------------------------------------------------
    def _cnn_probs(self, pil_image):
        import tensorflow as tf
        x = tf.image.resize_with_pad(np.asarray(pil_image, dtype=np.float32), IMG_SIZE, IMG_SIZE)
        x = tf.cast(tf.round(tf.clip_by_value(x, 0., 255.)), tf.float32)     # float32 in 0..255, NOT divided by 255
        return np.asarray(self.cnn.predict(x[None], verbose=0))[0]

    # -- smoothing ---------------------------------------------------------------------------
    def _smooth(self, name, p):
        if self.smooth > 0:
            p = p if name not in self.state else self.smooth * self.state[name] + (1 - self.smooth) * p
            self.state[name] = p
        return p

    # -- one frame -----------------------------------------------------------------------------
    def predict(self, rgb, top=3):
        """rgb: uint8 array (H, W, 3) in RGB order (NOT BGR), NOT mirrored. Returns a JSON-friendly dict."""
        im = Image.fromarray(rgb)
        side = max(im.size)
        ox, oy = (side - im.width) // 2, (side - im.height) // 2
        canvas = Image.new('RGB', (side, side))
        canvas.paste(im, (ox, oy))                                           # padded square at full resolution
        small = np.asarray(canvas.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
        out = self.detector(small)

        if out is None:
            self.reset()
            if not self.fallback:
                return dict(model='letters', hand_found=False, source='no-hand', top=[], per_model={}, landmarks=None)
            p = self._cnn_probs(im)
            return self._result(p, {'cnn': p}, None, 'cnn-only-no-hand', top)

        p_lm = self.mlp.predict(self.scaler.transform(build_features(out[0][None], out[1][None])), verbose=0)[0]
        if self.use_crop:
            x0, y0, x1, y1 = crop_box(out[0], side)
            p_cnn = self._cnn_probs(canvas.crop((int(x0), int(y0), int(x1), int(y1))))   # parts outside the frame stay black
        else:
            p_cnn = self._cnn_probs(im)
        p_h = self._smooth('hybrid', self.w * p_lm + (1 - self.w) * p_cnn)
        per_model = {'cnn': self._smooth('cnn', p_cnn), 'landmarks': self._smooth('landmarks', p_lm)}
        sk = out[0][:, :2] * side - np.array([ox, oy])                       # landmarks in original-frame pixels
        sk = sk / np.array([im.width, im.height])                            # -> 0..1 of the original frame (x, y)
        return self._result(p_h, per_model, sk.tolist(), 'hybrid', top)

    def _result(self, p, per_model, skeleton, source, top):
        best = np.argsort(p)[::-1][:top]
        return dict(
            model='letters', hand_found=skeleton is not None, source=source,
            top=[dict(label=self.classes[i], arabic=AR_LABELS.get(self.classes[i], self.classes[i]), prob=float(p[i])) for i in best],
            per_model={m: dict(label=self.classes[int(np.argmax(q))], arabic=AR_LABELS.get(self.classes[int(np.argmax(q))]),
                               prob=float(np.max(q))) for m, q in per_model.items()},
            landmarks=skeleton)


def load_from_project(project_dir, **kw):
    """Convenience loader: reads runs_hybrid/hybrid_*/hybrid_config.json (newest) and the run folders it names."""
    project_dir = Path(project_dir)
    cfg_path = sorted((project_dir / 'runs_hybrid').glob('hybrid_*/hybrid_config.json'))[-1]
    cfg = json.load(open(cfg_path))
    cnn_dir = project_dir / 'runs_clean' / cfg['cnn_run']
    lm_dir = project_dir / 'runs_landmarks' / cfg['landmark_run']
    return HybridPredictor(cnn_dir / 'inference_model.keras', lm_dir / 'mlp.keras', lm_dir / 'scaler.joblib', lm_dir / 'class_names.json',
                           project_dir / 'hand_landmarker.task', w=cfg['w'], **kw)
