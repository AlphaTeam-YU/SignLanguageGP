"""WORDS AND NUMBERS model (not letters): predict the word or number signed in one video.

CLI:     python predict.py video.mp4 [--labels KARSL-502_Labels.xlsx]
Website: from predict import Recognizer; r = Recognizer(); r.predict('video.mp4')
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from features import split_parts, features, time_warp
from model import SignNet
from words.extract import WordLandmarkExtractor
from words.normalize import WordNormalizer

HERE = Path(__file__).resolve().parent
CONFIG = str(HERE / 'configs' / 'words.yaml')


def load_labels(path):
    """KArSL id -> Arabic word or number, from the official KArSL labels file (.xlsx or .csv)."""
    import pandas as pd
    df = pd.read_excel(path) if str(path).endswith(('.xlsx', '.xls')) else pd.read_csv(path)
    cols = {str(c).lower().replace('-', '').replace('_', '').replace(' ', ''): c for c in df.columns}
    id_col = cols.get('signid', df.columns[0])
    name_col = cols.get('signarabic', df.columns[1])
    return {int(i): str(w) for i, w in zip(df[id_col], df[name_col])}


class Recognizer:
    def __init__(self, weights=HERE / 'words_numbers_model.pt', labels=None):
        ck = torch.load(weights, map_location='cpu', weights_only=True)
        self.cfg, self.signs = ck['cfg'], ck['signs']
        self.model = SignNet(len(self.signs), self.cfg)
        self.model.load_state_dict(ck['state'])
        self.model.eval()
        self.extractor = WordLandmarkExtractor(config_path=CONFIG)
        self.normalizer = WordNormalizer(config_path=CONFIG)
        self.labels = load_labels(labels) if labels else {}

    @torch.no_grad()
    def predict(self, video_path, k=5):
        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f'Cannot read video: {video_path}')
        aspect = frame.shape[0] / frame.shape[1]           # height / width of THIS video

        # 1) video -> landmarks (same code as training): trim idle part, 30 frames, normalize
        seq = self.normalizer.normalize_sequence(self.extractor.process_video(str(video_path)))
        x = seq.astype(np.float16).astype(np.float32)[None]
        if not np.any(x[..., 252:378]):
            raise ValueError('No hands detected in the video')

        # 2) landmarks -> features -> model (averaged over 3 timing variants, as in evaluation)
        probs = []
        for tta_seed in (None, 1, 2):
            parts = split_parts(x, aspect)
            if tta_seed is not None:
                parts = time_warp(np.random.default_rng([tta_seed, 0]), parts)
            inputs = [torch.from_numpy(a) for a in features(*parts)]
            probs.append(self.model(*inputs).softmax(-1)[0])
        p = torch.stack(probs).mean(0)

        top = p.topk(k)
        out = []
        for score, idx in zip(top.values.tolist(), top.indices.tolist()):
            item_id = self.signs[idx]
            kind = 'number' if int(item_id) <= 31 else 'word'      # KArSL: 1-31 numbers, 71-502 words
            out.append(dict(id=item_id, type=kind, name=self.labels.get(int(item_id), item_id), score=score))
        return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--labels')
    a = ap.parse_args()
    for r in Recognizer(labels=a.labels).predict(a.video):
        print(f"{r['id']}  {r['type']}  {r['name']}  {r['score']:.3f}")
