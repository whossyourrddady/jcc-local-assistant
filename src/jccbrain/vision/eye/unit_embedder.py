"""MobileNetV3 embeddings and season-scoped, user-confirmed references."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from jccbrain.core import paths

MODEL_NAME = 'mobilenet-v3-small.features.int8.onnx'
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def model_input(image):
    rgb = cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    data = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(data.transpose(2, 0, 1)[None])


class UnitEmbedder:
    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name

    def extract(self, patch):
        features = self.session.run(None, {self.input: model_input(patch)})[0].reshape(-1)
        return features / max(float(np.linalg.norm(features)), 1e-8)


class UnitReferences:
    def __init__(self, season_id):
        self.path = paths.var_dir() / 'pc-unit-features' / f'{season_id}.json'
        saved = json.loads(self.path.read_text(encoding='utf-8')) if self.path.is_file() else {}
        self.entries = {name: vectors if isinstance(vectors[0], list) else [vectors]
                        for name, vectors in saved.items() if vectors}
        self.observed = {}
        self._lock = threading.Lock()
        self._reindex()

    def _reindex(self):
        indexed = [(name, np.asarray(value, dtype=np.float32), threshold)
                   for group, threshold in ((self.entries, .87), (self.observed, .94))
                   for name, views in group.items() if group is self.entries or len(views) >= 2
                   for value in views]
        self.labels = [name for name, _, _ in indexed]
        self.vectors = np.asarray([vector for _, vector, _ in indexed], dtype=np.float32)
        self.thresholds = [threshold for _, _, threshold in indexed]

    def match(self, vector):
        with self._lock:
            if not self.labels:
                return None
            scores = self.vectors @ vector
            order = np.argsort(scores)[::-1]
            first = int(order[0])
            name = self.labels[first]
            other = next((i for i in order[1:] if self.labels[i] != name), None)
            if other is None:
                return name if scores[first] >= .96 else None
            if scores[first] >= self.thresholds[first] and scores[first] - scores[other] >= .043:
                return name
            return None

    def _remember(self, entries, name, vector):
        samples = entries.setdefault(name, [])
        if any(np.asarray(sample, dtype=np.float32) @ vector >= .985 for sample in samples):
            return
        samples.append(vector.tolist())
        del samples[:-8]
        self._reindex()

    def observe(self, name, vector):
        with self._lock:
            self._remember(self.observed, name, vector)

    def clear_session(self):
        with self._lock:
            self.observed.clear()
            self._reindex()

    def learn(self, name, vector):
        with self._lock:
            self._remember(self.entries, name, vector)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.entries, ensure_ascii=False), encoding='utf-8')
            temporary.replace(self.path)


def available_model():
    for path in (paths.var_dir() / 'models' / MODEL_NAME,
                 paths.PACKAGE_DIR / 'vision' / 'eye' / 'models' / MODEL_NAME):
        if path.is_file():
            return path
    return None
