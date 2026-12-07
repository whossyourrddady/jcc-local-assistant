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
FEATURE_SCHEMA = 2
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def model_input(image):
    rgb = cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    data = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(data.transpose(2, 0, 1)[None])


def _unit_colors(patch):
    height, width = patch.shape[:2]
    center = patch[round(.16 * height):round(.92 * height), round(.19 * width):round(.88 * width)]
    hue, saturation, value = cv2.cvtColor(center, cv2.COLOR_BGR2HSV).transpose(2, 0, 1)
    # Shape embeddings alone are close for units on the same bench. Keep costume hue and
    # brightness separately, and use brightness for pixels whose hue carries little information.
    bins = (hue.astype(np.int16) // 15) * 2 + (value >= 178)
    neutral = (saturation < 48) | (value < 64)
    bins[neutral] = 24 + np.minimum(4, center[neutral].mean(axis=1).astype(np.int16) // 52)
    histogram = np.bincount(bins.ravel(), minlength=29).astype(np.float32)
    return histogram / np.linalg.norm(histogram)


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
        shape = features / max(float(np.linalg.norm(features)), 1e-8)
        return np.concatenate((shape, _unit_colors(patch))) * np.float32(.5 ** .5)


class UnitReferences:
    def __init__(self, db):
        self.season = db.season_id
        self.patch = db.game_version
        self.path = paths.var_dir() / 'pc-unit-features' / self.season / f'{self.patch}.json'
        self.names = {str(unit.id): unit.name for unit in db.heroes.values()}
        self.ids = {unit.name: str(unit.id) for unit in db.pool_heroes()}
        self.entries = {}
        if self.path.is_file():
            saved = json.loads(self.path.read_text(encoding='utf-8'))
            if ((saved['season'], saved['patch'], saved['model']) == (self.season, self.patch, MODEL_NAME)
                    and saved.get('feature_schema') == FEATURE_SCHEMA):
                self.entries = {unit_id: vectors for unit_id, vectors in saved['units'].items()
                                if unit_id in self.names and vectors}
        self.observed = {}
        self.purchases = {}
        self._lock = threading.Lock()
        self._reindex()

    def _reindex(self):
        indexed = [(self.names[unit_id], np.asarray(value, dtype=np.float32), threshold if len(views) >= 2 else .95)
                   for group, threshold in ((self.entries, .87), (self.observed, .94))
                   for unit_id, views in group.items() if group is self.entries or len(views) >= 2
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
            corroborated = scores[first] >= .96 or any(self.labels[i] == name and scores[i] >= .85 for i in order[1:])
            if corroborated and scores[first] >= self.thresholds[first] and scores[first] - scores[other] >= .043:
                return name
            return None

    def _remember(self, entries, unit_id, vector):
        samples = entries.setdefault(unit_id, [])
        if any(np.asarray(sample, dtype=np.float32) @ vector >= .985 for sample in samples):
            return False
        samples.append(vector.tolist())
        del samples[:-8]
        self._reindex()
        return True

    def observe(self, name, vector, source=None):
        with self._lock:
            if unit_id := self.ids.get(name):
                self._remember(self.observed, unit_id, vector)
                if source == 'panel' and self._remember(self.entries, unit_id, vector):
                    self._save()
                elif source == 'purchase':
                    prior = self.purchases.pop(unit_id, None)
                    if prior is not None and prior @ vector >= .86:
                        changed = self._remember(self.entries, unit_id, prior)
                        if self._remember(self.entries, unit_id, vector) or changed:
                            self._save()
                    else:
                        self.purchases[unit_id] = vector

    def clear_session(self):
        with self._lock:
            self.observed.clear()
            self.purchases.clear()
            self._reindex()

    def learn(self, name, vector):
        with self._lock:
            if self._remember(self.entries, self.ids[name], vector):
                self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'season': self.season, 'patch': self.patch,
                                         'model': MODEL_NAME, 'feature_schema': FEATURE_SCHEMA,
                                         'units': self.entries}), encoding='utf-8')
        temporary.replace(self.path)


def available_model():
    for path in (paths.var_dir() / 'models' / MODEL_NAME,
                 paths.PACKAGE_DIR / 'vision' / 'eye' / 'models' / MODEL_NAME):
        if path.is_file():
            return path
    return None
