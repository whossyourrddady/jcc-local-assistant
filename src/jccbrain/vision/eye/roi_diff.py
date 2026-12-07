"""Keep OCR results with a small fingerprint of each source region."""
from __future__ import annotations

import cv2
import numpy as np


class RegionDiff:
    def __init__(self):
        self.fingerprints: dict[str, np.ndarray] = {}

    def changed(self, key: str, image: np.ndarray, size: tuple[int, int] = (16, 16), *, color=False) -> bool:
        sampled = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        fingerprint = sampled if color else cv2.cvtColor(sampled, cv2.COLOR_BGR2GRAY)
        previous = self.fingerprints.get(key)
        if previous is not None:
            delta = cv2.absdiff(fingerprint, previous)
            if not np.any(delta >= 12) and float(delta.mean()) < 1.2:
                return False
        self.fingerprints[key] = fingerprint
        return True

    def clear(self) -> None:
        self.fingerprints.clear()
