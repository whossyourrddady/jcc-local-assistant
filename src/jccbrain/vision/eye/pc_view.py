"""Find the viewed player from the visible eye marker and scoreboard rows."""
from __future__ import annotations

from functools import lru_cache

import cv2

from jccbrain.vision.eye.augments import eye_template


@lru_cache(maxsize=1)
def _templates():
    template = eye_template()
    return tuple(cv2.resize(template, None, fx=scale, fy=scale)
                 for scale in (.8, 1., 1.2))


def viewed_player(image, players):
    height, width = image.shape[:2]
    top, bottom = .09, .70
    strip = image[round(top * height):round(bottom * height), round(.951 * width):round(.992 * width)]
    strip = cv2.resize(strip, (73, 682), interpolation=cv2.INTER_AREA)
    best = {}
    for template in _templates():
        scores = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)
        center = template.shape[0] / 2
        for index, player in enumerate(players):
            y = (player.y - top) * 682 / (bottom - top) - center
            margin = .027 * 682 / (bottom - top)
            low, high = max(0, round(y - margin)), min(len(scores), round(y + margin))
            if low < high:
                best[index] = max(best.get(index, 0.), float(scores[low:high].max()))
    ranked = sorted(best, key=best.get, reverse=True)
    if (ranked and best[ranked[0]] >= .73
            and (len(ranked) == 1 or best[ranked[0]] - best[ranked[1]] >= .065)):
        return players[ranked[0]]
    return None
