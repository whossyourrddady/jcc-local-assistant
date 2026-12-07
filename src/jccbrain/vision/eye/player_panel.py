"""Read the player names above their health rows in the scoreboard."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from jccbrain.vision.eye.text import has_words, norm_digits

if TYPE_CHECKING:
    import numpy as np

    from jccbrain.core.models import Player
    from jccbrain.vision.eye.image import Region

HP_LINE = re.compile(r"[^\w\u4e00-\u9fff]*[A-Za-z]?[^\w\u4e00-\u9fff]*(\d{1,4})[^\w\u4e00-\u9fff]*")


def player_rows(lines):
    if not lines:
        return None, []
    if any('伤害' in line.text for line in lines):
        return 'damage', []
    median = sorted(line.h for line in lines)[len(lines) // 2]
    lines = [line for line in lines if line.h >= .6 * median]
    health = [HP_LINE.fullmatch(norm_digits(line.text).strip()) for line in lines]
    used = set()
    players = []
    for index, (line, match) in enumerate(zip(lines, health)):
        if not match:
            continue
        digits = match[1]
        hp = int(digits)
        if hp > 100:  # OCR can attach a digit from the small icon to the left.
            hp = 100 if digits.endswith('100') else int(digits[-2:])
        names = [(i, candidate) for i, candidate in enumerate(lines)
                 if i not in used and not health[i] and has_words(candidate.text)
                 and 0 < line.mid_y - candidate.mid_y < .08]
        player = {'hp': hp}
        if names:
            i, name = max(names, key=lambda pair: pair[1].mid_y)
            used.add(i)
            player['name'] = name.text
        else:
            player['self'] = True
        players.append((player, line.mid_y))
    return 'players', players


def detect_candidate_slots(image: np.ndarray, region: Region, players: list[Player]) -> list[int] | None:
    """双剑图标尚未经过 PC 实拍校准，当前没有可核验的候选行。"""
    return None
