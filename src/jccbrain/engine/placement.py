"""Apply one outcome preference to every action being compared."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from math import isfinite


class ScoringMode(str, Enum):
    CLIMB_MASTER = 'climb_master'
    LINEAR_AVP = 'linear_avp'
    TOURNAMENT_TOP1 = 'tournament_top1'


# Decision weights from the design. They are not the game's LP table.
UTILITY = {
    ScoringMode.CLIMB_MASTER: (42, 30, 20, 10, -10, -24, -40, -56),
    ScoringMode.LINEAR_AVP: (80, 70, 60, 50, 40, 30, 20, 10),
    ScoringMode.TOURNAMENT_TOP1: (60, 34, 18, 8, -10, -20, -30, -40),
}


@dataclass(frozen=True)
class PlacementEval:
    expected_utility: float
    expected_rank: float
    top4_prob: float
    bot2_prob: float
    win_prob: float


def evaluate_placement_dist(rank_probs: Mapping[int, float],
                            mode: ScoringMode = ScoringMode.CLIMB_MASTER,
                            custom_table: Mapping[int, float] | None = None) -> PlacementEval:
    if any(type(rank) is not int or not 1 <= rank <= 8 or not isfinite(value) or value < 0
           for rank, value in rank_probs.items()):
        raise ValueError('名次分布须使用 1–8 名和有限的非负权重')
    total = sum(rank_probs.values())
    if not isfinite(total) or total <= 0:
        raise ValueError('名次分布缺少有效权重')
    table = custom_table if custom_table is not None else dict(enumerate(UTILITY[mode], 1))
    return PlacementEval(
        sum(table[rank] * weight for rank, weight in rank_probs.items()) / total,
        sum(rank * weight for rank, weight in rank_probs.items()) / total,
        sum(weight for rank, weight in rank_probs.items() if rank <= 4) / total,
        sum(weight for rank, weight in rank_probs.items() if rank >= 7) / total,
        rank_probs.get(1, 0) / total,
    )


def utility_bounds(avg_rank: float, top4: float, first: float, mode: ScoringMode) -> tuple[float, float] | None:
    """Bounds consistent with aggregate stats. Extremes split at most one rank group."""
    top, bottom = top4 - first, 1. - top4
    values = []
    for fixed_ranks, fixed, other_ranks, other in ((range(2, 5), top, range(5, 9), bottom),
                                                   (range(5, 9), bottom, range(2, 5), top)):
        for rank in fixed_ranks:
            for low, high in combinations(other_ranks, 2):
                high_weight = (avg_rank - first - rank * fixed - low * other) / (high - low)
                if -1e-9 <= high_weight <= other + 1e-9:
                    high_weight = min(other, max(0., high_weight))
                    dist = {1: first, rank: fixed, low: other - high_weight, high: high_weight}
                    values.append(evaluate_placement_dist(dist, mode).expected_utility)
    return (min(values), max(values)) if values else None
