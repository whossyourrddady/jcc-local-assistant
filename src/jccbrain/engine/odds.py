"""牌库与刷新概率计算。

模型：
- 每个费用的公共卡池 = 该费用英雄数 × 每张卡的数量（rules.pool_size）。
- 每格先按等级抽档位，同次商店展示的卡在该档位内无放回。
- 刷新前未购买的卡返回牌库，已买卡继续占用牌池。
- 「被拿走」的张数 = 自己持有 + 已知对手持有 + 手动修正。看不到的对手持有量无法得知，
  概率因此偏乐观，可在 UI 里手动补「别人拿了几张」。
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from jccbrain.core.rules import SetRules
from jccbrain.data.models import Hero

if TYPE_CHECKING:
    from jccbrain.data.db import GameDB


@dataclass
class PoolState:
    """卡池快照：英雄表 + 已被拿走的张数。"""

    rules: SetRules
    heroes: dict[str, Hero]                       # 名字 → 英雄（只含进商店的）
    taken: Counter[str] = field(default_factory=Counter)

    basis: str = "按自己持有与手动登记估算"
    opponents: list = field(default_factory=list)

    @classmethod
    def from_db(cls, db, rules: SetRules, taken: Counter[str] | None = None) -> "PoolState":
        return cls(rules, {h.name: h for h in db.pool_heroes()}, Counter(taken or {}))

    def copy(self) -> "PoolState":
        return PoolState(self.rules, self.heroes, Counter(self.taken), self.basis, list(self.opponents))

    def cost_of(self, name: str) -> int | None:
        h = self.heroes.get(name)
        return h.cost if h else None

    def remaining(self, name: str) -> int:
        h = self.heroes.get(name)
        if not h:
            return 0
        return max(self.rules.pool_size.get(h.tier, 0) - self.taken[name], 0)

    def tier_total(self, cost: int) -> int:
        """该费用卡池剩余总张数。"""
        size = self.rules.pool_size.get(cost, 0)
        return sum(max(size - self.taken[h.name], 0) for h in self.heroes.values() if h.tier == cost)

    def slot_prob(self, name: str, level: int, odds: list[float] | None = None) -> float:
        """商店某一格刷出该英雄的概率。"""
        hero = self.heroes.get(name)
        if hero is None:
            return 0.0
        tier_odds = (odds or self.rules.odds(level))[hero.tier - 1]
        total = self.tier_total(hero.tier)
        return tier_odds * self.remaining(name) / total if total else 0.0


def known_taken(owned: Counter[str], scouted: Mapping[str, int], manual: Mapping[str, int]) -> Counter[str]:
    taken = owned.copy()
    for name in scouted.keys() | manual.keys():
        taken[name] += max(scouted.get(name, 0), manual.get(name, 0))
    return taken


def strategy_pool(db: GameDB, rules: SetRules, taken: Counter[str], hero: Hero,
                  pool: PoolState | None = None) -> tuple[PoolState | None, bool]:
    if rules.pool_odds_available and pool is not None:
        return pool, False
    if rules.borrowed or hero.unlock_conditions or hero.tier not in rules.reference_pool_size:
        return None, False
    heroes = {entry.name: entry for entry in db.pool_heroes()
              if not entry.unlock_conditions and entry.tier in rules.reference_pool_size}
    if hero.name not in heroes:
        return None, False
    reference = replace(rules, pool_size=rules.reference_pool_size)
    return PoolState(reference, heroes, taken.copy(), basis='按参考卡池和已知占牌估算'), True


@dataclass(frozen=True)
class HitOdds:
    name: str
    cost: int
    remaining: int
    slot_prob: float           # 单格概率
    per_roll: float            # 一次刷新至少出现 1 张
    expected_per_roll: float   # 一次刷新期望张数
    rolls_for_50: int | None   # 有 50% 把握凑齐所需的刷新次数
    rolls_for_80: int | None
    gold_for_50: int | None    # 对应花费（刷新 + 买卡）
    gold_for_80: int | None


def _shop_hit_pmf(slots: int, tier_odds: float, target: int, total: int) -> list[float]:
    """A same-tier miss also occupies a copy until the shop refreshes."""
    draws = {(0, 0): 1.}
    for _ in range(slots):
        updated: Counter[tuple[int, int]] = Counter()
        for (hits, used), mass in draws.items():
            remaining = total - used
            if not remaining:
                updated[hits, used] += mass
                continue
            p_hit = tier_odds * (target - hits) / remaining
            p_miss = tier_odds * (remaining - target + hits) / remaining
            if p_hit:
                updated[hits + 1, used + 1] += mass * p_hit
            if p_miss:
                updated[hits, used + 1] += mass * p_miss
            if tier_odds < 1.:
                updated[hits, used] += mass * (1. - tier_odds)
        draws = updated
    dist = [0.] * (slots + 1)
    for (hits, _), mass in draws.items():
        dist[hits] += mass
    return dist


def hit_curve(pool: PoolState, name: str, need: int, level: int, max_rolls: int = 60,
              odds: list[float] | None = None) -> list[float]:
    """curve[r] = 刷新 r 次内累计拿到 need 张的概率（每次刷新后把看到的目标卡全买下）。

    状态 j = 已购买的张数。每次刷新后未购买的同档卡回池。
    """
    slots = pool.rules.shop_slots
    hero = pool.heroes.get(name)
    if need <= 0:
        return [1.0] * (max_rolls + 1)
    if hero is None:
        return [0.0] * (max_rolls + 1)
    tier_odds = (odds or pool.rules.odds(level))[hero.tier - 1]
    rem0, total0 = pool.remaining(name), pool.tier_total(hero.tier)
    if rem0 < need:
        return [0.0] * (max_rolls + 1)

    dist = [0.0] * (need + 1)
    dist[0] = 1.0
    curve = [0.0]
    trans = [_shop_hit_pmf(slots, tier_odds, rem0 - j, total0 - j) for j in range(need)]
    for _ in range(max_rolls):
        nxt = [0.0] * (need + 1)
        nxt[need] = dist[need]
        for j in range(need):
            if dist[j] == 0:
                continue
            for k, pk in enumerate(trans[j]):
                nxt[min(need, j + k)] += dist[j] * pk
        dist = nxt
        curve.append(min(1.0, dist[need]))  # Long DP chains can sum to slightly more than one in floating point.
    return curve


def hit_odds(pool: PoolState, name: str, level: int, need: int = 1,
             odds: list[float] | None = None) -> HitOdds | None:
    cost = pool.cost_of(name)
    if cost is None:
        return None
    p = pool.slot_prob(name, level, odds)
    slots = pool.rules.shop_slots
    curve = hit_curve(pool, name, need, level, max_rolls=150, odds=odds)
    tier = pool.heroes[name].tier
    shop = _shop_hit_pmf(slots, (odds or pool.rules.odds(level))[tier - 1],
                         pool.remaining(name), pool.tier_total(tier))

    def rolls_for(target: float) -> int | None:
        return next((r for r, v in enumerate(curve) if v >= target), None)

    r50, r80 = rolls_for(0.5), rolls_for(0.8)

    def gold(r: int | None) -> int | None:
        return None if r is None else r * pool.rules.refresh_cost + need * cost

    return HitOdds(
        name=name, cost=cost, remaining=pool.remaining(name), slot_prob=p,
        per_roll=1 - shop[0], expected_per_roll=sum(hits * mass for hits, mass in enumerate(shop)),
        rolls_for_50=r50, rolls_for_80=r80, gold_for_50=gold(r50), gold_for_80=gold(r80),
    )


def any_hit_per_roll(pool: PoolState, names: list[str], level: int, odds: list[float] | None = None) -> float:
    """一次刷新至少出现其中任意一张的概率。"""
    p_slot = sum(pool.slot_prob(n, level, odds) for n in set(names))
    return 1 - (1 - min(p_slot, 1.0)) ** pool.rules.shop_slots


def prob_with_gold(pool: PoolState, name: str, need: int, level: int, gold: int,
                   odds: list[float] | None = None) -> float:
    """预算内凑齐目标的概率；与 HitOdds 花费口径一致，先扣所需买卡钱。"""
    if need <= 0:
        return 1.0
    cost = pool.cost_of(name)
    if cost is None or pool.remaining(name) < need:
        return 0.0
    rolls = (gold - need * cost) // pool.rules.refresh_cost
    if rolls <= 0:
        return 0.0
    return hit_curve(pool, name, need, level, max_rolls=rolls, odds=odds)[-1]


# ------------------------------------------------------------------ 蒙特卡洛 D 牌模拟
@dataclass
class RolldownResult:
    sims: int
    hit_rate: dict[str, float]          # 每个目标凑齐的概率
    all_hit_rate: float
    avg_rolls: float
    avg_gold_left: float


def simulate_rolldown(pool: PoolState, targets: dict[str, int], gold: int, level: int,
                      keep_gold: int = 0, sims: int = 2000, seed: int | None = None,
                      odds: list[float] | None = None) -> RolldownResult:
    """模拟「从当前金币 D 到 keep_gold」：每次刷新买下所有还需要的目标卡。

    targets: 名字 → 还需要几张。
    """
    rng = random.Random(seed)
    rules = pool.rules
    odds = odds or rules.odds(level)
    by_cost: dict[int, list[str]] = {}
    for h in pool.heroes.values():
        by_cost.setdefault(h.tier, []).append(h.name)

    hits = Counter()
    all_hits = 0
    total_rolls = 0
    total_left = 0
    for _ in range(sims):
        taken = Counter(pool.taken)
        need = {n: k for n, k in targets.items() if k > 0 and n in pool.heroes}
        g = gold
        rolls = 0
        while need and g - rules.refresh_cost >= keep_gold:
            g -= rules.refresh_cost
            rolls += 1
            for _slot in range(rules.shop_slots):
                cost = _pick_cost(rng, odds)
                names = by_cost.get(cost)
                if not names:
                    continue
                size = rules.pool_size.get(cost, 0)
                weights = [max(size - taken[n], 0) for n in names]
                tot = sum(weights)
                if tot == 0:
                    continue
                n = rng.choices(names, weights)[0]
                price = pool.heroes[n].cost
                if n in need and g >= price:
                    g -= price
                    taken[n] += 1
                    need[n] -= 1
                    if need[n] == 0:
                        del need[n]
        for n in targets:
            if n not in need:
                hits[n] += 1
        all_hits += not need
        total_rolls += rolls
        total_left += g
    return RolldownResult(
        sims=sims, hit_rate={n: hits[n] / sims for n in targets}, all_hit_rate=all_hits / sims,
        avg_rolls=total_rolls / sims, avg_gold_left=total_left / sims,
    )


def _pick_cost(rng: random.Random, odds: list[float]) -> int:
    r = rng.random() * sum(odds)
    acc = 0.0
    for i, p in enumerate(odds):
        acc += p
        if r < acc:
            return i + 1
    return len(odds)


def copies_needed(owned_copies: int, target_star: int) -> int:
    """升到目标星级还差几张 1 星卡。"""
    from jccbrain.core.models import COPIES_PER_STAR
    return max(COPIES_PER_STAR.get(target_star, 1) - owned_copies, 0)
