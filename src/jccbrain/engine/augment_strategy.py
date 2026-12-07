"""Contextual PC offers and slot-by-slot reroll ordering."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median, quantiles

from jccbrain.engine import augments
from jccbrain.engine.items import equipment_catalog_matches
from jccbrain.engine.match_observations import PlayerVitalState
from jccbrain.engine.placement import ScoringMode, UTILITY, utility_bounds


@dataclass(frozen=True)
class OfferSlot:
    index: int
    name: str
    score: float
    action: str
    reason: str


@dataclass(frozen=True)
class AugmentOffer:
    best_slot: int
    reroll_order: tuple[int, ...]
    best_below_pool: bool
    slots: tuple[OfferSlot, ...]
    assumed_pool_median: float | None
    economy_picks: int
    combat_picks: int
    item_picks: int
    component_equivalent: int
    board_gap: float | None
    headline: str


def _axes(info: dict) -> tuple[float, float, float]:
    tags = set(info['category'])
    econ = int('econ' in tags)
    item = int('item' in tags)
    combat = int(bool(tags & {'combat', 'hero'}) or ('trait' in tags and not item))
    total = econ + combat + item
    return (econ / total, combat / total, item / total) if total else (1/3, 1/3, 1/3)


def evaluate_offer(state, advice, db, config, vital: PlayerVitalState, stats, *,
                   pool_rows=(), board_gap: float | None = None,
                   mode: ScoringMode = ScoringMode.CLIMB_MASTER, priors=None) -> AugmentOffer | None:
    if state.stage not in config.get('axis_multipliers', {}) or len(advice.augments) != 3:
        return None
    if (len({option.name for option in advice.augments}) != 3
            or {option.index for option in advice.augments} != {0, 1, 2}) or any(
            not db.augment(option.name) for option in advice.augments):
        return None

    chosen = [_axes(augments.classify(name, db)) for name in advice.augments_taken if db.augment(name)]
    econ_count, combat_count, item_count = (sum(axes[i] >= .6 for axes in chosen) for i in range(3))
    low_lives = vital.typical_lives_left is not None and vital.typical_lives_left <= 2
    profile = advice.augment_situation
    components = sum(advice.held_items['components'].values()) + 2 * (
        len(advice.held_items['completed']) + len(advice.held_items['emblems']))
    unknown = sum(not entry.get('name') or entry['name'].startswith('?')
                  for entry in [*state.item_bench, *(item for unit in state.units for item in unit.items)])
    missing = (max(0, config['expected_components'][state.stage] - components - 2 * unknown)
               if not state.units_stale and equipment_catalog_matches(state, db) else 0)
    multipliers = config['axis_multipliers'][state.stage]

    def score(name, base):
        info = augments.classify(name, db)
        econ, combat, item = _axes(info)
        result = base * sum(axis * weight for axis, weight in zip((econ, combat, item), multipliers))
        reasons = []
        if state.stage == '2-1' and not advice.locked and ('trait' in info['category'] or 'hero' in info['category']):
            result += config['direction_bonus']
            reasons.append('可确立转职或专属路线')
        matched = (set(info['traits']) & set(profile['target_traits'] or ())) | (
            set(info['heroes']) & set(profile['target_heroes'] or ()))
        if matched:
            result += 4
            reasons.append('契合 ' + '、'.join(sorted(matched)))
        if econ >= .6 and state.stage == '4-2' and econ_count >= 2:
            healthy = (vital.typical_lives_left is not None and vital.typical_lives_left >= 5
                       and board_gap is not None and board_gap <= 0)
            result -= config['triple_econ_penalty'] * (.5 if healthy else 1.)
            reasons.append('已选两枚经济强化，折减第三枚经济')
        elif econ >= .6 and state.stage == '3-2' and econ_count:
            result -= config['double_econ_penalty']
            reasons.append('已有经济强化，考虑即时收益')
        if low_lives:
            result += 5 * combat - 5 * econ
            reasons.append('容错偏低，优先兑现战力')
        if board_gap is not None and board_gap > 0:
            result += board_gap * (.8 * combat + .4 * item)
            if combat or item:
                reasons.append('当前棋盘落后，补即时战力')
        result += missing * 1.4 * item
        if missing >= 2 and item:
            reasons.append(f'已确认装备约少 {missing} 件散件当量')
        return result, reasons

    def sample_base(row):
        limits = utility_bounds(row['avg_placement'], row['top4_rate'], row['first_place_rate'], mode)
        if limits is None:
            return (8. - row['avg_placement']) * (40. / 7.)
        point = limits[1] if mode is ScoringMode.TOURNAMENT_TOP1 else limits[0]
        top, bottom = UTILITY[mode][0], UTILITY[mode][-1]
        return (point - bottom) * 40. / (top - bottom)

    choices = []
    for option in advice.augments:
        value, reasons = score(option.name, sample_base(stats[option.name]) if stats else option.base_score * 40.)
        source = '同口径均名与当前局势' if stats else '图鉴效果与当前局势'
        choices.append((value, option.index, option.name, ' · '.join([source, *reasons])))
    if priors and (vital.typical_lives_left is None or vital.typical_lives_left > 1):
        span = max(choice[0] for choice in choices) - min(choice[0] for choice in choices)
        choices = [(value + span * priors.get(index, 0.), index, name, reason)
                   for value, index, name, reason in choices]
    best_score, best_index, best_name, _ = max(choices, key=lambda choice: (choice[0], -choice[1]))
    refreshes = {option.slot if option.slot is not None else index: bool(option.refresh) if option.refresh is not None else None
                 for index, option in enumerate(state.augments)}

    tier = db.augment(best_name).tier
    visible = {option.name for option in advice.augments} | set(advice.augments_taken)
    pool = [score(row['name'], sample_base(row))[0] for row in pool_rows
            if tier is not None and row['name'] not in visible and (augment := db.augment(row['name']))
            and augment.tier == tier and (not (low_lives or econ_count >= 2)
                                           or _axes(augments.classify(row['name'], db))[1] > 0)]
    benchmark = median(pool) if len(pool) >= 5 else None
    p75 = quantiles(pool, n=4)[2] if len(pool) >= 5 else None
    margin = config['linear_reroll_margin'] if mode is ScoringMode.LINEAR_AVP else config['climb_reroll_margin']
    best_below_pool = (benchmark is not None and refreshes.get(best_index) is True
                       and best_score < benchmark - margin)

    weak = sorted((value, index) for value, index, _, _ in choices if index != best_index
                  and refreshes.get(index) is True and (best_below_pool or best_score - value >= 1.5
                                                       or (p75 is not None and best_score < p75)))
    reroll = tuple(index for _, index in weak)
    # The held slot may only be discarded once the weaker slots have been resolved.
    reroll_best = best_below_pool and all(refreshes.get(index) is False for _, index, _, _ in choices
                                        if index != best_index)
    if reroll_best:
        reroll = (best_index,)
    slots = tuple(OfferSlot(index, name, round(value, 2),
                            ('reroll_below_pool' if reroll_best and index == best_index else
                             'reroll_free_fish' if index in reroll else
                             'keep_best' if index == best_index else
                             'skip_rolled' if refreshes.get(index) is False else 'hold'), reason)
                  for value, index, name, reason in sorted(choices, key=lambda choice: choice[1]))
    if reroll_best:
        headline = f'三项偏弱，建议刷新第 {best_index + 1} 格'
    elif reroll:
        order = ' → '.join(str(index + 1) for index in reroll)
        headline = f'保留 {best_name}，先刷第 {order} 格'
    else:
        headline = f'强化选 {best_name}'
    return AugmentOffer(best_index, reroll, best_below_pool, slots, benchmark, econ_count,
                        combat_count, item_count, components, board_gap, headline)
