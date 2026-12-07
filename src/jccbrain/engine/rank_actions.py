"""Compare reachable board improvements without using shop odds as placement odds."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jccbrain.core.models import GameState, Phase, ShopSlot
from jccbrain.core.rules import SetRules
from jccbrain.engine.economy import EconAction, EconDecision
from jccbrain.engine.match_observations import PlayerVitalState, confirmed_shop_slot
from jccbrain.engine.odds import PoolState, prob_with_gold, strategy_pool
from jccbrain.engine.placement import ScoringMode, evaluate_placement_dist

if TYPE_CHECKING:
    from jccbrain.data.db import GameDB
    from jccbrain.engine.advisor import Advice


@dataclass(frozen=True)
class RouteOption:
    label: str
    cost: int | None
    reason: str
    reference_pool: bool = False


def level_purchase(state, rules, target):
    if state.level is None or target <= state.level:
        return None
    current, end = state.xp or (0, rules.xp_to_next.get(state.level))
    requirements = [rules.xp_to_next.get(level) for level in range(state.level + 1, target)]
    if end is None or not 0 <= current < end or any(required is None for required in requirements):
        return None
    buys = -(-(end - current + sum(requirements)) // rules.xp_per_buy)
    return buys, buys * (state.xp_cost or rules.xp_cost)


def _bench_addition(state: GameState, db: GameDB) -> str | None:
    if not state.board_reliable or (state.board_count and state.board_count[0] < state.board_count[1]):
        return None
    board = {unit.name for unit in state.board}
    traits = {trait.name for trait in state.traits if trait.active}
    usable = [(unit, hero) for unit in state.bench if unit.known and unit.name not in board
              and (hero := db.hero(unit.name)) and (unit.star >= 2 or traits.intersection(hero.traits))]
    best = max(usable, key=lambda pair: (pair[0].star, len(pair[0].items), pair[1].tier), default=None)
    return best[0].name if best else None


def _next_upgrade(state: GameState, core: dict[str, str], owned: Counter[str]) -> ShopSlot | None:
    if state.phase != Phase.PLANNING or not state.shop_open:
        return None
    return next((slot for slot in state.shop if confirmed_shop_slot(slot) and slot.name in core
                 and owned[slot.name] in (2, 8) and slot.cost is not None and slot.cost <= state.gold), None)


def _three_star_option(state: GameState, db: GameDB, rules: SetRules, pool: PoolState | None,
                       core: dict[str, str], owned: Counter[str], on_board: dict[str, int],
                       mode: ScoringMode, taken: Counter[str]) -> tuple[RouteOption | None, bool]:
    target = next((hero for name in core if 6 <= owned[name] < 9 and on_board.get(name) == 2
                   and (hero := db.hero(name)) and hero.tier == 4), None)
    if target is None:
        return None, False
    name = target.name
    need = 9 - owned[name]
    cost = need * target.cost + (state.refresh_cost or rules.refresh_cost)
    pool, is_reference = strategy_pool(db, rules, taken, target, pool)
    if pool is None or name not in pool.heroes or 4 not in pool.rules.pool_size:
        return RouteOption(f'留 8 追 {name}', cost, '单卡容量待核实，先把买牌费从刷新预算留出'), False
    remaining = pool.remaining(name)
    if remaining < need:
        if is_reference:
            capacity = pool.rules.pool_size[target.tier]
            return RouteOption(f'放弃追 {name} 三星', cost,
                               f'按参考 {capacity} 张池，可见占牌后剩余拷贝不足，转上人口或换核', True), False
        return RouteOption(f'留 8 追 {name}', cost, '当前已知占牌后剩余拷贝不足'), False
    odds = [chance / 100 for chance in state.odds] if state.odds else None
    if odds is None and state.level not in pool.rules.level_odds:
        return RouteOption(f'留 8 追 {name}', cost, '当前档位概率待识别', is_reference), False
    hit = prob_with_gold(pool, name, need, state.level, state.gold, odds)
    limit = .60 if mode is ScoringMode.CLIMB_MASTER else .45 if mode is ScoringMode.LINEAR_AVP else .35
    reference = '（参考卡池）' if is_reference else ''
    return RouteOption(f'留 8 追 {name}', cost, f'按已知占牌和当前预算，补齐约 {hit:.0%}{reference}',
                       is_reference), hit >= limit


def compare_routes(state: GameState, advice: Advice, db: GameDB, rules: SetRules, vital: PlayerVitalState,
                   core: dict[str, str], pool: PoolState | None,
                   mode: ScoringMode, *, taken: Counter[str] | None = None
                   ) -> tuple[tuple[RouteOption, ...], EconDecision | None]:
    if state.level is None or state.gold is None or state.stage_tuple is None:
        return (), None
    gold, level = state.gold, state.level
    refresh = state.refresh_cost or rules.refresh_cost
    owned = state.owned_copies()
    lives = vital.typical_lives_left
    immediate = _next_upgrade(state, core, owned)
    addition = _bench_addition(state, db)
    next_level = level_purchase(state, rules, level + 1) if level < 10 else None
    options = [RouteOption('留钱', 0, '保留下一轮追牌和上人口的选择')]
    if immediate:
        options.append(RouteOption(f'买 {immediate.name} 升星', immediate.cost, '当前商店已见，能立刻补质量'))
    if next_level and addition:
        options.append(RouteOption(f'上 {level + 1} 加 {addition}', next_level[1], '已有能马上上场的棋子'))

    alive = vital.alive
    if state.stage_tuple[0] >= 4 and lives == 0 and alive and alive > 1 and gold >= refresh:
        current = evaluate_placement_dist({alive: 1.}, mode)
        survive = evaluate_placement_dist({alive - 1: 1.}, mode)
        if survive.expected_utility > current.expected_utility:
            if immediate:
                return tuple(options), EconDecision(EconAction.NONE, f'先买当前商店的 {immediate.name} 升星，再看还缺哪张',
                                                    keep_gold=gold - immediate.cost)
            if next_level and addition and next_level[1] <= gold:
                buys, cost = next_level
                return tuple(options), EconDecision(EconAction.LEVEL, f'容错告急，上 {level + 1} 立即补 {addition}',
                                                    keep_gold=gold - cost, xp_buys=buys)
            loss = '阶段参考失血' if vital.damage_is_fallback else '最近失血'
            return tuple(options), EconDecision(EconAction.ALL_IN, f'按{loss}再输一轮可能出局，优先搜可上场的质量',
                                                keep_gold=0, roll_budget=gold)

    if level not in (8, 9) or state.stage_tuple < (4, 2) or not advice.target:
        return tuple(options), None
    on_board = {unit.name: unit.star for unit in state.board if unit.known}
    carries = advice.target.comp.carries
    carry = max(carries, key=lambda hero: hero.is_carry, default=None)
    minimum_star = 3 if carry and advice.target.comp.style == 'reroll' and carry.star_target == 3 else 2
    ready = (state.phase == Phase.PLANNING and not state.viewing and carry is not None
             and on_board.get(carry.name, 0) >= minimum_star)
    if level == 8:
        chase, viable = _three_star_option(state, db, rules, pool, core, owned, on_board, mode,
                                            owned if taken is None else taken)
        if chase:
            options.append(chase)
        if not ready:
            options.append(RouteOption('留 8 补关键二星', refresh, '当前主 C 或上阵名单尚未确认达标'))
        if next_level and ready and lives is not None and lives >= 2 and immediate is None and not viable:
            buys, cost = next_level
            if addition:
                reserve = 2 * refresh + min((hero.cost for hero in carries if hero.cost >= 4), default=4)
                reason = f'已有两星主 C，上 9 能立即补 {addition}，并留搜牌预算'
            else:
                reserve = max(16, 4 * refresh + 5)
                reason = '主 C 已成型，上 9 搜高费补强，并留搜牌预算'
                options.append(RouteOption('上 9 搜高费补强', cost, '主 C 已成型且容错安全，升 9 后保留搜牌经济'))
            if gold >= cost + reserve:
                return tuple(options), EconDecision(EconAction.LEVEL, reason,
                                                    keep_gold=gold - cost, xp_buys=buys)
        if chase and viable and ready and lives is not None and lives >= 2:
            basis = '参考卡池' if chase.reference_pool else '可见牌池'
            return tuple(options), EconDecision(EconAction.ROLL, f'{chase.label}，{basis}与预算满足情景门槛',
                                                keep_gold=0, roll_budget=gold)
        return tuple(options), None

    champion = db.hero(carry.name) if carry else None
    if next_level and champion and champion.cost >= 7:
        immediate_purchases = max(0, 3 - owned[champion.name]) * champion.cost
        total = next_level[1] + immediate_purchases + 2 * refresh
        reason = ('留足升 10、二星购牌和刷新预算，任务完成以己方见牌确认' if ready else '先补现有棋盘，稳住血量')
        options.append(RouteOption(f'准备上 10 找 {champion.name}', total, reason))
    return tuple(options), None
