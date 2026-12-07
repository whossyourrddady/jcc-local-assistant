"""Compose locally supported economy branches from the current round's evidence."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from jccbrain.core.models import COPIES_PER_STAR, GameState, Phase
from jccbrain.core.rules import SetRules
from jccbrain.engine.early_economy import alternating, price_stage2
from jccbrain.engine.economy import EconAction, EconDecision
from jccbrain.engine.items import equipment_catalog_matches, equipment_item, equipment_removers, held
from jccbrain.engine.match_observations import MatchObservation
from jccbrain.engine.odds import PoolState, known_taken, prob_with_gold, strategy_pool
from jccbrain.engine.placement import ScoringMode
from jccbrain.engine.position_advice import position_hint
from jccbrain.engine.rank_actions import RouteOption, compare_routes, level_purchase

if TYPE_CHECKING:
    from jccbrain.data.db import GameDB
    from jccbrain.data.models import Comp, Hero
    from jccbrain.engine.advisor import Advice


@dataclass(frozen=True)
class RoundPreferences:
    deny: frozenset[str] = frozenset()
    abandoned: frozenset[str] = frozenset()


@dataclass
class RoundPlan:
    action: EconDecision | None = None
    notes: list[str] = field(default_factory=list)
    core: dict[str, str] = field(default_factory=dict)
    flex: dict[str, str] = field(default_factory=dict)
    deny: dict[str, str] = field(default_factory=dict)
    stop_targets: tuple[str, ...] = ()
    unlock: str = ''
    position: str = ''
    routes: tuple[RouteOption, ...] = ()
    reference_pool: bool = False


def _fresh_opponents(advice, eliminated):
    return [row for row in advice.opponents if row['loaded'] and row['hp'] != 0 and row['round']
            and row['stale_rounds'] <= 1 and row['name'] not in eliminated and (row['slot'] is not None or row['name'])]


def _holdings(row):
    counts: Counter[str] = Counter()
    for unit in row['units']:
        counts[unit['name']] += COPIES_PER_STAR.get(unit['star'], 1)
    return counts


def _committed(row, hero, db, items):
    inference = row.get('inference')
    if inference and inference['lock'] == 'locked' and hero.id in inference['contested_ids']:
        return True
    for unit in row['units']:
        if unit['name'] != hero.name or unit['zone'] != 'board':
            continue
        if unit['star'] >= 2:
            return True
        gear = [db.equipment_profiles[item.id] for entry in unit['items'] if (item := equipment_item(entry, db, items))]
        if any(profile.versatility == '专装' and hero.pool_id in profile.hero_ids for profile in gear):
            return True
        if sum(profile.versatility in ('专装', '半锁') and hero.pool_id in profile.hero_ids for profile in gear) >= 2:
            return True
    return False


def check_deny_targets(state, db, alive, rows, requested=frozenset()) -> dict[str, str]:
    if not state.bench_has_space or state.gold is None:
        return {}
    targets = {}
    for row in rows:
        for name, copies in _holdings(row).items():
            hero = db.hero(name)
            if not hero or hero.cost > state.gold or hero.tier < 4 or copies >= 9:
                continue
            needed = 5 if hero.tier == 4 else 4
            if hero.id in requested:
                needed -= 1
            elif alive is None or alive > 4:
                continue
            if copies >= needed:
                targets[name] = f'卡三星 · 对手已持 {copies} 张'
    return targets


def _flex_targets(state, advice, db, primary, owned):
    if advice.locked or state.stage not in ('4-1', '4-2') or not equipment_catalog_matches(state, db):
        return []
    by_name = {item.name: item for item in db.items.values()}
    available = {by_name[name].id for name in held(GameState(item_bench=state.item_bench), db).completed if name in by_name}
    worn = {}
    if not state.units_stale:
        for unit in state.units:
            worn.setdefault(unit.name, set()).update(item.id for entry in unit.items
                                                      if (item := equipment_item(entry, db, by_name)))
        if equipment_removers(state, db):
            available.update(worn.get(primary.name, ()))
    primary_items = {by_name[name].id for name in primary.items if name in by_name}
    alternatives = set()
    for match in advice.comps[1:]:
        for carry in match.comp.carries:
            hero = db.hero(carry.name)
            if not hero or hero.tier != 4 or hero.name == primary.name or owned[hero.name] >= 3:
                continue
            requested = {by_name[name].id for name in carry.items if name in by_name}
            shared = primary_items & requested & (available | worn.get(hero.name, set()))
            usable = [profile for id in shared if (profile := db.equipment_profiles[id]).versatility != '专装'
                      or hero.pool_id in profile.hero_ids]
            if len(usable) >= 2:
                alternatives.add(hero.name)
    return sorted(alternatives, key=lambda name: (-owned[name], name))[:3]


def _race(state: GameState, rules: SetRules, pool: PoolState | None, db: GameDB, plan: RoundPlan, hero: Hero,
          owned: Counter[str], rows: list[dict], observed: MatchObservation, taken: Counter[str]) -> None:
    main = hero.name
    contested = [(row, count) for row in rows if (count := _holdings(row)[main])]
    copies = sum(count for _, count in contested)
    if not copies:
        return
    needed = 3 - owned[main]
    items = {item.name: item for item in db.items.values()}
    commitments = [count for row, count in contested if _committed(row, hero, db, items)]
    strong_commitment = len(commitments)
    alternatives = '，平替看 ' + '、'.join(plan.flex) if plan.flex else ''
    pool, is_reference = strategy_pool(db, rules, taken, hero, pool)
    if (pool is None or rules.borrowed or state.level is None
            or (not state.odds and state.level not in rules.level_odds) or state.gold is None):
        contest = f'可见对手持有 {main} 共 {copies} 张'
        if (copies >= 3 and owned[main] <= 1) or strong_commitment >= 2:
            contest += '，两星争抢风险高'
        plan.notes.append(contest + '。当前未核实单卡概率' + alternatives)
        return

    plan.reference_pool = is_reference
    reference = '（参考卡池）' if is_reference else ''
    vital = observed.vital
    level, funds = state.level, state.gold
    odds = [chance / 100 for chance in state.odds] if state.odds else None
    now = prob_with_gold(pool, main, needed, level, funds, odds)
    income = rules.early_income
    if not income or state.stage != '4-1' or vital.hp is None:
        plan.notes.append(f'{main} 可见占牌 {copies} 张，按已知牌池和当前预算补二星约 {now:.0%}'
                          + alternatives + reference)
        return
    waiting = pool.copy()
    for count in commitments:
        waiting.taken[main] += max(0, 3 - count)
    streak_bonus = rules.streak_bonus(abs(observed.streak)) if observed.streak else 0
    next_gold = funds + income.base_gold + rules.interest(funds) + streak_bonus
    later = prob_with_gold(waiting, main, needed, level, next_gold, odds)
    alternatives_now = {name: prob_with_gold(pool, name, 3 - owned[name], level, funds, odds)
                        for name in plan.flex}
    pivot = max(alternatives_now, key=alternatives_now.get, default=None)
    if pivot and alternatives_now[pivot] > max(now, later) + .12:
        plan.notes.append(f'先拿能接装的 {pivot}，条件搜牌情景下更容易补出二星{reference}')
    elif strong_commitment and now > later + .08:
        plan.action = EconDecision(EconAction.ROLL, f'4-1 先补 {main} 二星，同行再补牌后预计更难拿{reference}',
                                   keep_gold=0, roll_budget=funds)
    elif later > now + .08 and vital.typical_lives_left is not None and vital.typical_lives_left >= 2:
        plan.action = EconDecision(EconAction.SAVE, f'{main} 留到 4-2 多一轮经济再搜，当前仍有容错{reference}', keep_gold=funds)
    plan.notes.append(f'{main} 现在补二星 {now:.0%}，同行补牌后等到 4-2 的同人口情景 {later:.0%}{reference}')


def _unlock_plan(state, db, comp, observed, rules, abandoned) -> str:
    if not rules.unit_unlocks or state.stage_tuple is None or state.stage_tuple < (2, 1):
        return ''
    for carry in comp.carries:
        hero = db.hero(carry.name)
        if not hero or hero.name in observed.unlocked or hero.id in abandoned:
            continue
        task = next((row for row in hero.unlock_conditions if row.visible and row.description), None)
        if not task:
            continue
        lives = observed.vital.typical_lives_left
        target_level = re.search(r'(\d+)\s*(?:级|人口)', task.description + ' ' + task.task_tips)
        level = int(target_level[1]) if target_level else None
        if (hero.cost >= 7 or level and level >= 9) and state.stage_tuple < (4, 1):
            continue
        if lives is not None and lives <= 1:
            return f'本轮暂缓解锁 {hero.name}，优先补能上场的战力'
        if (level is not None and state.level is not None and state.level >= level
                and state.gold is not None and state.gold < hero.cost):
            return f'本轮暂缓解锁 {hero.name}，购牌至少需要 {hero.cost} 金'
        if level and state.level and state.gold is not None and state.level == level - 1 and hero.cost >= 7:
            purchase = level_purchase(state, rules, level)
            if purchase:
                budget = purchase[1] + 3 * hero.cost + 2 * (state.refresh_cost or rules.refresh_cost)
                if state.gold < budget:
                    return f'{state.stage} 先稳住 {state.level} 级，升 {level} 找 {hero.name} 预留至少 {budget} 金（含二星购牌费）'
        route = f'，目标 {level} 级' if level else ''
        method = ' · '.join(dict.fromkeys(filter(None, (task.description, task.task_tips))))
        return f'{state.stage} 检查解锁 {hero.name}{route} · {method}'
    return ''


def _stop_candidates(comp: Comp, db: GameDB, owned: Counter[str], core_names: Iterable[str],
                     flex_names: Iterable[str]) -> tuple[str, ...]:
    carries = [hero.name for hero in comp.heroes if hero.is_carry]
    if not carries:
        return tuple(core_names)
    if comp.style == 'reroll':
        return tuple(carries)
    candidates = [*carries, *flex_names]
    if owned[carries[0]] >= 3:
        candidates.extend(entry.name for entry in comp.heroes if entry.is_subcarry
                          or (entry.is_core and (hero := db.hero(entry.name)) and hero.tier >= 4))
    return tuple(dict.fromkeys(candidates))


def plan_round(state: GameState, advice: Advice, db: GameDB, rules: SetRules, observed: MatchObservation,
               pool: PoolState | None, mode: ScoringMode, preferences: RoundPreferences = RoundPreferences(),
               *, extra_taken: dict[str, int] | None = None) -> RoundPlan:
    plan = RoundPlan()
    vital = observed.vital
    if state.phase != Phase.PLANNING or state.viewing:
        return plan
    step = state.stage_tuple
    opponents = _fresh_opponents(advice, observed.eliminated)
    plan.deny = check_deny_targets(state, db, vital.alive, opponents, preferences.deny)
    owned = state.owned_copies()
    taken = owned
    if (pool is None or not rules.pool_odds_available) and rules.reference_pool_size:
        scouted: Counter[str] = Counter()
        for row in opponents:
            scouted.update(_holdings(row))
        taken = known_taken(owned, scouted, extra_taken or {})
    if advice.target:
        comp = advice.target.comp
        plan.core = {hero.name: '必拿' for hero in comp.heroes if hero.is_core or hero.is_carry}
        carry = max(comp.carries, key=lambda hero: hero.is_carry, default=None)
        if carry:
            plan.flex = dict.fromkeys(_flex_targets(state, advice, db, carry, owned), '同装平替')
            if (state.stage in ('4-1', '4-2') and owned[carry.name] < 3
                    and (hero := db.hero(carry.name)) and hero.tier == 4):
                _race(state, rules, pool, db, plan, hero, owned, opponents, observed, taken)
        plan.stop_targets = tuple(name for name in _stop_candidates(comp, db, owned, plan.core, plan.flex)
                                  if owned[name] < 3)
        plan.unlock = _unlock_plan(state, db, comp, observed, rules, preferences.abandoned)
        candidates = observed.candidate_names
        if candidates is None and step and step >= (5, 1) and observed.likely_next_names:
            plan.position = position_hint(state, advice, db, opponents, observed.likely_next_names)
        if not plan.position:
            plan.position = position_hint(state, advice, db, opponents, candidates)

    if (step and step[0] == 2 and 1 <= step[1] <= 6 and rules.early_income and rules.streak_gold
            and state.gold is not None and advice.econ):
        if alternating(observed.results):
            plan.notes.append('近期可见血量变化呈胜负交替，比较提质保连胜和留钱养经济')
        elif observed.streak is not None and observed.streak >= 3:
            spent = (state.xp_cost or rules.xp_cost) * advice.econ.xp_buys
            future = .5  # Common follow-on scenario, not a predicted lobby win rate.
            price = price_stage2(rules, step[1], state.gold, observed.streak, spent,
                                 (0., future), (1., future))
            observed_label = '可见血量推测的' if observed.streak_inferred else '当前'
            plan.notes.append(f'{observed_label}连胜若能保住，带到 2-7 的情景投入上限约 {price.max_spend} 金')
            ready = next((item for item in advice.item_plan if item['action'] == '合成' and item['ready']), None)
            if ready and spent > price.max_spend:
                plan.notes.append(f'提前升级高过保连胜情景预算，可先考虑合成 {ready["item"]} 给 {ready["give_to"]}')
        elif observed.streak is not None and observed.streak <= -2:
            priority = '，兼顾 2-4 选秀顺位' if step[1] < 4 else ''
            plan.notes.append(f'延续连败时优先集火能换掉的敌方棋子，少掉血{priority}')

    routes, decision = compare_routes(state, advice, db, rules, vital, plan.core, pool, mode, taken=taken)
    plan.routes = routes
    if decision is not None and (vital.typical_lives_left == 0 or plan.action is None):
        plan.action = decision
    return plan
