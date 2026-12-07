from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import make_state
from jccbrain.context import AppContext
from jccbrain.core.models import GameState, Phase, Player, ShopSlot, Unit
from jccbrain.core.rules import load_rules
from jccbrain.core.settings import Settings
from jccbrain.data.db import GameDB
from jccbrain.data.equipment import build_equipment_profiles
from jccbrain.data.models import Augment, CompHero, Item, UnlockCondition
from jccbrain.engine.advisor import Advice, BuyAdvice
from jccbrain.engine import pc_strategy
from jccbrain.engine.early_economy import price_stage2
from jccbrain.engine.economy import EconAction, EconDecision, decide
from jccbrain.engine.match_observations import MatchObservation, MatchObservations, PlayerVitalState
from jccbrain.engine.odds import PoolState, strategy_pool
from jccbrain.engine.pc_scouting import PcScouting
from jccbrain.engine.pc_strategy import RoundPlan, check_deny_targets, plan_round
from jccbrain.engine.placement import ScoringMode, evaluate_placement_dist, utility_bounds
from jccbrain.engine.rank_actions import compare_routes
from jccbrain.engine.scout import ScoutBook
from jccbrain.hud.protocol import build_shop_highlights, render_frame
from jccbrain.hud.state_machine import HudMode, PcHudStateMachine
from jccbrain.modes.base import ModeSink
from jccbrain.modes.pc_assistant import PcAssistantMode
from jccbrain.webui.serialize import advice as serialize_advice


def test_the_same_placement_objective_prices_both_survival_and_upside():
    safe = evaluate_placement_dist({4: 1})
    exposed = evaluate_placement_dist({1: .5, 7: .5})
    upside = evaluate_placement_dist({1: .5, 4: .5})
    assert (safe.expected_utility, exposed.expected_utility, upside.expected_utility) == (10, 1, 26)
    assert upside.expected_utility > evaluate_placement_dist({3: 1}).expected_utility
    assert utility_bounds(4., .5, .5, ScoringMode.CLIMB_MASTER) == pytest.approx((2/3, 1))
    linear = ScoringMode.LINEAR_AVP
    assert evaluate_placement_dist({4: 1}, linear).expected_utility == (
        evaluate_placement_dist({1: 1, 7: 1}, linear).expected_utility)


def test_stage_two_budget_respects_streak_interest_and_pve_payout():
    rules = load_rules('Mode19_S20')
    parts = price_stage2(rules, 6, 19, 4, 4, (0., .5), (1., .5))
    assert (parts.hold_value, parts.spend_value, parts.max_spend) == (32, 33, 5)
    assert price_stage2(rules, 4, 19, 4, 0, (.8, .5), (.8, .5)).hold_value == (
        price_stage2(rules, 5, 19, 4, 0, (.5, .5), (.5, .5)).hold_value)


def test_vital_memory_estimates_from_observed_damage_and_unlock_is_own_only():
    rules = load_rules('Mode19_S20')
    book = MatchObservations()
    first = GameState.from_dict(make_state(stage='4-1', hp=40))
    state = GameState.from_dict(make_state(stage='4-2', hp=28))
    book.observe(first, rules, {'娑娜'})
    known = book.observe(state, rules, {'娑娜'})
    assert known.vital.typical_lives_left == 2
    foreign = replace(state, viewing={'slot': 1}, board=[Unit('娑娜')])
    assert not book.observe(foreign, rules, {'娑娜'}).unlocked
    assert not book.observe(replace(state, bench=[Unit('娑娜')]), rules, {'娑娜'}).unlocked
    assert book.observe(replace(state, board=[Unit('娑娜')]), rules, {'娑娜'}).unlocked == {'娑娜'}
    blank = replace(state, hp=None)
    estimated = book.observe(blank, rules, set()).vital
    assert estimated.hp == 28 and estimated.is_estimated and estimated.hp_range is None
    later = book.observe(replace(blank, stage='4-3'), rules, set()).vital
    assert later.hp_range == (16, 28) and later.typical_lives_left == 1
    book.reset()
    assert book.observe(blank, rules, set()).vital.hp is None
    assert decide(blank, rules).action is EconAction.NONE


def test_candidate_and_battle_identity_require_explicit_evidence():
    rules = load_rules('Mode19_S20')
    history = MatchObservations()
    players = [{'name': '另一位', 'hp': 50, 'slot': 4}, {'hp': 40, 'self': True, 'slot': 0},
               {'name': '出局方', 'hp': 0, 'slot': 6}]
    start = GameState.from_dict(make_state(stage='4-1', hp=40, players=players, verified_candidate_slots=[4]))
    observation = history.observe(start, rules, set())
    assert observation.candidate_names == ('另一位',) and observation.eliminated == {'出局方'}
    assert history.observe(replace(start, players_stale=True), rules, set()).candidate_names is None
    history.observe(replace(start, phase=Phase.COMBAT, opponent={'name': '另一位'}), rules, set())
    end = GameState.from_dict(make_state(stage='4-2', hp=27, players=players))
    latest = history.observe(end, rules, set())
    assert (latest.engagements[-1].opponent, latest.engagements[-1].lost_hp) == ('另一位', 13)


def test_8_to_9_and_rescue_compare_cash_with_a_visible_immediate_upgrade(db):
    rules = load_rules('Mode19_S20')
    comp = db.comp('104')
    carry = replace(comp.carries[0], name='厄斐琉斯', cost=4, star_target=2)
    advice = Advice('5-1', Phase.PLANNING, comps=[SimpleNamespace(comp=replace(comp, heroes=[carry]))])
    level8 = GameState(stage='5-1', phase=Phase.PLANNING, gold=65, level=8, xp=(32, 68), board_count=(8, 8),
                       board=[Unit('厄斐琉斯', 2), *[Unit('奥恩') for _ in range(7)]],
                       bench=[Unit('远古石甲虫', 2, 'bench')])
    vital = PlayerVitalState(60, False, (11, 17), 6)
    mode = ScoringMode.CLIMB_MASTER
    core = {'厄斐琉斯': '必拿'}
    routes, decision = compare_routes(level8, advice, db, rules, vital, core, None, mode)
    assert decision.action is EconAction.LEVEL and decision.xp_buys == 9
    assert any(route.label.startswith('上 9') and route.cost == 36 for route in routes)
    rescue = replace(level8, gold=40, board=[Unit('厄斐琉斯')], bench=[Unit('厄斐琉斯', zone='bench')],
                     shop_open=True, shop=[ShopSlot('厄斐琉斯', 4, confidence=.95)])
    routes, decision = compare_routes(rescue, advice, db, rules, replace(vital, hp=10), core, None, mode)
    assert any(route.label == '买 厄斐琉斯 升星' for route in routes)
    assert decision.action is EconAction.NONE and '先买' in decision.reason


def test_rolldown_requires_shop_replacements_and_returns_to_confirmed_finals():
    machine = PcHudStateMachine()
    values = PlayerVitalState(25, False, (12, 16), 3)

    def state(names, phase=Phase.PLANNING):
        return GameState(stage='4-2', phase=phase, shop_open=True,
                         shop=[ShopSlot(name, 4, confidence=.9) if name else None for name in names])

    first = state(['甲', '乙', '丙', None, None])
    machine.update(first, values, 0)
    machine.update(state(['甲', None, '丙', None, None]), values, 300)
    assert machine.mode is HudMode.FINALS_POSITIONING
    machine.update(state(['丁', '戊', '己', None, None]), values, 1000)
    assert machine.mode is HudMode.FINALS_POSITIONING
    current = state(['甲', '乙', '丙', None, None])
    assert machine.update(current, values, 3500) == 10000
    assert machine.mode is HudMode.ROLL_DOWN_MINIMAL
    assert machine.update(current, replace(values, alive=None), 13499) == 1
    machine.update(current, values, 13500)
    assert machine.mode is HudMode.FINALS_POSITIONING
    machine.update(current, values, 14000, manual=True)
    machine.update(replace(current, phase=Phase.COMBAT), values, 14001)
    assert machine.mode is HudMode.FINALS_POSITIONING


def test_shop_marks_require_matching_confidence_and_keep_secondary_reasons():
    game = GameState(stage='4-2', phase=Phase.PLANNING, gold=8, shop_open=True,
                     shop=[ShopSlot('甲', 4, confidence=.9), ShopSlot('乙', 4, confidence=.77),
                           None, ShopSlot('丙', 4, confidence=.9), ShopSlot('丁', 4, confidence=.9)])
    plan = RoundPlan(core={'甲': '必拿', '乙': '必拿'}, flex={'甲': '平替', '丁': '平替'},
                     deny={'甲': '卡三星', '丙': '卡三星'})
    buys = [BuyAdvice(0, '甲', 4, '', 1), BuyAdvice(1, '乙', 4, '', 1)]
    marks = build_shop_highlights(game, plan, buys, HudMode.ROLL_DOWN_MINIMAL)
    assert [mark.kind for mark in marks] == ['gold_core', 'red_deny', 'blue_flex']
    assert marks[0].secondary == ('卡三星', '平替') and marks[0].width == 5
    assert [mark.slot for mark in marks] == [0, 3, 4]


def test_game_top_hint_keeps_detail_only_in_the_companion_payload():
    game = GameState(stage='4-2', phase=Phase.PLANNING, gold=35)
    observation = MatchObservation(PlayerVitalState(29, False, (10, 14), 6), None, (), False, frozenset())
    advice = Advice(game.stage, game.phase, headline='本轮先补两星再转阵',
                    econ=EconDecision(EconAction.ROLL, '金币够补主坦，成型后重新看同行', keep_gold=20))
    frame = render_frame(game, advice, observation, HudMode.NORMAL_ECON, 0, 0, 0, ())
    assert frame['top_hint'] == '搜牌 · 留 20 金'
    assert frame['title'] == advice.headline and frame['panel']['reason'] == advice.econ.reason
    roll = render_frame(replace(game, gold=20), advice, observation, HudMode.ROLL_DOWN_MINIMAL, 5000, 0, 0, ())
    assert roll['top_hint'] == '停止刷新' and roll['panel']['stop_met']


def test_deny_uses_actual_purchase_price(db):
    game = GameState(phase=Phase.PLANNING, gold=6, level=9)
    hero = db.heroes_by_name['远古巨龙']
    db.heroes_by_name['远古巨龙'] = replace(hero, cost=7)
    row = {'units': [{'name': '远古巨龙', 'star': 2}, {'name': '远古巨龙', 'star': 2}]}
    assert not check_deny_targets(game, db, 3, [row])
    assert '远古巨龙' in check_deny_targets(replace(game, gold=7), db, 3, [row])


def test_pc_offer_overrides_raw_rank_and_excludes_spent_reroll_slots(db):
    settings = Settings()
    ctx = AppContext(settings)
    ctx.db = db
    ctx.rules = load_rules('Mode19_S20')
    for key, name, description in [('another', '本金增值', '额外获得金币'), ('new', '金币滚滚', '金币与利息'),
                                   ('item', '锻造器', '获得一件成装')]:
        augment = Augment(key, name, 2, description)
        db.augments[key] = db.augments_by_name[name] = augment
    db.augment_stats = [{'source': 'dataj', 'comp_id': '', 'stage': '4-2', 'cohort': '测试', 'sample_count': 200,
                         'name': name, 'avg_placement': average, 'top4_rate': top4, 'first_place_rate': first}
                        for name, average, top4, first in [('金币滚滚', 3.2, .65, .22), ('飞升', 4.2, .55, .13),
                                                           ('锻造器', 5.4, .3, .05)]]
    mode = PcAssistantMode(ctx, ModeSink())
    offers = [{'name': '金币滚滚', 'slot': 0, 'refresh': True}, {'name': '飞升', 'slot': 1, 'refresh': True},
              {'name': '锻造器', 'slot': 2, 'refresh': True}]
    game = make_state(stage='4-2', phase='augment', gold=36, augments=offers,
                      augments_taken=['存心失利', '本金增值'],
                      item_bench=[{'name': '无尽之刃', 'kind': '成型装备'}] * 4)
    mode.publish(GameState.from_dict(game))
    frame = serialize_advice(mode.snapshot[2])
    assert frame['live_intel']['augment_pick'] == '飞升'
    assert frame['live_intel']['augment_offer']['reroll_order'] == (0, 2)
    assert frame['live_intel']['augment_offer']['economy_picks'] == 2
    offers[0] = {**offers[0], 'refresh': False}
    mode.publish(GameState.from_dict(game))
    assert 0 not in mode.snapshot[2].live_intel['augment_offer']['reroll_order']


def _level_eight(db: GameDB, gold: int = 70, hp: int = 60) -> tuple[GameState, Advice]:
    champion = db.hero('厄斐琉斯')
    carry = CompHero(champion.id, champion.name, champion.cost, is_carry=True)
    comp = replace(db.comp('104'), heroes=[carry])
    state = GameState(stage='5-1', phase=Phase.PLANNING, level=8, gold=gold, xp=(32, 68), hp=hp,
                      board_count=(8, 8), board=[Unit(carry.name, 2), *[Unit('奥恩') for _ in range(7)]],
                      players=[Player('我', hp, True), Player('对手', 70)])
    return state, Advice(state.stage, state.phase, comps=[SimpleNamespace(comp=comp)])


def test_stage_five_reference_damage_supports_healthy_level_nine(db: GameDB) -> None:
    rules = load_rules('Mode19_S20')
    state, advice = _level_eight(db)
    history = MatchObservations()
    for stage in ('4-5', '4-6', '4-7'):
        history.observe(replace(state, stage=stage), rules, set())
    observed = history.observe(state, rules, set())
    assert observed.vital.damage_is_fallback is True
    assert observed.vital.damage_range == (14, 20) and observed.vital.typical_lives_left == 3
    _, decision = compare_routes(state, advice, db, rules, observed.vital, {}, None, ScoringMode.CLIMB_MASTER)
    assert decision.action is EconAction.LEVEL and decision.keep_gold == 34
    hud = render_frame(state, advice, observed, HudMode.NORMAL_ECON, 0, 0, 0, ())
    assert '约可承受 3 次参考失血' in hud['panel']['vital']


def test_stage_five_reference_damage_triggers_rescue_at_twelve_hp(db: GameDB) -> None:
    rules = load_rules('Mode19_S20')
    state, advice = _level_eight(db, hp=12)
    observed = MatchObservations().observe(state, rules, set())
    assert observed.vital.damage_is_fallback is True and observed.vital.typical_lives_left == 0
    _, decision = compare_routes(state, advice, db, rules, observed.vital, {}, None, ScoringMode.CLIMB_MASTER)
    assert decision.action is EconAction.ALL_IN and '阶段参考失血' in decision.reason


def test_observed_damage_replaces_stage_reference_and_missing_hp_stays_unknown() -> None:
    rules = load_rules('Mode19_S20')
    history = MatchObservations()
    first = GameState(stage='4-1', phase=Phase.PLANNING, hp=40)
    missing = history.observe(replace(first, hp=None), rules, set()).vital
    assert missing.hp is None and missing.typical_lives_left is None
    history.observe(first, rules, set())
    second = replace(first, stage='4-2', hp=None)
    estimated = history.observe(second, rules, set()).vital
    assert estimated.hp_range == (25, 40) and estimated.damage_is_fallback is True
    observed = history.observe(replace(second, hp=28), rules, set())
    vital = observed.vital
    assert vital.damage_range == (12, 12) and vital.typical_lives_left == 2
    assert vital.damage_is_fallback is False
    hud = render_frame(second, Advice(second.stage, second.phase), observed, HudMode.NORMAL_ECON, 0, 0, 0, ())
    assert '约可承受 2 次常见失血' in hud['panel']['vital']
    assert load_rules(18).stage_damage_fallback == {}


@pytest.mark.parametrize('gold,should_level', [(70, True), (52, True), (51, False), (42, False)])
def test_level_nine_without_bench_requires_search_reserve(db: GameDB, gold: int, should_level: bool) -> None:
    state, advice = _level_eight(db, gold=gold)
    vital = PlayerVitalState(60, False, (14, 20), 6)
    routes, decision = compare_routes(state, advice, db, load_rules('Mode19_S20'), vital, {}, None,
                                      ScoringMode.CLIMB_MASTER)
    assert any(route.label == '上 9 搜高费补强' and route.cost == 36 for route in routes)
    if should_level:
        assert decision.action is EconAction.LEVEL and (decision.keep_gold, decision.xp_buys) == (gold - 36, 9)
    else:
        assert decision is None


@pytest.mark.parametrize('carry_to_upgrade', ['厄斐琉斯', '远古巨龙'])
def test_rolldown_stops_for_carry_or_flex_but_ignores_low_cost_core(db: GameDB, carry_to_upgrade: str) -> None:
    primary = db.hero('厄斐琉斯')
    low_core = db.hero('峡谷迅捷蟹')
    flex = replace(db.hero('远古巨龙'), cost=4, shop_tier=4)
    db.heroes[flex.id] = db.heroes_by_name[flex.name] = flex
    extra = Item('test-carry-item', '测试输出装', '成型装备')
    db.items[extra.id] = extra
    db.equipment_profiles = build_equipment_profiles(db.items, db.heroes, db.heroes_by_name, (), db.season_id,
                                                      db.game_version)
    shared = ('无尽之刃', extra.name)
    state = GameState(stage='4-2', phase=Phase.PLANNING, gold=48, level=8,
                      board=[Unit(primary.name), Unit(low_core.name)],
                      bench=[Unit(low_core.name, zone='bench'), Unit(flex.name, zone='bench')],
                      item_bench=[{'name': name} for name in shared])
    comp = db.comp('104')
    roster = [CompHero(primary.id, primary.name, 4, is_carry=True, items=shared),
              CompHero(low_core.id, low_core.name, low_core.cost, is_core=True)]
    alternative = CompHero(flex.id, flex.name, 4, is_carry=True, items=shared)
    advice = Advice(state.stage, state.phase,
                    comps=[SimpleNamespace(comp=replace(comp, heroes=roster)),
                           SimpleNamespace(comp=replace(comp, id='alt', heroes=[alternative]))],
                    econ=EconDecision(EconAction.ROLL, '补两星', keep_gold=30))
    observed = MatchObservation(PlayerVitalState(60, False, (14, 20), 6), None, (), False, frozenset())
    plan = plan_round(state, advice, db, load_rules('Mode19_S20'), observed, None, ScoringMode.CLIMB_MASTER)
    assert low_core.name in plan.core and plan.stop_targets == (primary.name, flex.name)
    result = replace(state, board=[Unit(primary.name), Unit(low_core.name, 2)], bench=[Unit(flex.name, zone='bench')])
    hud = render_frame(result, advice, observed, HudMode.ROLL_DOWN_MINIMAL, 9000, 0, 0, plan.stop_targets)
    assert not hud['panel']['stop_met']
    assert '留 30 金停 · 厄斐琉斯、远古巨龙任一二星即停' == hud['title']
    result.board = [Unit(low_core.name, 2), Unit(carry_to_upgrade, 2)]
    hud = render_frame(result, advice, observed, HudMode.ROLL_DOWN_MINIMAL, 9000, 0, 0, plan.stop_targets)
    assert hud['panel']['stop_met']


def _scouted(name: str, stage: str, *units: dict) -> dict:
    return {'name': name, 'round': stage, 'loaded': True, 'hp': 35, 'slot': None,
            'stale_rounds': 0, 'units': list(units)}


def test_unknown_bench_unit_does_not_hide_known_strategy_evidence(db: GameDB) -> None:
    state, advice = _level_eight(db)
    enemy = db.hero('远古巨龙')
    db.heroes_by_name[enemy.name] = replace(enemy, skill_desc='击中直线对手')
    state.board[0].x = .75
    state.bench = [Unit('?0', zone='bench', slot=0), Unit('远古石甲虫', 2, 'bench', slot=2)]
    state.units_stale = True
    state.shop_open = True
    state.shop[0] = ShopSlot(enemy.name, enemy.cost, confidence=.94)
    advice.opponents = [_scouted('对手', state.stage,
                                  {'name': enemy.name, 'star': 2, 'zone': 'board', 'x': .25},
                                  {'name': enemy.name, 'star': 1, 'zone': 'bench'})]
    observed = MatchObservation(PlayerVitalState(60, False, (14, 20), 3), None, (), False, frozenset())
    plan = plan_round(state, advice, db, load_rules('Mode19_S20'), observed, None, ScoringMode.CLIMB_MASTER)
    assert state.board_reliable and state.bench_has_space and state.units_stale
    assert [mark.kind for mark in build_shop_highlights(state, plan, [], HudMode.NORMAL_ECON)] == ['red_deny']
    assert '避开 远古巨龙 的直线技能' in plan.position
    assert plan.action.action is EconAction.LEVEL and '立即补 远古石甲虫' in plan.action.reason
    hud = render_frame(state, advice, observed, HudMode.ROLL_DOWN_MINIMAL, 5000, 0, 0, ('厄斐琉斯',))
    assert hud['panel']['stop_met']
    viewing = replace(state, viewing={'name': '对手'})
    assert not viewing.board_reliable and not viewing.bench_has_space
    hud = render_frame(viewing, advice, observed, HudMode.ROLL_DOWN_MINIMAL, 5000, 0, 0, ('厄斐琉斯',))
    assert not hud['panel']['stop_met']


@pytest.mark.parametrize('pass_pool', [False, True])
def test_reference_pool_blocks_chase_when_two_visible_copies_are_contested(db: GameDB, pass_pool: bool) -> None:
    rules = load_rules('Mode19_S20')
    state, advice = _level_eight(db)
    state.bench = [Unit('厄斐琉斯', 2, 'bench')]
    advice.opponents = [_scouted('对手', state.stage, *[{'name': '厄斐琉斯', 'star': 1, 'zone': 'bench'}] * 2)]
    observed = MatchObservation(PlayerVitalState(60, False, (14, 20), 5), None, (), False, frozenset())
    pool = PoolState.from_db(db, rules) if pass_pool else None
    plan = plan_round(state, advice, db, rules, observed, pool, ScoringMode.CLIMB_MASTER)
    route = next(route for route in plan.routes if route.label == '放弃追 厄斐琉斯 三星')
    assert route.reference_pool and '参考 10 张池' in route.reason and '剩余拷贝不足' in route.reason
    assert plan.action.action is EconAction.LEVEL
    assert rules.pool_size == {} and not rules.pool_odds_available


def test_reference_race_compares_waiting_and_streak_income_with_flex(db: GameDB,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    rules = load_rules('Mode19_S20')
    primary = db.hero('厄斐琉斯')
    flex = replace(db.hero('远古巨龙'), cost=4, shop_tier=4)
    db.heroes[flex.id] = db.heroes_by_name[flex.name] = flex
    extra = Item('race-flex-item', '测试输出装', '成型装备')
    db.items[extra.id] = extra
    db.equipment_profiles = build_equipment_profiles(db.items, db.heroes, db.heroes_by_name, (), db.season_id,
                                                      db.game_version)
    shared = ('无尽之刃', extra.name)
    state, advice = _level_eight(db, gold=14)
    state.stage = '4-1'
    state.board = [Unit(primary.name)]
    state.bench = [Unit(flex.name, zone='bench') for _ in range(2)]
    state.item_bench = [{'name': name} for name in shared]
    first = CompHero(primary.id, primary.name, 4, is_carry=True, items=shared)
    alternate = CompHero(flex.id, flex.name, 4, is_carry=True, items=shared)
    advice.comps = [SimpleNamespace(comp=replace(db.comp('104'), heroes=[first])),
                    SimpleNamespace(comp=replace(db.comp('104'), id='alt', heroes=[alternate]))]
    locked = _scouted('同行', state.stage, {'name': primary.name, 'star': 1, 'zone': 'board'},
                       {'name': primary.name, 'star': 1, 'zone': 'bench'})
    locked['inference'] = {'lock': 'locked', 'contested_ids': [primary.id]}
    advice.opponents = [locked, _scouted('另一家', state.stage, {'name': primary.name, 'star': 2, 'zone': 'board'})]
    observed = MatchObservation(PlayerVitalState(60, False, (10, 15), 6), 6, (), False, frozenset())
    estimate = Mock(wraps=pc_strategy.prob_with_gold)
    monkeypatch.setattr(pc_strategy, 'prob_with_gold', estimate)
    plan = plan_round(state, advice, db, rules, observed, None, ScoringMode.CLIMB_MASTER)
    assert plan.reference_pool and plan.flex == {flex.name: '同装平替'}
    assert all(note.endswith('（参考卡池）') for note in plan.notes)
    assert any('现在补二星' in note and '4-2' in note for note in plan.notes)
    assert any(f'先拿能接装的 {flex.name}' in note for note in plan.notes)
    now, later, pivot = (call.args for call in estimate.call_args_list)
    assert (now[4], later[4], pivot[4]) == (14, 23, 14)
    assert (now[0].taken[primary.name], later[0].taken[primary.name]) == (6, 7)


def test_reference_pool_ignores_locked_heroes_even_when_in_database_pool(db: GameDB) -> None:
    rules = load_rules('Mode19_S20')
    locked = replace(db.hero('厄斐琉斯'), unlock_conditions=(UnlockCondition('task', '完成才能进池'),))
    db.heroes[locked.id] = db.heroes_by_name[locked.name] = locked
    assert strategy_pool(db, rules, Counter(), locked) == (None, False)
    pool, is_reference = strategy_pool(db, rules, Counter(), db.hero('奥恩'))
    assert is_reference and pool.remaining('奥恩') == 30 and locked.name not in pool.heroes
    assert not rules.pool_odds_available and rules.pool_size == {}


def test_history_orders_late_scouts_without_claiming_verified_candidates(db: GameDB) -> None:
    rules = load_rules('Mode19_S20')
    history = MatchObservations()
    players = [Player('我', 60, True), *(Player(f'玩家{name}', 45, y=.1 + index * .05)
                                      for index, name in enumerate('ABCDE'))]
    state = GameState(stage='4-1', phase=Phase.PLANNING, hp=60, players=players, timer=22)
    history.observe(state, rules, set())
    for combat, following, enemy in [('4-1', '4-2', '玩家A'), ('4-2', '4-3', '玩家B')]:
        history.observe(replace(state, stage=combat, phase=Phase.COMBAT, opponent={'name': enemy}), rules, set())
        history.observe(replace(state, stage=following), rules, set())
    state = replace(state, stage='5-1')
    observed = history.observe(state, rules, set())
    assert observed.candidate_names is None and observed.likely_next_names == ('玩家C', '玩家D', '玩家E')
    scouting = PcScouting(ScoutBook(db))
    scouting.observe(state, observed)
    assert scouting.candidates == ()
    targets, label, _ = scouting.queue(state)
    assert label == '优先看未遇对手' and [scouting.roster[seat].name for seat in targets] == ['玩家C', '玩家D', '玩家E']
    verified = history.observe(replace(state, raw={'verified_candidate_slots': [1]}), rules, set())
    scouting.observe(state, verified)
    assert verified.candidate_names == ('玩家A',) and verified.likely_next_names is None
    assert scouting.queue(state)[:2] == ((scouting.seats['玩家A'],), '看下轮候选')


@pytest.mark.parametrize(
    'stage, candidates, likely_x, threat',
    [('4-6', None, .25, '远古巨龙'),
     ('5-1', None, .25, '绯红树怪'),
     ('5-1', None, .75, '远古巨龙'),
     ('5-1', ('玩家A',), .25, '远古巨龙'),
     ('5-1', ('玩家B',), .75, ''),
     ('5-1', (), .25, '')],
    ids=['before-stage-five', 'prefer-likely', 'fallback', 'prefer-verified', 'verified-no-threat', 'verified-empty'],
)
def test_position_prioritizes_likely_opponents_only_without_verified_candidates(
        db: GameDB, stage: str, candidates: tuple[str, ...] | None, likely_x: float, threat: str) -> None:
    rules = load_rules('Mode19_S20')
    state, advice = _level_eight(db)
    state.stage = stage
    state.board[0].x = .75
    recent, likely = db.hero('远古巨龙'), db.hero('绯红树怪')
    for hero in (recent, likely):
        db.heroes_by_name[hero.name] = replace(hero, skill_desc='击中直线对手')
    advice.opponents = [
        _scouted('玩家A', stage, {'name': recent.name, 'star': 2, 'zone': 'board', 'x': .25}),
        _scouted('玩家B', stage, {'name': likely.name, 'star': 1, 'zone': 'board', 'x': likely_x}),
    ]
    observed = MatchObservation(PlayerVitalState(60, False, (14, 20), 5), None, (), False, frozenset(),
                                candidate_names=candidates, likely_next_names=('玩家B',))
    plan = plan_round(state, advice, db, rules, observed, None, ScoringMode.CLIMB_MASTER)
    assert plan.position == (f'厄斐琉斯 横移一格，避开 {threat} 的直线技能' if threat else '')
