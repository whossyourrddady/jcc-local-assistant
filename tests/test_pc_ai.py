from __future__ import annotations

import json
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
import pytest

from jccbrain.context import AppContext
from jccbrain.core.models import CarouselTarget, GameState, Phase, ShopSlot, Unit
from jccbrain.core.pc_ai import PROPOSAL_START, CallType, DecisionClock, DecisionScope
from jccbrain.core.settings import Settings
from jccbrain.engine.match_observations import MatchObservation, PlayerVitalState
from jccbrain.engine.pc_arbitration import normalized_priors, offer_fork
from jccbrain.engine.pc_consult import Proposal, ProposalStream
from jccbrain.engine.pc_carousel import carousel_choices
from jccbrain.engine.pc_cloud import PcCloud
from jccbrain.engine.pc_coach import PcCoach
from jccbrain.engine.llm import CompletionError, LLMClient
from jccbrain.engine.pc_prompt import PcPrompt
from jccbrain.engine.scout import ScoutBook, ScoutShot


def test_decision_epoch_ignores_timer_hover_and_uncertain_reads():
    clock = DecisionClock()
    rules = SimpleNamespace(interest=lambda gold: min(gold // 10, 5))
    state = GameState(stage='4-1', phase=Phase.PLANNING, timer=25, gold=66, level=8,
                      board=[Unit('青钢影', 1)], item_bench=[{'name': '?i1'}])
    observation = MatchObservation(PlayerVitalState(36, False, (12, 16), 5), None, (), False, frozenset())

    def update(state, observed=observation, batch=0):
        return clock.observe(state, observed, rules, 'selection', (), (), batch).epoch

    assert update(state) == 1
    assert update(replace(state, timer=5, frame=7, raw={'inspecting_unit': '青钢影'},
                          shop=[ShopSlot('另一名')], gold=62, item_bench=[{'name': '?i3'}])) == 1
    assert update(replace(state, gold=None, level=None, units_stale=True, board=[]),
                  replace(observation, vital=replace(observation.vital, is_estimated=True))) == 1
    assert update(replace(state, gold=55)) == 2
    assert update(replace(state, gold=52, board=[Unit('青钢影', 2)])) == 3
    assert update(replace(state, gold=52, board=[Unit('青钢影', 2)]), batch=1) == 4


def test_old_scout_inference_cannot_relabel_new_observations(db, tmp_path):
    book = ScoutBook(db, directory=tmp_path)
    first = ScoutShot(name='对手', round='4-1', board=[Unit('亚索', 1)])
    second = ScoutShot(name='对手', round='4-1', board=[Unit('盖伦', 2)])
    book.update(GameState(stage='4-1'))
    book.add_pc_batch(1, {2: first})
    assert book.apply_pc_inferences(1, {2: {'route': '推断路线'}})
    assert book.view()[0]['inference']['route'] == '推断路线'
    book.add_pc_batch(2, {2: second})
    assert not book.apply_pc_inferences(1, {2: {'route': '过期路线'}})
    assert book.view()[0]['inference'] is None
    assert book.view()[0]['units'][0]['name'] == '盖伦' and book.taken()['盖伦'] == 3


def test_proposal_staleness_and_malformed_stream_footer():
    clock = DecisionClock()
    scope = clock.observe(GameState(stage='4-1', phase=Phase.PLANNING),
                          MatchObservation(PlayerVitalState(30, False, None, 5), None, (), False, frozenset()),
                          None, 'selection', (), (), 0)
    next_scope = replace(scope, stage='4-2', epoch=scope.epoch + 1)
    lock = Proposal('lock', scope, 'lock_comp', '锁定', {}, '')
    risk = Proposal('risk', scope, 'set_risk_mode', '冲分', {}, '')
    assert lock.available(scope, False) and not lock.available(next_scope, False)
    assert risk.available(next_scope, False) and not risk.available(next_scope, True)
    assert not risk.available(replace(next_scope, game_id='another'), False)
    stream = ProposalStream()
    assert stream.feed('先保血。' + PROPOSAL_START[:7]) == '先保血。'
    assert stream.feed(PROPOSAL_START[7:] + '[错误') == '先保血。'
    assert stream.proposals() == []


def test_arbitration_is_only_for_a_comparable_live_offer():
    advice = SimpleNamespace(phase=Phase.AUGMENT, live_intel={'augment_scope': True, 'augment_offer': {
        'best_below_pool': False, 'slots': [
            {'index': 0, 'name': '战力', 'score': 10.},
            {'index': 1, 'name': '装备', 'score': 9.9},
            {'index': 2, 'name': '经济', 'score': 3.},
        ],
    }})
    observation = SimpleNamespace(vital=PlayerVitalState(40, False, (12, 16), 6))
    db = SimpleNamespace(augment=lambda name: SimpleNamespace(id={'战力': '91', '装备': '92', '经济': '93'}[name]))
    options = offer_fork(advice, observation, db)
    assert normalized_priors({'confidence': .5, 'adjustments': [
        {'option_id': 'A:92', 'delta': .14}, {'option_id': '不存在', 'delta': .15},
    ]}, options) == {1: .07}
    low = SimpleNamespace(vital=PlayerVitalState(14, False, (12, 16), 4))
    assert low.vital.typical_lives_left == 0
    assert offer_fork(advice, low, db) == ()


def test_prefix_uses_loaded_patch_and_hero_ids_without_live_values(db, monkeypatch):
    ctx = AppContext(Settings())
    ctx.db = db
    prompt = PcPrompt()
    first, prefix = prompt.messages(CallType.MANUAL_CHAT, ctx, '[LIVE_STATE] 4-1 hp=16')
    second, second_hash = prompt.messages(CallType.LOBBY_ROUTE, ctx, '[SCOUT_BATCH]')
    assert prefix == second_hash and first[0]['content'].split('[COMPS]')[0] == second[0]['content'].split('[COMPS]')[0]
    assert 'hp=16' not in first[0]['content'] and 'H:' in first[0]['content']
    monkeypatch.setattr(db, 'game_version', 'local-patch-test')
    final, changed = prompt.messages(CallType.MANUAL_CHAT, ctx, '[LIVE_STATE] 4-2 hp=9')
    assert changed != prefix and 'local-patch-test' in final[0]['content']
    assert 'hp=9' not in final[0]['content']


def test_carousel_uses_currently_visible_pairs_and_patch_recipe(db):
    item = db.items['1001']
    hero = db.hero('奥恩')
    other = db.hero('厄斐琉斯')
    own = GameState(stage='3-3', phase=Phase.PLANNING, board=[Unit(hero.name)], bench=[Unit(hero.name, zone='bench')])
    prior = SimpleNamespace(item_plan=[{'item': '无尽之刃', 'item_id': '2010',
                                       'missing_ids': [item.id], 'action': '备料'}],
                            round_plan=SimpleNamespace(core={hero.name: '必拿'}, deny={other.name: '实测接近三星'}))
    state = GameState(stage='3-4', phase=Phase.CAROUSEL, carousel_targets=(
        CarouselTarget(hero.id, item.id), CarouselTarget(other.id, item.id), CarouselTarget(hero.id, 'missing')),
        raw={'_equipment_catalog': {'season': db.season_id, 'patch': db.game_version}})
    choices = carousel_choices(state, db, (own, prior))
    assert [(row['priority'], row['hero_id'], row['item_id']) for row in choices] == [
        ('装优先', hero.id, item.id), ('卡对手', other.id, item.id),
    ]
    assert carousel_choices(replace(state, carousel_targets=()), db, (own, prior)) == []
    assert carousel_choices(replace(state, raw={'_equipment_catalog': {'season': db.season_id, 'patch': 'old'}}),
                            db, (own, prior)) == []


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows 原生快扫边界')
def test_windows_sweep_takes_one_verified_frame_per_target_then_returns(monkeypatch):
    import numpy as np

    from jccbrain.core.models import Player
    from jccbrain.vision.eye import pc_scout

    players = [Player(None, 72, True, y=.2), Player('甲', 68, y=.27), Player('乙', 56, y=.34)]
    state = GameState(stage='4-1', phase=Phase.PLANNING, timer=18, players=players)
    window = SimpleNamespace(width=1920, height=1080)
    views = iter(np.full((108, 192, 3), color, np.uint8) for color in (0, 30, 60, 0))
    capture = SimpleNamespace(grab=lambda **_: (next(views), window))
    clicks = []
    monkeypatch.setattr(pc_scout, '_last_input', lambda: 7)
    monkeypatch.setattr(pc_scout, '_click_row', lambda win, player, x: clicks.append((player.name, x)))
    monkeypatch.setattr(pc_scout, 'viewed_player', lambda image, rows: rows[image[0, 0, 0] // 30])
    monkeypatch.setattr(pc_scout, 'pc_bars', lambda *_: [True])
    monkeypatch.setattr(pc_scout, 'has_visible_content', lambda _: True)
    found, error = pc_scout.capture_views(capture, state, players[0], [(1, players[1]), (2, players[2])],
                                         SimpleNamespace(x=.86, w=.105), lambda: False)
    assert not error and list(found) == [1, 2]
    assert [row[0] for row in clicks] == ['甲', '乙', None]


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows 伴随面板尺寸')
def test_companion_bounds_reserve_the_scoreboard_and_shop():
    from jccbrain.webui.win_companion import companion_bounds

    game = SimpleNamespace(x=0, y=0, width=1920, height=1080)
    work = SimpleNamespace(left=0, top=0, right=1920, bottom=1080)
    x, y, width, height = companion_bounds(game, work, 96)
    assert width == 320 and y == 64 and x + width < game.width * .86 and y + height < game.height * .852
    assert companion_bounds(game, work, 96, compact=True)[-1] == 115
def test_strategy_prior_is_deduplicated_and_dropped_on_snapshot_change(db, monkeypatch):
    ctx = AppContext(Settings())
    ctx.db = db
    jobs = []
    refreshes = []
    coach = PcCoach(ctx, lambda fn, *args: fn(*args), lambda _: None, lambda: refreshes.append(True), replay=False)
    monkeypatch.setattr(coach, '_enabled', lambda kind: kind is CallType.STRATEGY_ARB)

    def send(kind, scope, payload, **_):
        job = Future()
        job.set_running_or_notify_cancel()
        jobs.append((kind, scope, payload, job))
        return job

    monkeypatch.setattr(coach, '_send', send)
    observed = MatchObservation(PlayerVitalState(50, False, (11, 15), 5), None, (), False, frozenset())
    state = GameState(stage='4-2', phase=Phase.AUGMENT, timer=21)
    advice = SimpleNamespace(phase=Phase.AUGMENT, live_intel={'augment_offer': {'best_below_pool': False, 'slots': [
        {'index': 0, 'name': '飞升', 'score': 9.},
        {'index': 1, 'name': '存心失利', 'score': 8.9},
        {'index': 2, 'name': '第三项', 'score': 8.},
    ]}})
    monkeypatch.setitem(db.augments_by_name, '第三项', replace(db.augment('飞升'), name='第三项', id='third'))
    monkeypatch.setattr(coach, '_live_payload', lambda options: str(options))
    coach.observe(state, observed, 'lock')
    coach.on_frame(state, advice, observed, False, False)
    coach.on_frame(replace(state, timer=15), advice, observed, False, False)
    assert len(jobs) == 1 and jobs[0][0] is CallType.STRATEGY_ARB and 'A:' in jobs[0][2]
    response = {'confidence': .5, 'adjustments': [{'option_id': f'A:{db.augment("飞升").id}', 'delta': .12}]}
    monkeypatch.setattr(db, 'game_version', 'new-version')
    jobs[0][-1].set_result(response)
    assert not refreshes and coach.priors() is None
    coach.observe(state, observed, 'lock')
    coach.on_frame(state, advice, observed, False, False)
    jobs[1][-1].set_result(response)
    assert refreshes and coach.priors() == {0: .06}


@pytest.mark.parametrize('model,price', [('glm-5.3', None), ('deepseek-compatible', None), ('priced-custom', (2., 3.))])
def test_compatible_model_records_usage_without_pretending_to_know_price(
        model: str, price: tuple[float, float] | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    cfg = Settings().llm
    cfg.provider = 'openai'
    cfg.base_url = 'https://model.example.invalid/v1'
    cfg.api_key = 'isolated-test-key'
    cfg.model = model
    cfg.auto_scout_budget_usd = .05
    if price:
        cfg.manual_input_rate, cfg.manual_output_rate = price
    requests = []
    reply = {'targets': [1], 'scope': 'all_alive', 'reason': '观察棋盘'}

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        usage = {'prompt_tokens': 100, 'completion_tokens': 20,
                 'prompt_tokens_details': {'cached_tokens': 25} if price else [25]}
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(reply)}}], 'usage': usage})

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: async_client(transport=httpx.MockTransport(respond), **kw))
    cloud = PcCloud()
    client = LLMClient(cfg)
    scope = DecisionScope('test-match', '4-1', Phase.PLANNING, 1)
    messages = [{'role': 'user', 'content': '观察对手'}]
    try:
        assert cloud.submit(client, CallType.SCOUT_PLAN, scope, messages, 'hash').result(timeout=3) == reply
        ledger = tmp_path / 'ai_usage.jsonl'
        entry = json.loads(ledger.read_text(encoding='utf-8'))
        assert (entry['model'], entry['prompt_tokens'], entry['completion_tokens'], entry['status']) == (model, 100, 20, 'ok')
        if price:
            assert entry['cost_usd'] == pytest.approx(.00026) and entry['cached_tokens'] == 25
            cfg.auto_scout_budget_usd = .0003
        else:
            assert entry['cost_usd'] is None and entry['cached_tokens'] is None
            cfg.auto_scout_budget_usd = 0
        with pytest.raises(CompletionError) as error:
            cloud.submit(client, CallType.SCOUT_PLAN, scope, messages, 'hash').result(timeout=3)
        assert error.value.status == 'budget_exceeded' and len(requests) == 1
    finally:
        cloud.close()
        cloud._worker.join(timeout=3)
        client._http.close()
