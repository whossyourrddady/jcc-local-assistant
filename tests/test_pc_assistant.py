from __future__ import annotations

import json
import sys
import time
from concurrent.futures import Future
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from jccbrain.context import AppContext
from jccbrain.core.models import GameState, Phase, Player, Unit
from jccbrain.core.pc_ai import PROPOSAL_END, PROPOSAL_START
from jccbrain.core.rules import load_rules
from jccbrain.core.settings import Settings
from jccbrain.data.db import GameDB
from jccbrain.engine.llm import LLMClient, apply_preset
from jccbrain.engine.scout import ScoutShot
from jccbrain.modes import pc_assistant
from jccbrain.modes.base import ModeSink
from jccbrain.modes.pc_assistant import PcAssistantMode
from jccbrain.webui.api import Api

from conftest import make_state


def wait_for(predicate):
    deadline = time.monotonic() + 4
    while not predicate() and time.monotonic() < deadline:
        time.sleep(.02)
    assert predicate()


def test_pc_assistant_streams_explicit_chat_and_recomputes_only_on_confirm(db, tmp_path, monkeypatch):
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    settings = Settings()
    settings.data.season_id = db.season_id
    settings.llm.enabled = True
    settings.llm.api_key = 'isolated-test-key'
    apply_preset(settings.llm, 'terra')
    ctx = AppContext(settings)
    ctx.db = db
    current = [GameState.from_dict({**make_state(stage='3-2'), '_scene': 'planning', '_frame': 10})]
    lifecycle = []
    ctx.vision = SimpleNamespace(start=lambda: lifecycle.append('start'), read=lambda: current[0],
                                 stop=lambda: lifecycle.append('stop'))
    calls = []
    footer = json.dumps([
        {'action_type': 'set_risk_mode', 'params': {'mode': 'linear_avp'}, 'reason': '本轮做线性比较'},
        {'action_type': 'buy_slot', 'params': {'slot': 0}, 'reason': '非法'},
    ], ensure_ascii=False)

    def transport(request):
        sent = json.loads(request.content)
        calls.append(sent)
        deltas = ['先补核心', PROPOSAL_START[:9], PROPOSAL_START[9:], footer, PROPOSAL_END]
        chunks = [{'choices': [{'delta': {'content': text}}]} for text in deltas]
        chunks.append({'choices': [], 'service_tier': 'fast', 'usage': {
            'prompt_tokens': 100, 'completion_tokens': 25, 'prompt_tokens_details': {'cached_tokens': 50}}})
        stream = '\n\n'.join('data: ' + json.dumps(chunk) for chunk in chunks) + '\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, text=stream)

    ctx.llm = LLMClient(settings.llm)
    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: async_client(transport=httpx.MockTransport(transport), **kw))
    events = []
    api = Api(ctx, SimpleNamespace(emit=lambda name, data: events.append((name, data))), mode_types=(PcAssistantMode,))
    try:
        assert api.status()['data']['mode'] is None
        assert not api.status()['data']['llm']['enabled']
        assert api.start_mode('assistant')['ok']
        mode = api._runner.mode
        wait_for(lambda: mode.snapshot is not None and mode.coach.live is not None)
        assert not calls
        result = api.pc_ask('这回合怎么运营？')
        assert result['ok'], result
        wait_for(lambda: mode.coach.chat.turns[-1].status == 'done')
        row = api.pc_chat_state()['data']['turns'][-1]
        assert row['text'] == '先补核心' and len(row['proposals']) == 1
        assert all(PROPOSAL_START not in turn['text'] for name, data in events if name == 'pc_chat' for turn in data['turns'])
        assert len(calls) == 1 and calls[0]['stream'] is True and calls[0]['store'] is False
        assert all(isinstance(message['content'], str) for message in calls[0]['messages'])
        ledger = json.loads((tmp_path / 'ai_usage.jsonl').read_text(encoding='utf-8'))
        assert (ledger['model'], ledger['call_type'], ledger['cached_tokens']) == ('gpt-6.1-terra', 'manual_chat', 50)
        assert mode.coach.scoring == 'climb_master'
        epoch = mode.coach.clock.scope.epoch
        assert api.pc_chat_apply_action(row['proposals'][0]['id'])['ok']
        assert mode.coach.clock.scope.epoch == epoch + 1
        assert mode.snapshot[2].pc_hud['risk_mode'] == 'linear_avp'

        current[0] = GameState.from_dict(make_state(stage='4-1'))
        wait_for(lambda: mode.snapshot[1].stage == '4-1')
        assert api.pc_chat_send('现在呢？')['ok']
        wait_for(lambda: len(calls) == 2 and mode.coach.chat.turns[-1].status == 'done')
        history = calls[1]['messages']
        assert history[0] == calls[0]['messages'][0]
        assert '3-2' in history[1]['content'] and '[LIVE_STATE]' not in history[1]['content']
        assert '[LIVE_STATE] 4-1' in history[-1]['content']
        assert '3-2' not in history[-1]['content']
        ledger_path = tmp_path / 'ai_usage.jsonl'
        ledger_path.rename(tmp_path / 'completed-usage.jsonl')
        ledger_path.mkdir()
        assert api.pc_chat_send('计账失败时还会发请求吗？')['ok']
        wait_for(lambda: mode.coach.chat.turns[-1].status == 'error')
        assert '账本不可用' in mode.coach.chat.turns[-1].error and len(calls) == 2
        assert api.stop_mode()['ok']
        assert api.status()['data']['mode'] is None and lifecycle == ['start', 'stop']
        assert not api.pc_ask()['ok'] and len(calls) == 2
    finally:
        api._shutdown()
        ctx.llm._http.close()


def test_pc_recording_and_replay_keep_live_capture_separate(db, tmp_path, monkeypatch):
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    settings = Settings()
    settings.data.season_id = db.season_id
    settings.vision.replay_interval_ms = 1
    ctx = AppContext(settings)
    ctx.db = db
    source = GameState.from_dict({**make_state(), '_scene': 'planning', '_frame': 33,
                                  '_unit_samples': {'board': [[.1]], 'bench': []},
                                  'players': [{'name': 'private', 'hp': 39, 'self': True}]})
    lifecycle = []
    ctx.vision = SimpleNamespace(start=lambda: lifecycle.append('start'), read=lambda: source,
                                 stop=lambda: lifecycle.append('stop'))
    events = []
    api = Api(ctx, SimpleNamespace(emit=lambda name, data: events.append((name, data))), mode_types=(PcAssistantMode,))
    try:
        assert api.start_mode('assistant', {'record': True})['ok']
        deadline = time.monotonic() + 3
        while api._runner.mode.snapshot is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert api._runner.mode.snapshot is not None
        assert api.stop_mode()['ok']
        replay, = (tmp_path / 'pc-replays').glob('*.jsonl')
        recorded = json.loads(replay.read_text(encoding='utf-8'))
        assert '_unit_samples' not in recorded
        assert recorded['players'] == [{'hp': 39, 'self': True}]
        events.clear()
        monkeypatch.setattr(api, '_choose_file', lambda **_: str(replay))
        assert api.choose_replay()['ok']
        deadline = time.monotonic() + 3
        while api._runner.running and time.monotonic() < deadline:
            time.sleep(.02)
        assert not api._runner.running
        assert any(name == 'advice' for name, _ in events)
        assert lifecycle == ['start', 'stop']
        assert settings.vision.backend == 'pyeye'
    finally:
        api._shutdown()


def test_pc_scout_plan_does_not_click_and_one_batch_infers_after_return(db, tmp_path, monkeypatch):
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    settings = Settings()
    settings.data.season_id = db.season_id
    settings.llm.enabled = True
    settings.llm.auto_scout_budget_usd = .1
    settings.llm.api_key = 'mock-only'
    apply_preset(settings.llm, 'terra')
    ctx = AppContext(settings)
    ctx.db = db
    current = [GameState.from_dict(make_state(stage='4-1', timer=22, players=[
        {'self': True, 'hp': 70, 'y': .2}, {'name': '玩家甲', 'hp': 60, 'y': .3},
        {'name': '玩家乙', 'hp': 50, 'y': .4},
    ]))]
    trace = []

    def capture(state, own, targets, stopped):
        trace.append(('capture', [seat for seat, _ in targets]))
        trace.append(('return_own', own.is_self))
        return {seat: object() for seat, _ in targets}, ''

    def read_batch(stage, targets, frames):
        trace.append(('local_ocr', list(frames)))
        done = Future()
        done.set_result({seat: ScoutShot(name=player.name, round=stage, board=[Unit('奥恩', 2)])
                         for seat, player in targets if seat in frames})
        return done

    ctx.vision = SimpleNamespace(start=lambda: None, stop=lambda: None, read=lambda: current[0],
                                 capture_scout=capture, read_scout=read_batch)
    requests = []

    def transport(request):
        data = json.loads(request.content)
        schema = data['response_format']['json_schema']['name']
        payload = data['messages'][-1]['content']
        requests.append((schema, payload))
        if schema == 'scout_plan':
            result = {'scope': 'all_alive', 'targets': [2, 8, 1, 2], 'reason': '先看较低血量玩家'}
        else:
            trace.append(('llm_batch', schema))
            result = {'players': [{'seat': seat, 'comp_id': None, 'route': '留当前前排',
                                   'lock': 'locked', 'contested': [f'H:{db.hero("奥恩").id}', 'H:unseen'],
                                   'threat': 'high', 'evidence': '已上阵二星奥恩'} for seat in (1, 2)]}
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(result)}}],
                                         'usage': {'prompt_tokens': 120, 'completion_tokens': 30}})

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: async_client(transport=httpx.MockTransport(transport), **kw))
    api = Api(ctx, SimpleNamespace(emit=lambda *_: None), mode_types=(PcAssistantMode,))
    try:
        assert api.start_mode('assistant')['ok']
        mode = api._runner.mode
        wait_for(lambda: mode.coach.scouting.plan == (2, 1))
        assert trace == []
        epoch = mode.coach.clock.scope.epoch
        current[0] = GameState.from_dict({**current[0].raw, 'timer': 17})
        wait_for(lambda: mode.snapshot[1].timer == 17)
        assert mode.coach.clock.scope.epoch == epoch and len(requests) == 1
        assert api.scout_now()['ok']
        wait_for(lambda: any(row['inference'] for row in ctx.scout.view()))
        assert trace == [('capture', [2, 1]), ('return_own', True), ('local_ocr', [2, 1]), ('llm_batch', 'lobby_route')]
        assert len(requests) == 2 and all('玩家甲' not in payload and '玩家乙' not in payload for _, payload in requests)
        assert all(row['units'][0]['name'] == '奥恩' and row['inference']['contested'] == ['奥恩'] for row in ctx.scout.view())
        assert ctx.scout.taken()['奥恩'] == 6
    finally:
        api._shutdown()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows 视觉采集器')
def test_scout_reader_reuses_catalog_and_closes_on_refresh_and_stop(db: GameDB,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from jccbrain.vision import pc as pc_provider

    first, second = Mock(), Mock()
    first.scout_observation.return_value = {'board': [{'name': '奥恩'}]}
    second.scout_observation.return_value = {'board': [{'name': '厄斐琉斯'}]}
    make_reader = Mock(side_effect=[first, second])
    monkeypatch.setattr(pc_provider, 'PcReader', make_reader)
    provider = pc_provider.PcVisionProvider('金铲铲', db)
    targets = {1: Player('玩家C', 40)}
    frames = {1: np.zeros((12, 12, 3), dtype=np.uint8)}
    try:
        for stage in ('4-1', '4-2'):
            captured = provider.read_scout(stage, targets, frames).result(timeout=2)
            assert captured[1].round == stage and captured[1].board[0].name == '奥恩'
        make_reader.assert_called_once_with(db)
        assert first.diff.clear.call_count == 2
        first.close.assert_not_called()
        db.game_version = 'test-next-patch'
        captured = provider.read_scout('4-3', targets, frames).result(timeout=2)
        assert captured[1].board[0].name == '厄斐琉斯' and make_reader.call_count == 2
        first.close.assert_called_once_with()
        second.diff.clear.assert_called_once_with()
    finally:
        provider.stop()
    second.close.assert_called_once_with()
    assert provider._scout_reader is None and provider._scout_ocr is None


def test_manual_scout_updates_two_opponents_without_replacing_own_board(db: GameDB, tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    settings = Settings()
    settings.data.season_id = db.season_id
    ctx = AppContext(settings)
    ctx.db = db
    ctx.rules = load_rules('Mode19_S20')
    ctx.vision = SimpleNamespace(stop=Mock())
    mode = PcAssistantMode(ctx, ModeSink())
    own = GameState.from_dict(make_state(stage='4-1', gold=48, hp=60, board=[{'name': '绯红树怪'}], players=[
        {'self': True, 'hp': 60, 'y': .27}, {'name': '玩家B', 'hp': 55, 'y': .41}, {'name': '玩家C', 'hp': 40, 'y': .52},
    ]))
    board = [{'name': '厄斐琉斯', 'star': 2}, {'name': '厄斐琉斯', 'star': 1}, {'name': '厄斐琉斯', 'star': 1}]
    try:
        mode.publish(own)
        ctx.scout.add_pc_batch(1, {2: ScoutShot(name='玩家C', round='4-1', board=[Unit('奥恩')])})
        assert ctx.scout.apply_pc_inferences(1, {2: {'route': '旧路线'}})
        for player, units in [('玩家C', board), ('玩家B', [{'name': '奥恩'}])]:
            view = GameState.from_dict({'stage': '4-1', 'phase': 'spectate', 'viewing': {'name': player},
                                        'players_stale': True, 'units_stale': True,
                                        '_spectate_scout': {'name': player, 'round': '4-1', 'board': units}})
            mode.publish(view)
            assert mode.snapshot[1].board == [] and mode._last_own[1].board == own.board
        mode.refresh_advice()
        assert len(ctx.scout.history['name:玩家B']) == 1
        assert not ctx.scout.apply_pc_inferences(1, {2: {'route': '迟到路线'}})
        mode.publish(own)
        advice = mode.snapshot[2]
        assert own.board == [Unit('绯红树怪')]
        assert {row['name']: row['source'] for row in advice.opponents} == {'玩家B': 'passive', '玩家C': 'passive'}
        assert '厄斐琉斯' in advice.round_plan.deny and ctx.scout.taken()['厄斐琉斯'] == 5
        assert all(row['inference'] is None for row in advice.opponents)
    finally:
        mode.coach.close()
        ctx.close()


def test_loop_publishes_new_scout_and_match_evidence_without_recording_names(
        db: GameDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    for scene in ('planning', 'spectate', 'combat'):
        monkeypatch.setitem(pc_assistant.INTERVAL, scene, 0)
    settings = Settings()
    settings.data.season_id = db.season_id
    ctx = AppContext(settings)
    ctx.db = db
    ctx.rules = load_rules('Mode19_S20')
    sink = Mock(spec=ModeSink)
    mode = PcAssistantMode(ctx, sink, record=True)
    players = [{'self': True, 'hp': 60}, {'name': '玩家B', 'hp': 55}, {'name': '玩家C', 'hp': 40}]
    own = make_state(stage='4-1', hp=60, players=players)
    viewing = {'stage': '4-1', 'phase': 'spectate', 'viewing': {'name': '玩家C'},
               'players_stale': True, 'units_stale': True}
    scout = {'name': '玩家C', 'round': '4-1', 'board': [{'name': '厄斐琉斯', 'star': 2}]}
    combat = {**own, 'phase': 'combat'}
    frames = [GameState.from_dict(row) for row in (
        own, {**own, 'verified_candidate_slots': [2]}, viewing, {**viewing, '_spectate_scout': scout},
        combat, {**combat, 'opponent': {'name': '玩家C'}}, {**own, 'stage': '4-2', 'hp': 48},
    )]
    stream = iter([*frames, frames[-1]])

    def read():
        state = next(stream, None)
        if state is None:
            mode.stop_event.set()
        return state

    ctx.vision = SimpleNamespace(read=read, stop=Mock())
    try:
        assert mode.loop() == '已停止'
        assert ctx.scout.taken()['厄斐琉斯'] == 3
        assert [call.args[0] for call in sink.on_state.call_args_list] == frames
        assert [(event.opponent, event.lost_hp) for event in mode.observation.engagements] == [('玩家C', 12)]

        recorded = mode.record_path.read_text(encoding='utf-8')
        rows = [json.loads(row) for row in recorded.splitlines()]
        assert all('_spectate_scout' not in row and 'opponent' not in row for row in rows)
        assert all(name not in recorded for name in ('玩家B', '玩家C'))
        assert [row['viewing'] for row in rows if row['phase'] == 'spectate'] == [{'self': False}] * 2
        assert rows[1]['verified_candidate_slots'] == [2]
    finally:
        ctx.close()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows 窗口快扫')
@pytest.mark.parametrize('capture_timeout', [False, True])
def test_first_fast_scout_failure_points_to_manual_avatar(capture_timeout: bool,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from jccbrain.vision.eye import pc_scout
    from jccbrain.vision.eye.capture import CaptureError
    from jccbrain.vision.eye.image import Region

    ticks = count()
    monkeypatch.setattr(pc_scout, 'perf_counter', lambda: .1 * next(ticks))
    monkeypatch.setattr(pc_scout, 'viewed_player', lambda *_: None)
    monkeypatch.setattr(pc_scout, '_last_input', lambda: 0)
    click = Mock()
    monkeypatch.setattr(pc_scout, '_click_row', click)
    image = np.zeros((720, 1280, 3), np.uint8)
    window = SimpleNamespace(width=1280, height=720)
    captures = count()

    def grab(**options: float) -> tuple[np.ndarray, SimpleNamespace]:
        if next(captures) == 1 and capture_timeout:
            raise CaptureError('等待画面超时')
        return image, window

    own, enemy = Player('我', 60, True, y=.25), Player('玩家C', 35, y=.45)
    state = GameState(phase=Phase.PLANNING, timer=22, players=[own, enemy])
    frames, error = pc_scout.capture_views(SimpleNamespace(grab=grab), state, own, [(1, enemy)],
                                           Region(.85, .10, .10, .6), lambda: False)
    assert not frames and '可手动点击对手头像完成侦察' in error
    assert [call.args[1] for call in click.call_args_list] == [enemy, own]
