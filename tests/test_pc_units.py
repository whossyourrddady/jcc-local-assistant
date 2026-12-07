from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from jccbrain.core.models import GameState, Phase
from jccbrain.core.rules import load_rules
from jccbrain.data.db import GameDB
from jccbrain.engine.match_observations import MatchObservations
from jccbrain.vision.eye import pc_reader as pc_screen
from jccbrain.vision.eye.ocr import Line
from jccbrain.vision.eye.pc_reader import PcReader
from jccbrain.vision.eye.pc_units import BOARD, BoardReader, pc_bars
from jccbrain.vision.eye.unit_embedder import UnitReferences


def board_frame(*bars):
    image = np.full((720, 1280, 3), 20, dtype=np.uint8)
    for x, y in bars:
        center, top = round(1280 * x), round(720 * y)
        image[top:top + 4, center - 19:center + 20] = [127, 208, 145]
    return image


def _line(text: str, y: float = .02, conf: float = .95) -> Line:
    return Line(text, conf, .10, y, .20, .018)


@pytest.fixture
def pc_scene(db: GameDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[PcReader]:
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    monkeypatch.setattr(pc_screen, 'available_model', lambda: None)
    monkeypatch.setattr(pc_screen, 'viewed_player', lambda image, players: None)
    scene = PcReader(db)
    monkeypatch.setattr(scene, '_scan', lambda image, names: 0)
    scene.lines = {'stage/0': [_line('4-1')], 'level/0': [_line('8级')], 'banner/0': [_line('准备阶段')],
                   'timer/0': [_line('22')], 'players/0': [_line('60')]}
    for index, name in enumerate('ABCDE'):
        top = .15 + index * .16
        scene.lines['players/0'].extend((_line(f'玩家{name}', top), _line('40', top + .045)))
    try:
        yield scene
    finally:
        scene.close()


def test_combat_banner_uses_only_unique_known_opponent_and_attributes_visible_loss(pc_scene: PcReader) -> None:
    rules = load_rules('Mode19_S20')
    history = MatchObservations()
    image = board_frame()
    planning = GameState.from_dict(pc_scene.read(image))
    assert planning.phase is Phase.PLANNING and planning.hp == 60 and len(planning.players) == 6
    assert 'verified_candidate_slots' not in planning.raw
    history.observe(planning, rules, set())

    pc_scene.lines['banner/0'] = [_line('对阵 玩家A 玩家B')]
    assert 'opponent' not in pc_scene.read(image)
    pc_scene.lines['banner/0'] = [_line('对阵 玩家B')]
    combat = GameState.from_dict(pc_scene.read(image))
    assert combat.phase is Phase.COMBAT and combat.opponent == {'name': '玩家B'}
    history.observe(combat, rules, set())

    pc_scene.lines['stage/0'] = [_line('4-2')]
    pc_scene.lines['banner/0'] = [_line('准备阶段')]
    pc_scene.lines['players/0'][0] = _line('48')
    settled = history.observe(GameState.from_dict(pc_scene.read(image)), rules, set())
    assert settled.vital.damage_range == (12, 12) and not settled.vital.damage_is_fallback
    assert [(event.round, event.opponent, event.lost_hp) for event in settled.engagements] == [((4, 1), '玩家B', 12)]


def test_calibrated_candidate_hook_uses_current_row_without_inventing_player_seats(
        pc_scene: PcReader, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc_screen, 'detect_candidate_slots', lambda image, region, players: [2])
    state = GameState.from_dict(pc_scene.read(board_frame()))
    observation = MatchObservations().observe(state, load_rules('Mode19_S20'), set())
    assert observation.candidate_names == ('玩家B',) and observation.likely_next_names is None
    assert all(player.slot is None for player in state.players)


def test_manual_spectate_reads_each_board_with_its_own_throttle(pc_scene: PcReader,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    now = 10.0
    viewing = '玩家C'
    monkeypatch.setattr(pc_screen, 'perf_counter', lambda: now)
    monkeypatch.setattr(pc_screen, 'viewed_player', lambda image, players: next(p for p in players if p.name == viewing))
    board = {'board': [{'name': '厄斐琉斯', 'star': 2}], 'bench': [], 'traits': [], 'level': 8}
    scout = Mock(return_value=board)
    monkeypatch.setattr(pc_scene, 'scout_observation', scout)
    assert '_spectate_scout' not in pc_scene.read(board_frame())
    scout.assert_not_called()

    image = board_frame((.48, .475))
    state = GameState.from_dict(pc_scene.read(image))
    assert state.phase == Phase.SPECTATE and state.units_stale and state.players_stale
    assert state.board == [] and state.bench == []
    assert state.raw['_spectate_scout'] == {'name': '玩家C', 'round': '4-1', **board}

    now += .5
    assert '_spectate_scout' not in pc_scene.read(image)
    viewing = '玩家B'
    assert pc_scene.read(image)['_spectate_scout']['name'] == '玩家B'
    viewing = '玩家C'
    now += 1.1
    assert pc_scene.read(image)['_spectate_scout']['name'] == '玩家C'
    assert scout.call_count == 3


def test_manual_spectate_retries_after_an_all_unknown_frame(pc_scene: PcReader,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    now = 10.0
    monkeypatch.setattr(pc_screen, 'perf_counter', lambda: now)
    monkeypatch.setattr(pc_screen, 'viewed_player',
                        lambda image, players: next(p for p in players if p.name == '玩家C'))
    unknown = {'board': [{'name': '?0'}], 'bench': [{'name': '?1'}], 'traits': [], 'level': 8}
    known = {**unknown, 'bench': [{'name': '奥恩', 'star': 1}]}
    scout = Mock(side_effect=[unknown, known])
    monkeypatch.setattr(pc_scene, 'scout_observation', scout)
    image = board_frame((.48, .475))

    assert '_spectate_scout' not in pc_scene.read(image)
    now += .5
    assert pc_scene.read(image)['_spectate_scout'] == {'name': '玩家C', 'round': '4-1', **known}
    now += .5
    assert '_spectate_scout' not in pc_scene.read(image)
    assert scout.call_count == 2


def reader(monkeypatch, tmp_path):
    monkeypatch.setenv('JCC_HOME', str(tmp_path))
    vector = np.asarray([0., 0., 1.], dtype=np.float32)
    references = UnitReferences(reference_snapshot())
    embedder = Mock()
    embedder.extract.return_value = vector
    items = Mock()
    items.on_unit.return_value = []
    board = BoardReader(embedder, references, items, {
        '俄洛伊': ['护卫', '心之钢'],
        '奎桑提': ['护卫', '主宰'],
    })
    return board, references


def reference_snapshot(patch='19.1', name='俄洛伊'):
    units = {'2555': SimpleNamespace(id='2555', name=name),
             '3558': SimpleNamespace(id='3558', name='奎桑提')}
    return SimpleNamespace(season_id='S19', game_version=patch, heroes=units, pool_heroes=lambda: units.values())


def shop(*names):
    return [dict(name=name, cost=1, _identity_exact=True) if name else None for name in names]


def test_pc_full_health_bar_with_bright_lower_edge():
    image = np.full((720, 1280, 3), 156, dtype=np.uint8)
    for x, width in [(450, 42), (750, 29)]:
        image[298:300, x:x+width//2] = 35
        image[300:303, x:x+width] = [127, 208, 145]
    assert [bar.min_x for bar in pc_bars(image, BOARD)] == [450]


@pytest.mark.parametrize('width,height', [(1280, 720), (1920, 1080)])
def test_pc_bright_core_isolated_from_arena_and_avatar(width, height):
    image = np.full((720, 1280, 3), [64, 156, 127], dtype=np.uint8)
    for left in (440, 710):
        image[285:288, left:left + 42] = [127, 226, 147]
        image[290:292, left:left + 42] = 20
    image[281:292, 696:708] = [89, 58, 22]
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    bars = pc_bars(image, BOARD)
    assert len(bars) == 1 and bars[0].cx == pytest.approx(460.5 / 1280, abs=.002)


def test_shop_identity_follows_the_same_model_onto_board(monkeypatch, tmp_path):
    tracker, references = reader(monkeypatch, tmp_path)
    original = shop('俄洛伊', '奎桑提', '赛娜', '库奇', '娜美')
    later = shop(None, '奎桑提', '赛娜', '库奇', '娜美')
    tracker.read(board_frame(), '2-2', original, 12, True, [], 0)
    result, _ = tracker.read(board_frame((.241, .653)), '2-2', later, 11, True, [], 0)
    assert [unit['name'] for unit in result['bench']] == ['俄洛伊']
    assert tracker.labels[0]['source'] == 'purchase'
    assert 'board' in result and not result['board']
    assert not references.path.exists()

    located, _ = tracker.read(board_frame((.48, .475)), '2-2', later, 11, True, [], 1)
    assert [unit['name'] for unit in located['board']] == ['俄洛伊']
    assert tracker.labels[0]['from_zone'] == 'bench'
    assert not located['bench'] and not references.path.exists()


def test_shop_disappearance_without_matching_gold_keeps_identity_unknown(monkeypatch, tmp_path):
    tracker, _ = reader(monkeypatch, tmp_path)
    original = shop('俄洛伊', '奎桑提', '赛娜', '库奇', '娜美')
    later = shop(None, '奎桑提', '赛娜', '库奇', '娜美')
    tracker.read(board_frame(), '2-2', original, 12, True, [], 0)
    result, _ = tracker.read(board_frame((.241, .653)), '2-2', later, 12, True, [], 0)
    assert result['bench'][0]['name'].startswith('?')
    assert not tracker.labels


def test_two_identical_shop_offers_can_identify_both_new_pieces(monkeypatch, tmp_path):
    tracker, references = reader(monkeypatch, tmp_path)
    tracker.read(board_frame(), '2-2', shop('俄洛伊', '俄洛伊', '赛娜', '库奇', '娜美'), 12, True, [], 0)
    seen, _ = tracker.read(board_frame((.253, .653), (.315, .653)), '2-2',
                           shop(None, None, '赛娜', '库奇', '娜美'), 10, True, [], 0)
    assert [unit['name'] for unit in seen['bench']] == ['俄洛伊', '俄洛伊']
    assert references.path.is_file()


def test_singleton_confirmed_by_two_visible_traits(monkeypatch, tmp_path):
    tracker, references = reader(monkeypatch, tmp_path)
    image = board_frame((.48, .475))
    traits = [{'name': '护卫'}, {'name': '心之钢'}]
    first, _ = tracker.read(image, '1-3', [], None, False, traits, 1)
    second, _ = tracker.read(image, '1-3', [], None, False, traits, 1)
    assert first['board'][0]['name'].startswith('?')
    assert second['board'][0]['name'] == '俄洛伊'
    assert tracker.labels[0]['source'] == 'traits'
    assert not references.path.exists()


def test_single_purchase_reference_is_insufficient_for_global_match(monkeypatch, tmp_path):
    _, references = reader(monkeypatch, tmp_path)
    sample = np.asarray([0., 0., 1.], dtype=np.float32)
    references.observe('俄洛伊', sample)
    assert references.match(sample) is None
    references.learn('俄洛伊', sample)
    assert references.match(sample) == '俄洛伊'
    assert UnitReferences(reference_snapshot()).match(sample) == '俄洛伊'
    assert UnitReferences(reference_snapshot(name='当前译名')).match(sample) == '当前译名'
    assert UnitReferences(reference_snapshot(patch='19.2')).match(sample) is None


def test_two_consistent_purchase_receipts_create_a_local_reference(monkeypatch, tmp_path):
    _, references = reader(monkeypatch, tmp_path)
    sample = np.asarray([0., 0., 1.], dtype=np.float32)
    references.observe('俄洛伊', sample, 'purchase')
    references.observe('俄洛伊', sample, 'movement')
    assert not references.path.exists()
    references.observe('俄洛伊', sample, 'purchase')
    assert UnitReferences(reference_snapshot()).match(sample) == '俄洛伊'


def test_one_similar_pose_does_not_name_an_unconfirmed_piece(monkeypatch, tmp_path):
    _, references = reader(monkeypatch, tmp_path)
    references.learn('俄洛伊', np.array([1., 0., 0.], dtype=np.float32))
    references.learn('俄洛伊', np.array([.72, np.sqrt(1 - .72 ** 2), 0.], dtype=np.float32))
    references.learn('奎桑提', np.array([0., 0., 1.], dtype=np.float32))
    y = np.sqrt(1 - .93 ** 2)
    assert references.match(np.array([.93, -y, 0.], dtype=np.float32)) is None
    assert references.match(np.array([.93, y, 0.], dtype=np.float32)) == '俄洛伊'


def test_unit_detail_binds_only_a_stable_chess_piece_at_the_cursor(monkeypatch, tmp_path):
    tracker, references = reader(monkeypatch, tmp_path)
    image = board_frame((.48, .475), (.64, .475))
    a, _ = tracker.read(image, '2-2', [], None, False, [], None, '俄洛伊', cursor=(.48, .50))
    b, _ = tracker.read(image, '2-2', [], None, False, [], None, '俄洛伊', cursor=(.9, .25))
    assert a['board'][0]['name'].startswith('?')
    assert b['board'][0]['name'] == '俄洛伊'
    assert b['board'][1]['name'].startswith('?')
    assert tracker.labels[0]['source'] == 'panel_cursor'
    assert not references.path.exists()
