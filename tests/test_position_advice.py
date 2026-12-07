from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from jccbrain.core.models import GameState, Phase, Unit
from jccbrain.data.db import GameDB
from jccbrain.data.equipment import build_equipment_profiles
from jccbrain.data.models import CompHero, Item
from jccbrain.engine.advisor import Advice
from jccbrain.engine.position_advice import position_hint


def _own_board(db: GameDB, carry_x: float) -> tuple[GameState, Advice]:
    carry = db.hero('厄斐琉斯')
    tank = db.hero('奥恩')
    roster = [CompHero(carry.id, carry.name, carry.cost, is_carry=True),
              CompHero(tank.id, tank.name, tank.cost, is_core=True)]
    state = GameState(stage='5-1', phase=Phase.PLANNING, board=[Unit(carry.name, 2, x=carry_x, y=.52)])
    return state, Advice(state.stage, state.phase, comps=[SimpleNamespace(comp=replace(db.comp('104'), heroes=roster))])


def _enemy(name: str, x: float, star: int = 1, gear: int = 0) -> dict[str, Any]:
    return {'name': name, 'zone': 'board', 'x': x, 'star': star,
            'items': [{'name': '测试装备'} for _ in range(gear)]}


@pytest.mark.parametrize('carry_x,expects_warning', [(.75, True), (.25, False)])
def test_linear_skill_uses_mirrored_enemy_column(db: GameDB, carry_x: float, expects_warning: bool) -> None:
    state, advice = _own_board(db, carry_x)
    enemy = db.hero('远古巨龙')
    db.heroes_by_name[enemy.name] = replace(enemy, skill_desc='对直线敌人造成伤害')
    row = {'name': '对手', 'round': state.stage, 'units': [_enemy(enemy.name, .25)]}
    hint = position_hint(state, advice, db, [row], None)
    assert ('避开 远古巨龙 的直线技能' in hint) if expects_warning else hint == ''


def test_position_checks_primary_carry_when_subcarry_appears_first(db: GameDB) -> None:
    state, advice = _own_board(db, .75)
    subcarry, enemy = db.hero('苍蓝哨戒'), db.hero('远古巨龙')
    advice.target.comp.heroes.insert(0, CompHero(subcarry.id, subcarry.name, subcarry.cost, is_subcarry=True))
    state.board.insert(0, Unit(subcarry.name, 2, x=.25, y=.51))
    db.heroes_by_name[enemy.name] = replace(enemy, skill_desc='控制直线上的棋子')
    row = {'name': '对手', 'round': state.stage, 'units': [_enemy(enemy.name, .25)]}
    assert position_hint(state, advice, db, [row], None) == '厄斐琉斯 横移一格，避开 远古巨龙 的直线技能'


def test_higher_star_geared_threat_takes_priority(db: GameDB) -> None:
    state, advice = _own_board(db, .75)
    weak, strong = db.hero('绯红树怪'), db.hero('远古巨龙')
    for hero in (weak, strong):
        db.heroes_by_name[hero.name] = replace(hero, skill_desc='控制直线上的棋子')
    row = {'name': '对手', 'round': state.stage, 'units': [_enemy(weak.name, .25), _enemy(strong.name, .25, 2, 2)]}
    assert position_hint(state, advice, db, [row], None) == '厄斐琉斯 横移一格，避开 远古巨龙 的直线技能'


def test_tank_should_cover_exposed_same_side_carry(db: GameDB) -> None:
    state, advice = _own_board(db, .74)
    state.board.append(Unit('奥恩', 2, x=.26, y=.25))
    row = {'name': '对手', 'round': state.stage, 'units': [_enemy('远古巨龙', .23, 2, 2)]}
    assert position_hint(state, advice, db, [row], None) == '将主坦 奥恩 调整至与敌方 远古巨龙 同侧承伤'
    state.board[1].x = .68
    assert position_hint(state, advice, db, [row], None) == ''


def test_defensive_equipment_identifies_tank_outside_front_rows(db: GameDB) -> None:
    state, advice = _own_board(db, .74)
    gear = Item('defense', '测试防御装', '成型装备', '提升护甲')
    db.items[gear.id] = gear
    db.equipment_profiles = build_equipment_profiles(db.items, db.heroes, db.heroes_by_name, (), db.season_id,
                                                      db.game_version)
    state.board.append(Unit('苍蓝哨戒', 2, x=.26, y=.49, items=[{'id': gear.id}]))
    row = {'name': '对手', 'round': state.stage, 'units': [_enemy('远古巨龙', .23, 2, 2)]}
    assert position_hint(state, advice, db, [row], None) == '将主坦 苍蓝哨戒 调整至与敌方 远古巨龙 同侧承伤'
