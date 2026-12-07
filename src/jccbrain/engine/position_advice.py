"""A small number of explainable positioning checks from visible chess pieces."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from jccbrain.core.models import GameState, Phase, Unit
from jccbrain.engine.items import equipment_catalog_matches, equipment_item

if TYPE_CHECKING:
    from jccbrain.data.db import GameDB
    from jccbrain.data.models import Comp
    from jccbrain.engine.advisor import Advice


BOARD_CENTER_X = .50  # PC 棋盘区域从 .20 跨到 .80。
FRONT_HALF_Y = .36  # PC 棋盘相对整窗的前半区。


def mirror_opponent_x(x: float) -> float:
    return max(0., min(1., 2 * BOARD_CENTER_X - x))


def _front_tank(state: GameState, comp: Comp, db: GameDB, carry: Unit) -> Unit | None:
    core = {hero.name for hero in comp.heroes if hero.is_core}
    equipment = equipment_catalog_matches(state, db)
    by_name = {item.name: item for item in db.items.values()} if equipment else {}
    tanks: list[tuple[tuple[int, int, float], Unit]] = []
    for unit in state.board:
        if unit is carry or not unit.known or unit.x is None or unit.y is None:
            continue
        defense = sum(db.equipment_profiles[item.id].role == '坦克' for entry in unit.items
                      if equipment and (item := equipment_item(entry, db, by_name)))
        if defense or (unit.name in core and unit.y <= FRONT_HALF_Y):
            tanks.append(((defense, unit.star, -unit.y), unit))
    best = max(tanks, key=lambda entry: entry[0], default=None)
    return best[1] if best else None


def position_hint(state: GameState, advice: Advice, db: GameDB, opponents: list[dict[str, Any]],
                  candidates: tuple[str, ...] | None) -> str:
    if not advice.target or state.phase != Phase.PLANNING or state.viewing:
        return ''
    comp = advice.target.comp
    carries = {hero.name: hero.is_carry for hero in comp.carries}
    carry = max((unit for unit in state.board if unit.name in carries and unit.x is not None),
                key=lambda unit: (carries[unit.name], unit.star, len(unit.items)), default=None)
    if not carry:
        return ''
    threats = [(unit, hero) for row in opponents
               if row['round'] == state.stage and (candidates is None or row['name'] in candidates)
               for unit in row['units'] if unit['zone'] == 'board' and (hero := db.hero(unit['name']))]
    if not threats:
        return ''
    threats.sort(key=lambda pair: (pair[0].get('star', 1), len(pair[0].get('items') or ()), pair[1].tier),
                 reverse=True)
    for _, hero in threats:
        description = hero.skill_desc or ''
        if '后排' in description and any(word in description for word in ('跳', '跃', '突进', '切入')):
            return f'留意 {hero.name} 切后排，给 {carry.name} 留护位'
    for unit, hero in threats:
        x = unit.get('x')
        if '直线' in (hero.skill_desc or '') and x is not None and abs(mirror_opponent_x(x) - carry.x) < .09:
            return f'{carry.name} 横移一格，避开 {hero.name} 的直线技能'
    if sum(unit.x is not None and abs(unit.x - carry.x) < .13 for unit in state.board) >= 3:
        for _, hero in threats:
            if any(word in (hero.skill_desc or '') for word in ('大范围', '周围的所有敌人')):
                return f'分开 {carry.name} 和附近棋子，减少 {hero.name} 的范围收益'
    tank = _front_tank(state, comp, db, carry)
    if tank:
        for unit, hero in threats:
            x = unit.get('x')
            if (x is None or unit.get('star', 1) < 2 or len(unit.get('items') or ()) < 2
                    or (hero.role_tag or '').upper() in ('TANK', '坦克')):
                continue
            attack_x = mirror_opponent_x(x)
            if abs(attack_x - tank.x) > .25 and (attack_x - BOARD_CENTER_X) * (carry.x - BOARD_CENTER_X) > 0:
                return f'将主坦 {tank.name} 调整至与敌方 {hero.name} 同侧承伤'
    return ''
