"""Paired shop highlights and the active companion panel's display data."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from jccbrain.core.models import GameState, Phase
from jccbrain.engine.economy import EconAction
from jccbrain.engine.match_observations import MatchObservation, confirmed_shop_slot
from jccbrain.engine.pc_scouting import scout_node
from jccbrain.engine.pc_strategy import RoundPlan
from jccbrain.hud.state_machine import HudMode


SHOP_LEFT, SHOP_TOP, SHOP_WIDTH, SHOP_HEIGHT = .287, .852, .535, .142
STYLES = {'gold_core': ('#F5C542', 3), 'red_deny': ('#F43F5E', 3), 'blue_flex': ('#38BDF8', 2)}


@dataclass(frozen=True)
class ShopHighlight:
    slot: int
    name: str
    kind: str
    color: str
    width: int
    badge: str
    secondary: tuple[str, ...]
    urgent: bool
    bounds: tuple[float, float, float, float]


def build_shop_highlights(state: GameState, plan: RoundPlan, buys, mode: HudMode) -> list[ShopHighlight]:
    if not state.shop_open or state.viewing or state.phase not in (Phase.PLANNING, Phase.COMBAT):
        return []
    shop_buys = {(buy.slot, buy.name) for buy in buys}
    owned = state.owned_copies()
    marks = []
    width = SHOP_WIDTH / len(state.shop)
    for index, slot in enumerate(state.shop):
        if not confirmed_shop_slot(slot) or slot.cost is None or state.gold is None or slot.cost > state.gold:
            continue
        name = slot.name
        reasons = [(kind, candidates[name]) for kind, candidates in (
            ('gold_core', plan.core if (index, name) in shop_buys else {}),
            ('red_deny', plan.deny), ('blue_flex', plan.flex)) if name in candidates]
        if not reasons:
            continue
        kind, label = reasons[0]
        color, line_width = STYLES[kind]
        line_width += 2 if mode == HudMode.ROLL_DOWN_MINIMAL else 0
        marks.append(ShopHighlight(index, name, kind, color, line_width, label,
                                   tuple(reason for _, reason in reasons[1:]),
                                   kind == 'red_deny' or owned[name] == 2,
                                   (SHOP_LEFT + index * width, SHOP_TOP, width, SHOP_HEIGHT)))
    return marks


def _lobby_rows(state, advice, observation):
    rows = []
    for index, player in enumerate(observation.roster):
        if player.is_self or player.hp == 0:
            continue
        observed = next((row for row in advice.opponents if (player.name and player.name == row['name'])
                         or (player.name is None and player.slot is not None and player.slot == row['slot'])), None)
        current = observed.get('comp_guess') if observed else None
        units = [unit for unit in observed['units'] if unit['zone'] == 'board'] if observed and observed['loaded'] else []
        board = '、'.join(f"{unit['name']}{unit['star']}星" for unit in units)
        positioned = [{'name': unit['name'], 'star': unit['star'], 'x': unit['x'], 'y': unit['y']} for unit in units
                      if unit['x'] is not None and unit['y'] is not None]
        rows.append({'key': player.name or f'row-{index}', 'name': player.name or f'玩家 {index + 1}',
                     'hp': player.hp, 'board': board, 'board_label': current['name'] if current else None,
                     'inference': observed.get('inference') if observed else None,
                     'seen': observed['round'] if observed else None, 'positions': positioned,
                     'stale': observed['stale_rounds'] if observed else None})
    return rows


def _top_hint(state, advice) -> str:
    if state.phase == Phase.AUGMENT:
        offer = advice.live_intel.get('augment_offer')
        if offer and offer['reroll_order']:
            return f"先刷第 {offer['reroll_order'][0] + 1} 格强化"
        name = advice.live_intel.get('augment_pick')
        return f'强化选 {name}' if name else ''
    if state.phase != Phase.PLANNING:
        return ''
    decision = advice.econ
    if decision:
        if decision.action is EconAction.LEVEL and decision.xp_buys:
            return f'升级 · 买 {decision.xp_buys} 次经验'
        if decision.action is EconAction.ROLL:
            return f'搜牌 · 留 {decision.keep_gold} 金'
        if decision.action is EconAction.ALL_IN:
            return '本轮花钱补战力'
    if advice.buys:
        return f'买 {advice.buys[0].name}'
    return '本轮存钱' if decision and decision.action is EconAction.SAVE else ''


def render_frame(state, advice, observation: MatchObservation, mode: HudMode, remaining_ms: int,
                 entered_at: int, switch_latency_ms: int, stop_targets: tuple[str, ...]) -> dict:
    plan = advice.round_plan or RoundPlan()
    vital = observation.vital
    lives = vital.typical_lives_left
    if vital.hp_range:
        hp = f'血量约 {vital.hp_range[0]}–{vital.hp_range[1]}'
    else:
        hp = f'{vital.hp} 血' if vital.hp is not None else '血量待识别'
        if vital.is_estimated:
            hp += '（估）'
    if lives is not None:
        loss = '参考失血' if vital.damage_is_fallback else '常见失血'
        hp += f' · 约可承受 {lives} 次{loss}'
    action, econ = advice.headline, advice.econ
    scout_hint = '备战时间充裕时优先观察可能的对手和同行' if scout_node(state) else ''
    base = {'mode': mode.value, 'frame': state.frame, 'entered_at_ms': entered_at, 'top_hint': _top_hint(state, advice),
            'switch_latency_ms': switch_latency_ms,
            'shop': [asdict(mark) for mark in build_shop_highlights(state, plan, advice.buys, mode)]}

    if mode == HudMode.CAROUSEL:
        choices = advice.carousel
        best = choices[0] if choices else None
        return {**base, 'title': '选秀',
                'top_hint': f'{best["priority"]} · {best["hero"]} + {best["item"]}' if best else '',
                'panel': {'choices': choices, 'observed_count': len(state.carousel_targets)}}

    if mode == HudMode.ROLL_DOWN_MINIMAL:
        floor = econ.keep_gold if econ and econ.action in (EconAction.ROLL, EconAction.ALL_IN) else 0
        owned = state.owned_copies()
        stop = (state.gold is not None and state.gold <= floor) or (
            state.phase == Phase.PLANNING and not state.viewing and any(owned[name] >= 3 for name in stop_targets))
        stop_line = f'留 {floor} 金停' if floor else '优先补出能上场的质量'
        if len(stop_targets) == 1:
            stop_line += f' · {stop_targets[0]}二星即停'
        elif len(stop_targets) == 2:
            stop_line += f' · {"、".join(stop_targets)}任一二星即停'
        elif stop_targets:
            stop_line += ' · 任一听牌二星即停'
        banner = '停手达标 · 停止刷新' if stop else stop_line
        top_hint = '停止刷新' if stop else f'留 {floor} 金停' if floor else '搜关键二星'
        return {**base, 'title': banner, 'top_hint': top_hint,
                'panel': {'gold': state.gold, 'stop_gold': floor, 'stop_met': stop,
                                                   'idle_remaining_ms': remaining_ms}}

    lobby = _lobby_rows(state, advice, observation)
    if mode == HudMode.FINALS_POSITIONING:
        position_hint = plan.position or ('优先依据最新棋盘调整站位'
                        if any(row['positions'] and row['stale'] == 0 for row in lobby) else '等待最新对手站位')
        late = state.phase == Phase.PLANNING and state.timer is not None and 0 < state.timer <= 5
        if late and any(row['positions'] and row['stale'] == 0 for row in lobby):
            position_hint = '最后 5 秒，确认对手是否换边'
            base['top_hint'] = '最后 5 秒确认对手换边'
        return {**base, 'title': f'决赛对位 · {hp}', 'panel': {
            'vital': hp, 'mirror': vital.has_ghost_possibility, 'opponents': lobby,
            'position_hint': position_hint, 'deny': list(plan.deny), 'scout_hint': scout_hint}}
    reason = econ.reason if econ else hp
    if plan.notes:
        reason = plan.notes[0]
    return {**base, 'title': action, 'panel': {'reason': reason, 'vital': hp,
            'third_line': plan.unlock or plan.position or scout_hint, 'unlock': bool(plan.unlock), 'opponents': lobby,
            'routes': [asdict(route) for route in plan.routes]}}
