"""Stable, local opponent IDs and a one-click, precomputed scout queue."""
from __future__ import annotations

from collections import Counter

from jccbrain.core.models import GameState, Phase
from jccbrain.engine.match_observations import MatchObservation
from jccbrain.engine.scout import round_index

SCOUT_STAGES = {'2-3', '2-5', '3-2', '4-1', '5-1'}


def scout_node(state):
    return state.phase == Phase.PLANNING and state.stage in SCOUT_STAGES


class PcScouting:
    def __init__(self, book):
        self.book = book
        self.seats: dict[str, int] = {}
        self.roster = {}
        self.candidates = ()
        self.likely = ()
        self.own = None
        self.plan_key = None
        self.plan = ()
        self.plan_reason = ''
        self.focus = ()
        self.focus_round = None
        self.batch = 0
        self.busy = False
        self.error = ''

    def observe(self, state: GameState, observed: MatchObservation) -> None:
        if not state.players or state.players_stale or state.viewing:
            return
        rows = state.players
        self.own = next((player for player in rows if player.is_self), None)
        counts = Counter(player.name for player in rows if player.name)
        alive = [player for player in rows if player.name and counts[player.name] == 1
                 and not player.is_self and player.hp and player.hp > 0 and player.name not in observed.eliminated]
        for player in alive:
            if player.name not in self.seats:
                seat = next((seat for seat in range(1, 9) if seat not in self.seats.values()), None)
                if seat is not None:
                    self.seats[player.name] = seat
        self.roster = {self.seats[player.name]: player for player in alive if player.name in self.seats}
        known = set(observed.candidate_names or ())
        self.candidates = tuple(sorted(seat for seat, player in self.roster.items() if player.name in known))
        stage = state.stage_tuple
        likely = set(observed.likely_next_names or ()) if stage and stage >= (5, 1) else set()
        self.likely = tuple(sorted(seat for seat, player in self.roster.items() if player.name in likely))
        if self.focus_round != state.stage or state.phase != Phase.PLANNING:
            self.focus = ()

    def queue_key(self, state):
        return (state.stage, tuple(sorted((seat, player.name) for seat, player in self.roster.items())),
                self.candidates, self.likely)

    def views_by_seat(self):
        return {self.seats[row['name']]: row for row in self.book.view()
                if row['name'] in self.seats and self.seats[row['name']] in self.roster
                and self.roster[self.seats[row['name']]].name == row['name']}

    def queue(self, state: GameState) -> tuple[tuple[int, ...], str, str]:
        if self.focus and self.focus_round == state.stage and state.phase == Phase.PLANNING:
            targets = tuple(seat for seat in self.focus if seat in self.roster)
            if targets:
                return targets, '定向侦察', ''
        local = self.candidates or self.likely
        label = '看下轮候选' if self.candidates else '优先看未遇对手'
        if self.plan_key == self.queue_key(state) and self.plan and (not local or set(self.plan) <= set(local)):
            if local:
                return self.plan if self.candidates else self.plan[:4], label, self.plan_reason
            label = '看全场' if set(self.plan) == self.roster.keys() else '优先看同行'
            return self.plan, label, self.plan_reason
        views = self.views_by_seat()
        ordered = tuple(sorted(local or self.roster, key=lambda seat: (
            round_index(views.get(seat, {}).get('round')) or 0, seat)))
        if local:
            return ordered if self.candidates else ordered[:4], label, ''
        return tuple(ordered), '看全场', ''

    def panel(self, state, quiet, available):
        targets, label, reason = self.queue(state)
        problem = self.problem(state, quiet, available)
        return {'label': f'{label} · {len(targets)} 家' if targets else '快速侦察',
                'reason': reason, 'problem': problem, 'busy': self.busy, 'error': self.error,
                'highlight': not problem and scout_node(state)}

    def problem(self, state, quiet, available):
        if not available:
            return '当前为本地回放'
        if self.busy:
            return '正在侦察'
        if quiet or state.phase != Phase.PLANNING or state.viewing:
            return '备战时可侦察'
        if self.own is None or self.own.y is None or state.players_stale or not self.roster:
            return '等待可辨认的右侧玩家列表'
        if state.timer is None or state.timer <= 6:
            return '本轮备战时间不足'
        return ''

    def set_plan(self, key, result):
        allowed = self.candidates if result['scope'] == 'candidates' else self.roster
        self.plan = tuple(dict.fromkeys(seat for seat in result['targets'] if seat in allowed))
        self.plan_key = key
        self.plan_reason = result['reason'][:40]

    def context_rows(self):
        views = self.views_by_seat()
        return [(seat, player.hp, views.get(seat, {})) for seat, player in self.roster.items()]
