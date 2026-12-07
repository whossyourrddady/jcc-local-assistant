"""Small, per-match memory for the Windows coach's visible evidence."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from jccbrain.core.models import GameState, Phase, Player, ShopSlot, Unit
from jccbrain.core.rules import SetRules
from jccbrain.engine.early_economy import next_streak
from jccbrain.engine.economy import hp_rank

ROTATION_EXCLUSIONS = {8: 4, 7: 3, 6: 2, 5: 1, 4: 1}


def confirmed_shop_slot(slot: ShopSlot | None) -> bool:
    return bool(slot and not slot.item and not slot.unsure and slot.confidence is not None and slot.confidence >= .78)


@dataclass(frozen=True)
class PlayerVitalState:
    hp: int | None
    is_estimated: bool
    damage_range: tuple[int, int] | None
    alive: int | None
    hp_range: tuple[int, int] | None = None
    damage_is_fallback: bool = False

    @property
    def typical_lives_left(self) -> int | None:
        if self.hp is None or self.damage_range is None:
            return None
        low, high = self.damage_range
        hp = self.hp_range[0] if self.hp_range else self.hp
        return max(0, (hp - 1) // ((low + high + 1) // 2))

    @property
    def has_ghost_possibility(self) -> bool:
        return bool(self.alive and self.alive >= 3 and self.alive % 2)


@dataclass(frozen=True)
class Engagement:
    round: tuple[int, int]
    opponent: str
    lost_hp: int | None


@dataclass(frozen=True)
class MatchObservation:
    vital: PlayerVitalState
    streak: int | None
    results: tuple[bool, ...]
    streak_inferred: bool
    unlocked: frozenset[str]
    roster: tuple[Player, ...] = ()
    board: tuple[Unit, ...] = ()
    eliminated: frozenset[str] = frozenset()
    candidate_names: tuple[str, ...] | None = None
    engagements: tuple[Engagement, ...] = ()
    likely_next_names: tuple[str, ...] | None = None


def _pvp_between(first: tuple[int, int], last: tuple[int, int], rules: SetRules) -> list[tuple[int, int]]:
    return [(major, round_) for major in range(first[0], last[0] + 1) for round_ in range(1, 8)
            if first <= (major, round_) < last and major >= 2 and rules.round_kind(f'{major}-{round_}') == 'pvp']


class MatchObservations:
    def __init__(self):
        self.reset()

    def reset(self):
        self._hp_seen: tuple[tuple[int, int], int] | None = None
        self._losses: deque[tuple[int, int]] = deque(maxlen=8)
        self._results: deque[bool] = deque(maxlen=3)
        self._streak: int | None = None
        self._unlocked: set[str] = set()
        self._roster: tuple[Player, ...] = ()
        self._board = None
        self._eliminated: set[str] = set()
        self._opponent: tuple[tuple[int, int], str] | None = None
        self._engagements: deque[Engagement] = deque(maxlen=8)

    def _likely_opponents(self) -> tuple[str, ...] | None:
        alive = [row for row in self._roster if row.hp and row.hp > 0 and row.name not in self._eliminated]
        exclude = ROTATION_EXCLUSIONS.get(len(alive), 0)
        opponents = tuple(dict.fromkeys(row.name for row in alive if row.name and not row.is_self))
        recent = [entry.opponent for entry in reversed(self._engagements) if entry.opponent in opponents][:exclude]
        return (tuple(name for name in opponents if name not in recent) or None) if recent else None

    def observe(self, state: GameState, rules: SetRules, unlock_names: set[str]) -> MatchObservation:
        stage = state.stage_tuple
        previous = self._hp_seen
        own = not state.viewing and state.phase != Phase.SPECTATE
        hp = state.hp if own and state.hp is not None and 0 <= state.hp <= 100 else None
        recent = [damage for major, damage in self._losses if stage and major == stage[0]]
        battles = _pvp_between(previous[0], stage, rules) if previous and stage else []
        if own and stage and state.phase == Phase.COMBAT and state.opponent:
            opponent = state.opponent.get('name')
            if opponent and any(not row.is_self and row.name == opponent for row in self._roster):
                self._opponent = stage, opponent
        if hp is not None and stage and state.phase in (Phase.PLANNING, Phase.AUGMENT, Phase.CAROUSEL):
            if previous and stage > previous[0]:
                if self._opponent and self._opponent[0] in battles:
                    damage = previous[1] - hp if len(battles) == 1 and hp <= previous[1] else None
                    self._engagements.append(Engagement(*self._opponent, damage))
                    self._opponent = None
                if len(battles) == 1 and hp <= previous[1]:
                    loss = previous[1] - hp
                    self._results.append(loss == 0)
                    self._streak = next_streak(self._streak or 0, loss == 0)
                    if loss:
                        self._losses.append((battles[0][0], loss))
                        if battles[0][0] == stage[0]:
                            recent.append(loss)
                elif battles:
                    self._results.clear()
                    self._streak = None
            if not previous or stage >= previous[0]:
                self._hp_seen = stage, hp

        streak = state.streak or {}
        count = streak.get('n')
        observed_streak = own and type(count) is int and count >= 0 and streak.get('kind') in ('win', 'loss')
        if observed_streak:
            self._streak = count if streak['kind'] == 'win' else -count

        reference_damage = rules.stage_damage_fallback.get(stage[0]) if stage and not recent else None
        damage_range = (min(recent), max(recent)) if recent else reference_damage
        estimated = hp is None and previous is not None and own and stage is not None
        hp_range = None
        if estimated:
            hp = previous[1]
            if battles:
                low = max(0, hp - len(battles) * damage_range[1]) if damage_range else 0
                hp_range = (low, hp)

        if own and state.phase == Phase.PLANNING:
            self._unlocked.update(slot.name for slot in state.shop
                                  if state.shop_open and confirmed_shop_slot(slot) and slot.name in unlock_names)
            if not state.units_stale:
                self._unlocked.update(unit.name for unit in state.board if unit.known and unit.name in unlock_names)
                if stage and state.board:
                    self._board = (stage, tuple(state.board))
        ranking = hp_rank(state) if own else None
        candidates = None
        if ranking:
            self._roster = tuple(state.players)
            self._eliminated.update(row.name for row in state.players if row.name and not row.is_self and row.hp == 0)
            slots = state.raw.get('verified_candidate_slots')
            if isinstance(slots, (list, tuple)):
                frame_rows = (enumerate(state.players) if all(row.slot is None for row in state.players)
                              else ((row.slot, row) for row in state.players))
                mapped = {slot: row.name for slot, row in frame_rows if row.name and not row.is_self and row.hp}
                if all(type(slot) is int and slot in mapped for slot in slots):
                    candidates = tuple(dict.fromkeys(mapped[slot] for slot in slots))
        vital = PlayerVitalState(hp, estimated, damage_range, ranking[1] if ranking else None, hp_range,
                                 damage_is_fallback=reference_damage is not None)
        board = self._board[1] if self._board and stage and len(_pvp_between(self._board[0], stage, rules)) <= 1 else ()
        likely = self._likely_opponents() if own and candidates is None else None
        return MatchObservation(vital, self._streak, tuple(self._results), not observed_streak,
                                frozenset(self._unlocked), self._roster, board, frozenset(self._eliminated),
                                candidates, tuple(self._engagements), likely)
