"""The Windows HUD responds to observations, not timer-driven advice requests."""
from __future__ import annotations

from collections import deque
from enum import Enum

from jccbrain.core.models import GameState, Phase
from jccbrain.engine.match_observations import PlayerVitalState, confirmed_shop_slot


class HudMode(str, Enum):
    NORMAL_ECON = 'normal_econ'
    ROLL_DOWN_MINIMAL = 'roll_down_minimal'
    FINALS_POSITIONING = 'finals_positioning'
    CAROUSEL = 'carousel'


ROLLED_STAGES = {'3-2', '3-5', '4-1', '4-2', '4-5', '5-1', '5-2'}
ROLL_WINDOW_MS = 5_000
ROLL_IDLE_MS = 10_000


class PcHudStateMachine:
    def __init__(self):
        self.mode = HudMode.NORMAL_ECON
        self.entered_at = 0
        self._stage = None
        self._previous_shop: tuple[str | None, ...] = ()
        self._refreshes: deque[int] = deque()
        self._last_activity = None
        self._finals = False
        self._population_vote = None
        self._population_frames = 0
        self._last_frame = None

    @property
    def confirming_population(self) -> bool:
        return self._population_frames == 1 and self._population_vote != self._finals

    def _population(self, vital: PlayerVitalState, frame: int | None):
        if frame is not None and frame == self._last_frame:
            return
        self._last_frame = frame
        if vital.alive is None:
            self._population_frames = 0
            return
        vote = vital.alive in (2, 3)
        self._population_frames = self._population_frames + 1 if self._population_vote == vote else 1
        self._population_vote = vote
        if self._population_frames >= 2:
            self._finals = vote

    def _set_mode(self, mode: HudMode, now_ms: int):
        if self.mode != mode:
            self.mode = mode
            self.entered_at = now_ms

    def update(self, state: GameState, vital: PlayerVitalState, now_ms: int,
               manual: bool | None = None) -> int:
        self._population(vital, state.frame)
        base = HudMode.FINALS_POSITIONING if self._finals else HudMode.NORMAL_ECON
        if state.stage != self._stage or state.phase != Phase.PLANNING or state.viewing:
            self._stage = state.stage
            self._previous_shop = ()
            self._refreshes.clear()
            self._last_activity = None
            self._set_mode(HudMode.CAROUSEL if state.phase == Phase.CAROUSEL and not state.viewing else base, now_ms)
        if state.phase != Phase.PLANNING or state.viewing:
            return 0
        if self._last_activity is not None and now_ms - self._last_activity >= ROLL_IDLE_MS:
            self._refreshes.clear()
            self._last_activity = None
            self._set_mode(base, now_ms)

        shop = tuple(slot.name if confirmed_shop_slot(slot) else None for slot in state.shop) if state.shop_open else ()
        # Purchases empty slots. At least two confirmed replacements distinguish a refresh from OCR noise.
        replaced = sum(bool(before and after and before != after) for before, after in zip(self._previous_shop, shop))
        self._previous_shop = shop
        if replaced >= 2:
            self._refreshes.append(now_ms)
            self._last_activity = now_ms
        while self._refreshes and now_ms - self._refreshes[0] > ROLL_WINDOW_MS:
            self._refreshes.popleft()

        if manual is False:
            self._refreshes.clear()
            self._last_activity = None
            self._set_mode(base, now_ms)
            return 0
        if manual is True:
            self._last_activity = now_ms
            self._set_mode(HudMode.ROLL_DOWN_MINIMAL, now_ms)
        lives = vital.typical_lives_left
        if len(self._refreshes) >= 2 and (state.stage in ROLLED_STAGES or lives is not None and lives <= 1):
            self._set_mode(HudMode.ROLL_DOWN_MINIMAL, now_ms)
        if self.mode == HudMode.ROLL_DOWN_MINIMAL:
            assert self._last_activity is not None
            return ROLL_IDLE_MS - (now_ms - self._last_activity)
        self._set_mode(base, now_ms)
        return 0
