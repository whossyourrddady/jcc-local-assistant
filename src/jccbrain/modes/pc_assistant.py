"""Windows companion that reads the game and publishes text recommendations."""
from __future__ import annotations

import json
from collections import deque
from concurrent.futures import Future, TimeoutError
from datetime import datetime
from queue import SimpleQueue
from threading import Event
from time import perf_counter

from jccbrain.core.models import GameState, Phase
from jccbrain.core.paths import var_dir
from jccbrain.engine.advisor import Advice
from jccbrain.engine.match_observations import MatchObservations
from jccbrain.engine.pc_carousel import carousel_choices
from jccbrain.engine.pc_coach import PcCoach
from jccbrain.engine.pc_prompt import season_key
from jccbrain.engine.pc_intel import enrich
from jccbrain.engine.scout import ScoutShot
from jccbrain.hud.protocol import render_frame
from jccbrain.hud.state_machine import HudMode, PcHudStateMachine
from jccbrain.modes.base import Mode
from jccbrain.vision.eye.capture import CaptureError
from jccbrain.vision.replay import ReplayEnded, ReplayProvider

INTERVAL = {'waiting': 1.3, 'lobby': 1.25, 'unknown': .55, 'augment': .28, 'planning': .9,
            'combat': 1.15, 'pve': 1.15, 'carousel': .65}


class PcAssistantMode(Mode):
    key = 'assistant'
    title = '对局助手'

    def __init__(self, ctx, sink, *, replay=None, record=False):
        super().__init__(ctx, sink)
        self.replay = ReplayProvider(replay, ctx.settings.vision.replay_interval_ms / 1000, loop=False) if replay else None
        self.record_path = None
        if self.replay:
            self.title = '局势回放'
        elif record:
            self.title = '对局助手 · 记录局势'
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            self.record_path = var_dir() / 'pc-replays' / f'{stamp}.jsonl'
        self.snapshot = None
        self.revision = 0
        self.unit_frames = deque(maxlen=4)
        self.label_sample = None
        self._rolldown_requests: SimpleQueue[bool] = SimpleQueue()
        self._commands = SimpleQueue()
        self._wake = Event()
        self._scout_request = None
        self._sweeping = False
        self.observations = MatchObservations()
        self.hud = PcHudStateMachine()
        self._hud_remaining = 0
        self._stop_targets = ()
        self._last_own = None
        self.coach = PcCoach(ctx, self._post, sink.on_pc_chat, self.refresh_advice, replay=bool(self.replay))

    def _on_new_game(self):
        self.observations = MatchObservations()
        self.hud = PcHudStateMachine()
        self._hud_remaining = 0
        self._stop_targets = ()
        self._last_own = None
        self._scout_request = None
        self.coach.reset()

    def request_rolldown(self, enabled: bool):
        self._rolldown_requests.put(enabled)
        self._wake.set()

    def _selection_changed(self, selection):
        self._selection_revision = selection['revision']

    def _advice_inputs(self, state):
        names = {hero.name for hero in self.ctx.db.pool_heroes() if hero.unlock_conditions}
        self.observation = self.observations.observe(state, self.ctx.rules, names)
        if not self._game_watcher.pending_reset:
            self.coach.observe(state, self.observation, self._selection_revision)
        return {'observed': self.observation, 'rank_mode': self.coach.scoring,
                'round_preferences': self.coach.preferences}

    def _post(self, command, *args):
        self._commands.put((command, args))
        self._wake.set()

    def invoke(self, command, *args):
        result = Future()

        def run():
            if result.set_running_or_notify_cancel():
                try:
                    result.set_result(command(*args))
                except Exception as exc:
                    result.set_exception(exc)

        if self.stopped:
            raise ValueError('对局助手已停止')
        self._post(run)
        try:
            return result.result(2.5)
        except TimeoutError:
            result.cancel()
            raise ValueError('助手正在读图，请稍后再试') from None

    def confirm_proposal(self, proposal_id):
        self.coach.apply_action(proposal_id, self.sink.on_lock_changed, self.sink.on_watch_changed)

    def set_risk(self, value):
        self.coach.set_scoring(value)
        self.refresh_advice()

    def refresh_advice(self):
        if self.snapshot and not self.stopped:
            self.publish(self.snapshot[1], refresh=True)

    def refresh_selection(self):
        self._post(self.refresh_advice)

    def start_scout(self):
        if self.snapshot is None:
            raise ValueError('等待识别对局')
        _, state, _ = self.snapshot
        scout = self.coach.scouting
        available = not self.replay and hasattr(self.vision, 'capture_scout')
        problem = scout.problem(state, self.hud.mode == HudMode.ROLL_DOWN_MINIMAL, available)
        if problem:
            raise ValueError(problem)
        ids, _, _ = scout.queue(state)
        self._scout_request = (self.coach.clock.scope, season_key(self.ctx), state, scout.own,
                               [(seat, scout.roster[seat]) for seat in ids])
        scout.focus = ()
        scout.busy, scout.error = True, ''
        self._sweeping = True
        self.refresh_advice()

    def _run_scout(self):
        scope, data_key, state, own, targets = self._scout_request
        self._scout_request = None
        scout = self.coach.scouting
        try:
            frames, scout.error = self.vision.capture_scout(state, own, targets, lambda: self.stopped)
        except (CaptureError, OSError) as exc:
            scout.error = str(exc)
            frames = {}
        finally:
            self._sweeping = False
        if not frames or self.stopped:
            scout.busy = False
            return
        future = self.vision.read_scout(scope.stage, targets, frames)
        future.add_done_callback(lambda done: self._post(self._scout_finished, scope, data_key, done))

    def _scout_finished(self, scope, data_key, done):
        if scope.game_id != self.coach.clock.game_id:
            return
        self.coach.scouting.busy = False
        if data_key == season_key(self.ctx):
            self.coach.scanned(scope, done.result())
        self.refresh_advice()

    def _drain(self):
        self._wake.clear()
        while not self.stopped and not self._commands.empty():
            command, args = self._commands.get_nowait()
            command(*args)

    @property
    def vision(self):
        return self.replay if self.replay else super().vision

    def loop(self):
        previous = None
        try:
            while not self.stopped:
                started = perf_counter()
                state = self.vision.read()
                if self.stopped:
                    break
                scene = state.raw.get('_scene', state.phase.value)
                signature = (scene, state.stage, state.timer, state.gold, state.level, state.xp, state.hp,
                             state.shop, state.shop_open, state.traits, state.augments, state.augments_taken,
                             state.units, state.units_stale, state.board_count, state.item_bench,
                             state.carousel_targets,
                             state.players, state.players_stale, state.viewing, state.streak,
                             state.opponent, state.raw.get('verified_candidate_slots'),
                             state.raw.get('board_presence'), state.raw.get('inspecting_unit'),
                             self.ctx.settings.assistant.scoring_mode,
                             season_key(self.ctx),
                             self.ctx.assistant_selection()['revision'])
                if (signature != previous or state.raw.get('_spectate_scout')
                        or self.hud.mode == HudMode.ROLL_DOWN_MINIMAL or self.hud.confirming_population
                        or not self._rolldown_requests.empty()):
                    self.publish(state)
                    previous = signature
                if not self.replay:
                    deadline = started + INTERVAL.get(scene, .65)
                    while not self.stopped:
                        self._drain()
                        if self._scout_request:
                            self._run_scout()
                            previous = None
                            break
                        delay = deadline - perf_counter()
                        if delay <= 0:
                            break
                        self._wake.wait(delay)
                else:
                    self._drain()
        except ReplayEnded:
            return '回放结束'
        finally:
            self.snapshot = None
            self.coach.close()
            self.unit_frames.clear()
            self.label_sample = None
            self.vision.stop()
        return '已停止'

    def publish(self, state: GameState, *, refresh: bool = False) -> None:
        self.revision += 1
        if state.stage is None or state.phase == Phase.UNKNOWN:
            headline = state.raw.get('_message') or '等待识别到对局回合和商店'
            advice = Advice(state.stage, state.phase, headline=headline)
            self.snapshot = None
            self.coach.unavailable()
        else:
            started = perf_counter()
            advice = self.compute_advice(state, advance_game=not refresh)
            if (not refresh and not self.replay and not self._game_watcher.pending_reset and state.phase == Phase.SPECTATE
                    and (view := state.raw.get('_spectate_scout'))):
                shot = ScoutShot.from_dict(view, name=view['name'], round=view['round'], source='passive')
                if self.ctx.scout.add(shot, manual_view=True):
                    advice.opponents = self.ctx.scout.view(advice.target.comp.id if advice.target else None)
            if state.units_stale:
                advice.buys = [buy for buy in advice.buys if not buy.reason.startswith('补场上空位')]
                advice.sells = []
            if self.ctx.rules.borrowed:
                advice.targets = []
            advice.live_intel = enrich(state, advice, self.ctx.db, self.ctx.rules, self.observation, self.coach.scoring,
                                       priors=self.coach.priors())
            if state.phase == Phase.CAROUSEL:
                if self._last_own and self._last_own[0] == season_key(self.ctx):
                    advice.carousel = carousel_choices(state, self.ctx.db, self._last_own[1:])
            elif state.phase == Phase.PLANNING and not state.viewing:
                self._last_own = (season_key(self.ctx), state, advice)
            manual = None
            while not self._rolldown_requests.empty():
                manual = self._rolldown_requests.get_nowait()
            previous = self.hud.mode
            now = int(perf_counter() * 1000)
            if not refresh or manual is not None:
                self._hud_remaining = self.hud.update(state, self.observation.vital, now, manual)
            if self.hud.mode != HudMode.ROLL_DOWN_MINIMAL or previous != self.hud.mode:
                self._stop_targets = advice.round_plan.stop_targets if advice.round_plan else ()
            advice.pc_hud = render_frame(state, advice, self.observation, self.hud.mode, self._hud_remaining,
                                         self.hud.entered_at, int(now - started * 1000) if previous != self.hud.mode else 0,
                                         self._stop_targets)
            quiet = self.hud.mode == HudMode.ROLL_DOWN_MINIMAL
            scout_available = not self.replay and hasattr(self.vision, 'capture_scout')
            advice.pc_hud['scout'] = self.coach.scouting.panel(state, quiet, scout_available)
            advice.pc_hud['risk_mode'] = self.coach.scoring.value
            scouting = self.coach.scouting
            for row in advice.pc_hud['panel'].get('opponents', ()):
                row['seat'] = scouting.seats.get(row['key'])
                row['candidate'] = row['seat'] in scouting.candidates if scouting.candidates else None
            if self._sweeping:
                advice.pc_hud['shop'] = []
            state.raw['_advice_ms'] = round((perf_counter() - started) * 1000, 1)
            if self.record_path and not refresh:
                self._record(state)
            self.snapshot = (self.revision, state, advice)
            if not refresh and state.phase == Phase.PLANNING and state.raw.get('_unit_samples'):
                self.unit_frames.append(state)
            if self._game_watcher.pending_reset:
                self.coach.unavailable()
            else:
                self.coach.on_frame(state, advice, self.observation, quiet, scout_available)
        self.sink.on_state(state)
        self.sink.on_advice(advice)

    def _record(self, state):
        self.record_path.parent.mkdir(exist_ok=True)
        excluded = {'_unit_samples', '_spectate_scout', 'opponent', 'players', 'viewing'}
        observation = {key: value for key, value in state.raw.items() if key not in excluded}
        observation['players'] = [{key: value for key, value in player.items() if key != 'name'}
                                  for player in state.raw.get('players', [])]
        if state.viewing:
            viewing = {key: value for key, value in state.viewing.items() if key != 'name'}
            # PC 观战时可能只有昵称，回放仍需区分观战与己方视角。
            observation['viewing'] = viewing or {'self': False}
        with self.record_path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(observation, ensure_ascii=False) + '\n')
