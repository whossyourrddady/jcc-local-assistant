"""Own the Windows coach's scoped model signals and confirmed player preferences."""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace

from jccbrain.core.models import Phase
from jccbrain.core.pc_ai import CallType, DecisionClock
from jccbrain.engine.llm import CompletionError
from jccbrain.engine.pc_arbitration import normalized_priors, offer_fork, offer_options
from jccbrain.engine.pc_cloud import LIMITS, PcCloud
from jccbrain.engine.pc_consult import PcChat, RISK_NAMES
from jccbrain.engine.pc_prompt import PcPrompt, hero_of, live_payload, lobby_payload, scout_payload, season_key
from jccbrain.engine.pc_scouting import PcScouting, scout_node
from jccbrain.engine.pc_strategy import RoundPreferences
from jccbrain.engine.placement import ScoringMode


class PcCoach:
    def __init__(self, ctx, post, emit, republish, *, replay):
        self.ctx, self.post, self.republish = ctx, post, republish
        self.replay = replay
        self.prompt = PcPrompt()
        self.chat = PcChat(post, emit, self._check_action)
        self._cloud = None
        self._jobs = {}
        self._config = None
        self.reset()

    def reset(self):
        self.clear_signals()
        self.clock = DecisionClock()
        self.scouting = PcScouting(self.ctx.scout)
        self.preferences = RoundPreferences()
        self.risk_override = None
        self.risk_from_chat = False
        self.prior = None
        self.live = None
        self._live_data_key = None
        self._last_roster = None
        self.chat.reset(self.clock.game_id)

    def close(self):
        self.clear_signals()
        self.live = None
        self.chat.reset('')
        if self._cloud:
            self._cloud.close()

    def clear_signals(self):
        for future in self._jobs.values():
            future.cancel()
        self._jobs.clear()
        self._attempted = set()

    @property
    def scoring(self):
        return self.risk_override or ScoringMode(self.ctx.settings.assistant.scoring_mode)

    def set_scoring(self, scoring, *, from_chat=False):
        self.risk_override = ScoringMode(scoring)
        self.risk_from_chat = from_chat

    def observe(self, state, observation, selection):
        cfg = self.ctx.settings.llm
        data_key = season_key(self.ctx)
        config = (cfg.enabled, cfg.model, cfg.base_url, cfg.provider, cfg.auto_scout_budget_usd,
                  cfg.auto_strategy_budget_usd, data_key)
        if self._config != config:
            if self._config is not None:
                self.clear_signals()
                self.scouting.plan = ()
                self.ctx.scout.clear_pc_inferences()
                self.prior = None
                if self._config[-1] != data_key:
                    self.chat.cancel()
            self._config = config
        self.scouting.observe(state, observation)
        constraints = (self.scoring, self.preferences, self.scouting.focus, self.scouting.focus_round, data_key)
        self.clock.observe(state, observation, self.ctx.rules, selection, self.ctx.game_augments,
                           constraints, self.scouting.batch)

    def priors(self):
        return self.prior[1] if self.prior and self.prior[0] == self.clock.scope else None

    def on_frame(self, state, advice, observation, quiet, scout_available):
        self.live = (state, advice, observation) if not state.viewing and state.phase not in (
            Phase.UNKNOWN, Phase.SPECTATE, Phase.ENDED, Phase.RECONNECT) else None
        self._live_data_key = season_key(self.ctx)
        self.chat.update(self.clock.scope if self.live else None, quiet)
        if not self.live:
            return
        if not self.replay and not quiet:
            self._auto_plan(state, advice, scout_available)
            self._arbitrate(advice, observation)

    def unavailable(self):
        self.live = None
        self.chat.update(None)

    def _enabled(self, kind):
        cfg = self.ctx.settings.llm
        return (not self.replay and cfg.enabled and getattr(cfg, LIMITS[kind][2]) > 0
                and cfg.provider == 'openai' and self.ctx.llm.ready)

    def _send(self, kind, scope, payload, *, history=(), batch=None, on_text=None):
        messages, prefix_hash = self.prompt.messages(kind, self.ctx, payload, history)
        if self._cloud is None:
            self._cloud = PcCloud()
        return self._cloud.submit(self.ctx.llm, kind, scope, messages, prefix_hash, scout_batch=batch, on_text=on_text)

    def _auto(self, kind, key, scope, payload, apply, *, batch=None):
        if (kind, key) in self._attempted:
            return
        self._attempted.add((kind, key))
        previous = self._jobs.get(kind)
        if previous is not None and kind != CallType.LOBBY_ROUTE:
            previous.cancel()
        job_id = (kind, key) if kind == CallType.LOBBY_ROUTE else kind
        data_key = season_key(self.ctx)
        future = self._send(kind, scope, payload, batch=batch)
        self._jobs[job_id] = future

        def completed(finished):
            if self._jobs.get(job_id) is not finished:
                return
            del self._jobs[job_id]
            try:
                result = finished.result()
            except (CompletionError, CancelledError):
                return
            if (scope.game_id == self.clock.game_id and data_key == season_key(self.ctx)
                    and self._enabled(kind) and apply(result)):
                self.republish()

        future.add_done_callback(lambda done: self.post(completed, done))

    def _auto_plan(self, state, advice, scout_available):
        scout, kind = self.scouting, CallType.SCOUT_PLAN
        if not scout_available or state.phase != Phase.PLANNING or state.players_stale or not scout.roster:
            return
        key = scout.queue_key(state)
        roster_changed = key[1:] != self._last_roster
        self._last_roster = key[1:]
        if ((not roster_changed and not scout_node(state)) or (kind, key) in self._attempted
                or not self._enabled(kind)):
            return
        scope = self.clock.scope
        latest = scout.views_by_seat()
        payload = scout_payload(self.ctx.db, scope, state, scout.roster, latest,
                                advice.round_plan.core if advice.round_plan else (), scout.candidates)

        def apply(result):
            if self.live and not self.chat.quiet and self.live[0].phase == Phase.PLANNING and (
                    self.scouting.queue_key(self.live[0]) == key):
                self.scouting.set_plan(key, result)
                return True
            return False

        self._auto(kind, key, scope, payload, apply)

    def scanned(self, scope, shots):
        scout, kind = self.scouting, CallType.LOBBY_ROUTE
        if scope.game_id != self.clock.game_id or not shots:
            return
        previous = {seat: {'round': row['round'], 'route': row['inference']['route']}
                    for seat, row in scout.views_by_seat().items() if row['inference']}
        batch = scout.batch + 1
        fresh = scout.book.add_pc_batch(batch, shots)
        if not fresh:
            return
        scout.batch = batch
        if self._enabled(kind):
            def apply(result):
                inferences = {}
                for row in result['players']:
                    seat = row['seat']
                    if seat not in fresh or seat not in scout.roster:
                        continue
                    comp = self.ctx.enabled_comp(row['comp_id']) if row['comp_id'] else None
                    seen = {hero.id for unit in fresh[seat].board + fresh[seat].bench
                            if unit.known and (hero := self.ctx.db.hero(unit.name))}
                    contested = {hero.id for ref in row['contested']
                                 if (hero := hero_of(self.ctx.db, ref)) and hero.id in seen}
                    inferences[seat] = {'round': fresh[seat].round, 'comp_id': comp.id if comp else None,
                                        'route': row['route'][:24], 'lock': row['lock'], 'threat': row['threat'],
                                        'contested_ids': sorted(contested),
                                        'evidence': row['evidence'][:55]}
                return scout.book.apply_pc_inferences(batch, inferences)

            self._auto(kind, batch, scope, lobby_payload(self.ctx.db, scope, fresh, previous), apply, batch=batch)
    def _arbitrate(self, advice, observation):
        kind, scope = CallType.STRATEGY_ARB, self.clock.scope
        if (kind, scope.epoch) in self._attempted or not self._enabled(kind):
            return
        options = offer_fork(advice, observation, self.ctx.db)
        if not options:
            return

        def apply(result):
            if self.live and self.clock.scope == scope and not self.chat.quiet:
                priors = normalized_priors(result, options)
                if priors:
                    self.prior = scope, priors
                    return True
            return False

        self._auto(kind, scope.epoch, scope, self._live_payload(options), apply)

    def _live_payload(self, options=()):
        state, advice, observed = self.live
        return live_payload(self.ctx.db, self.clock.scope, state, advice, observed, self.scoring, self.preferences.deny,
                            self.preferences.abandoned, self.scouting.context_rows(), options)

    def ask(self, question):
        if self.replay:
            raise ValueError('局势回放使用本地建议')
        if self.live is None or self.chat.quiet or self._live_data_key != season_key(self.ctx):
            raise ValueError('等到识别出局内画面或退出大 D 再提问')
        state, advice, _ = self.live
        scope = self.clock.scope
        payload = self._live_payload(offer_options(advice, self.ctx.db)[:2]) + '\n\n[PLAYER_QUESTION]\n' + question
        history = self.chat.history()
        data_key = self._live_data_key
        return self.chat.send(question, state, advice, lambda on_text: self._send(
            CallType.MANUAL_CHAT, scope, payload, history=history, on_text=on_text),
            lambda: data_key == season_key(self.ctx))

    def _check_action(self, kind, params):
        if self.live is None or self.replay or self._live_data_key != season_key(self.ctx):
            return None
        _, advice, observed = self.live
        if kind == 'lock_comp':
            id = params['comp_id']
            comp = self.ctx.enabled_comp(id) if id else None
            return ('解除本局锁阵' if id is None else f'锁定 {comp.name}' if comp and comp.heroes else None)
        if kind == 'watch_comp':
            comps = [self.ctx.enabled_comp(id) for id in params['comp_ids']]
            active = advice.selection.get('preset_ids', ())
            if (all(comp and comp.heroes and comp.id in active for comp in comps)
                    and len(set(self.ctx.game_watch_ids) | set(params['comp_ids'])) <= 4):
                return '关注 ' + '、'.join(dict.fromkeys(comp.name for comp in comps))
        if kind == 'set_risk_mode':
            return '切换为' + RISK_NAMES[params['mode']]
        if kind == 'set_deny_targets':
            seen = {unit['name'] for row in self.scouting.views_by_seat().values() if row['stale_rounds'] <= 1
                    for unit in row['units']}
            heroes = [hero_of(self.ctx.db, ref) for ref in params['heroes']]
            if all(hero and hero.in_pool and hero.tier >= 4 and hero.name in seen for hero in heroes):
                return '防卡 ' + '、'.join(hero.name for hero in heroes)
        if kind == 'set_unlock_policy':
            hero = hero_of(self.ctx.db, params['hero'])
            if (hero and hero.name not in observed.unlocked and hero.unlock_conditions and advice.target
                    and hero.name in {carry.name for carry in advice.target.comp.carries}):
                return ('暂停解锁 ' if params['status'] == 'abandoned' else '恢复解锁 ') + hero.name
        if kind == 'set_scout_focus' and set(params['seats']) <= self.scouting.roster.keys():
            return '下次快扫优先看 ' + '、'.join(f'{seat} 号' for seat in params['seats'])
        if kind == 'clear_ai_overrides':
            return '清除临时 AI 偏好'
        return None

    def apply_action(self, proposal_id, notify_lock, notify_watch):
        def apply(kind, params):
            if kind == 'lock_comp':
                with self.ctx.selection_lock:
                    self.ctx.game_lock_id = params['comp_id'] or ''
                notify_lock()
            elif kind == 'watch_comp':
                with self.ctx.selection_lock:
                    self.ctx.game_watch_ids = list(dict.fromkeys((*self.ctx.game_watch_ids, *params['comp_ids'])))
                notify_watch()
            elif kind == 'set_risk_mode':
                self.set_scoring(params['mode'], from_chat=True)
            elif kind == 'set_deny_targets':
                names = frozenset(hero_of(self.ctx.db, ref).id for ref in params['heroes'])
                if params['mode'] == 'add':
                    names |= self.preferences.deny
                self.preferences = replace(self.preferences, deny=names)
            elif kind == 'set_unlock_policy':
                id = hero_of(self.ctx.db, params['hero']).id
                names = self.preferences.abandoned
                names = names | {id} if params['status'] == 'abandoned' else names - {id}
                self.preferences = replace(self.preferences, abandoned=names)
            elif kind == 'set_scout_focus':
                self.scouting.focus = tuple(dict.fromkeys(params['seats']))
                self.scouting.focus_round = self.clock.scope.stage
            elif kind == 'clear_ai_overrides':
                if self.risk_from_chat:
                    self.risk_override = None
                    self.risk_from_chat = False
                self.preferences = RoundPreferences()
                self.scouting.focus = self.scouting.plan = ()
                self.ctx.scout.clear_pc_inferences()
                self.prior = None
                for future in self._jobs.values():
                    future.cancel()
                self._jobs.clear()
            else:
                raise AssertionError(kind)

        self.chat.confirm(proposal_id, apply)
        self.republish()
