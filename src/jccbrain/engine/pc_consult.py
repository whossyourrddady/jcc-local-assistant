"""Per-match, streaming dialogue. Only a confirmed local proposal can change preferences."""
from __future__ import annotations

import json
import logging
from concurrent.futures import CancelledError
from dataclasses import dataclass, field

from jccbrain.core import paths
from jccbrain.core.models import Phase
from jccbrain.core.pc_ai import ACTION_PARAMS, PROPOSAL_END, PROPOSAL_START, DecisionScope, conforms
from jccbrain.engine.llm import CompletionError

log = logging.getLogger(__name__)
RISK_NAMES = {'climb_master': '风险加权冲分', 'linear_avp': '线性均名', 'tournament_top1': '优先争第一'}
ACTION_PHASES = (Phase.PLANNING, Phase.AUGMENT)
PHASE_NAMES = {Phase.PLANNING: '备战', Phase.COMBAT: '战斗', Phase.AUGMENT: '强化', Phase.CAROUSEL: '选秀'}


class ProposalStream:
    """Keep only a possible partial marker from the displayed prose."""
    def __init__(self):
        self.text = ''
        self.held = ''
        self.footer: str | None = None

    def feed(self, chunk):
        if self.footer is not None:
            self.footer += chunk
            return self.text
        pending = self.held + chunk
        if PROPOSAL_START in pending:
            prose, self.footer = pending.split(PROPOSAL_START, 1)
            self.held = ''
        else:
            suffix = next((size for size in range(len(PROPOSAL_START) - 1, 0, -1)
                           if pending.endswith(PROPOSAL_START[:size])), 0)
            prose, self.held = (pending[:-suffix], pending[-suffix:]) if suffix else (pending, '')
        self.text += prose
        return self.text

    def proposals(self):
        if self.footer is None or not self.footer.rstrip().endswith(PROPOSAL_END):
            return []
        try:
            data = json.loads(self.footer.rstrip().removesuffix(PROPOSAL_END))
        except ValueError:
            return []
        return data if isinstance(data, list) and len(data) <= 2 else []


@dataclass
class Proposal:
    id: str
    scope: DecisionScope
    kind: str
    label: str
    params: dict
    reason: str
    applied: bool = False

    def available(self, scope, quiet):
        if self.applied or quiet or scope is None or self.scope.game_id != scope.game_id or scope.phase not in ACTION_PHASES:
            return False
        if self.kind in ('set_risk_mode', 'clear_ai_overrides'):
            return True
        if self.kind == 'set_scout_focus':
            return self.scope.stage == scope.stage and scope.phase == Phase.PLANNING
        if self.kind in ('set_deny_targets', 'set_unlock_policy'):
            return self.scope.stage.split('-')[0] == scope.stage.split('-')[0]
        return self.scope == scope


@dataclass
class ChatTurn:
    id: str
    scope: DecisionScope
    anchor: str
    question: str
    local_answer: str
    text: str = ''
    status: str = 'streaming'
    error: str = ''
    proposals: list[Proposal] = field(default_factory=list)


class PcChat:
    def __init__(self, post, emit, check_action):
        self._post, self._emit, self._check_action = post, emit, check_action
        self.scope: DecisionScope | None = None
        self.quiet = False
        self.session = ''
        self.turns: list[ChatTurn] = []
        self._sequence = 0
        self._pending = None

    def update(self, scope, quiet=False):
        if scope == self.scope and quiet == self.quiet:
            return
        self.scope, self.quiet = scope, quiet
        if self.turns:
            self._emit(self.view())

    def reset(self, session):
        self.cancel(publish=False)
        if self.turns:
            self._archive()
        self.session, self.scope, self.quiet = session, None, False
        self.turns.clear()
        self._emit(self.view())

    def _archive(self):
        target = paths.var_dir() / 'pc-chat'
        try:
            target.mkdir(exist_ok=True)
            (target / f'{self.session}.json').write_text(json.dumps(
                [self._row(turn) for turn in self.turns], ensure_ascii=False, indent=2), encoding='utf-8')
        except OSError:
            log.exception('归档对局对话失败')

    def history(self):
        history = []
        for turn in [row for row in self.turns if row.status == 'done'][-5:]:
            actions = '；'.join(proposal.label for proposal in turn.proposals if proposal.applied)
            history.extend((
                {'role': 'user', 'content': f'[{turn.anchor}] {turn.question}'},
                {'role': 'assistant', 'content': turn.text[:480] + (f'\n玩家已确认 {actions}' if actions else '')},
            ))
        return history

    def send(self, question, state, advice, submit, valid):
        self.cancel(publish=False)
        scope = self.scope
        self._sequence += 1
        anchor = f'{scope.stage} {PHASE_NAMES.get(scope.phase, scope.phase.value)}'
        if state.hp is not None:
            anchor += f' · {state.hp} 血'
        if state.gold is not None:
            anchor += f' · {state.gold} 金'
        local = advice.headline
        if advice.econ and advice.econ.reason not in local:
            local = '\n'.join(filter(None, (local, advice.econ.reason)))
        turn = ChatTurn(f'{self.session}.{self._sequence}', scope, anchor, question, local)
        self.turns.append(turn)
        parser = ProposalStream()
        last_text = ''

        def on_text(chunk):
            nonlocal last_text
            text = parser.feed(chunk)
            if text != last_text:
                last_text = text
                self._post(self._chunk, turn, text, valid)

        self._pending = submit(on_text)
        self._pending.add_done_callback(lambda finished: self._post(self._complete, turn, parser, finished, valid))
        self._emit(self.view())
        return {'id': turn.id}

    def _chunk(self, turn, text, valid):
        if self.turns and turn is self.turns[-1] and turn.status == 'streaming' and valid():
            turn.text = text
            self._emit(self.view())

    def _complete(self, turn, parser, finished, valid):
        if not self.turns or turn is not self.turns[-1] or turn.status != 'streaming':
            return
        self._pending = None
        if not valid():
            turn.status = 'cancelled'
            self._emit(self.view())
            return
        try:
            finished.result()
        except CancelledError:
            turn.status = 'cancelled'
        except CompletionError as exc:
            turn.status, turn.error = 'error', str(exc)
            if not turn.text:
                turn.text = turn.local_answer
        else:
            turn.text = parser.text.strip()
            turn.status = 'done'
            for index, data in enumerate(parser.proposals()):
                proposal = self._parse(turn, index, data)
                if proposal:
                    turn.proposals.append(proposal)
        self._emit(self.view())

    def _parse(self, turn, index, data):
        if not isinstance(data, dict) or not {'action_type', 'params', 'reason'} <= data.keys() or (
                data.keys() - {'action_type', 'params', 'reason', 'label'}):
            return None
        kind, params, reason = data['action_type'], data['params'], data['reason']
        schema = ACTION_PARAMS.get(kind) if isinstance(kind, str) else None
        if schema is None or not conforms(params, schema) or not isinstance(reason, str):
            return None
        label = self._check_action(kind, params)
        if label is None:
            return None
        return Proposal(f'{turn.id}.{index}', turn.scope, kind, label, params, reason[:80])

    def cancel(self, publish=True):
        if self._pending is not None:
            self.turns[-1].status = 'cancelled'
            pending, self._pending = self._pending, None
            pending.cancel()
            if publish:
                self._emit(self.view())

    def clear(self):
        self.cancel(publish=False)
        self.turns.clear()
        self._emit(self.view())

    def confirm(self, proposal_id, apply):
        proposal = next((proposal for turn in reversed(self.turns) for proposal in turn.proposals
                         if proposal.id == proposal_id), None)
        if proposal is None or not proposal.available(self.scope, self.quiet) or not self._check_action(
                proposal.kind, proposal.params):
            raise ValueError('这条提案已过期，请根据当前局势重新提问')
        apply(proposal.kind, proposal.params)
        proposal.applied = True
        self._emit(self.view())

    def _row(self, turn):
        return {'id': turn.id, 'anchor': turn.anchor, 'question': turn.question, 'text': turn.text,
                'status': turn.status, 'error': turn.error, 'stale': self.scope != turn.scope,
                'proposals': [{'id': p.id, 'label': p.label, 'reason': p.reason,
                               'allowed': p.available(self.scope, self.quiet) and bool(self._check_action(p.kind, p.params)),
                               'applied': p.applied} for p in turn.proposals]}

    def view(self):
        return {'session': self.session, 'quiet': self.quiet, 'turns': [self._row(turn) for turn in self.turns[-20:]]}
