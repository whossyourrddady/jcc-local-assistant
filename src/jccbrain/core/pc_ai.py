"""Windows coach model contracts and the scope of local decisions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from uuid import uuid4

from jccbrain.core.models import Phase


class CallType(StrEnum):
    SCOUT_PLAN = 'scout_plan'
    LOBBY_ROUTE = 'lobby_route'
    STRATEGY_ARB = 'strategy_arb'
    MANUAL_CHAT = 'manual_chat'


@dataclass(frozen=True)
class DecisionScope:
    game_id: str
    stage: str
    phase: Phase
    epoch: int


class DecisionClock:
    def __init__(self):
        self.game_id = uuid4().hex
        self.scope: DecisionScope | None = None
        self._known = {}
        self._gold_anchor: int | None = None

    def observe(self, state, observation, rules, selection, augments, constraints, scout_batch):
        values = {
            'round': state.stage, 'phase': state.phase, 'selection': selection,
            'constraints': constraints, 'scout': scout_batch, 'unlocked': observation.unlocked,
            'augments': tuple(augments), 'level': state.level,
        }
        if not state.viewing and state.phase in (Phase.PLANNING, Phase.AUGMENT, Phase.CAROUSEL):
            if not observation.vital.is_estimated:
                values['hp'] = observation.vital.hp
            if state.gold is not None:
                values['interest'] = rules.interest(state.gold)
                if self._gold_anchor is None or abs(state.gold - self._gold_anchor) >= 10:
                    self._gold_anchor = state.gold
                values['gold_anchor'] = self._gold_anchor
            if not state.units_stale:
                values['units'] = tuple(sorted((unit.zone, unit.name, unit.star, _item_names(unit.items))
                                               for unit in state.units))
            values['items'] = _item_names(state.item_bench)
        if state.phase == Phase.AUGMENT and len(state.augments) == 3 and all(offer.name for offer in state.augments):
            values['offers'] = tuple((offer.name, offer.refresh) for offer in state.augments)
        if state.phase == Phase.CAROUSEL and state.carousel_targets:
            values['carousel'] = frozenset(state.carousel_targets)
        changed = any(self._known.get(key) != value for key, value in values.items() if value is not None)
        self._known.update((key, value) for key, value in values.items() if value is not None)
        epoch = self.scope.epoch + int(changed) if self.scope else 1
        self.scope = DecisionScope(self.game_id, state.stage, state.phase, epoch)
        return self.scope


def _item_names(items):
    return tuple(sorted(name if not name.startswith('?') else '?' for item in items if (name := item.get('name'))))


def _object(**properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


def _array(item, maximum, minimum=0):
    return {'type': 'array', 'items': item, 'minItems': minimum, 'maxItems': maximum}


def _choice(*values):
    return {'type': 'string', 'enum': values}


def _schema(name, **fields):
    return {'name': name, 'strict': True, 'schema': _object(**fields)}


TEXT = {'type': 'string'}
SEAT = {'type': 'integer', 'minimum': 1, 'maximum': 8}
SCHEMAS = {
    CallType.SCOUT_PLAN: _schema('scout_plan',
        scope=_choice('candidates', 'all_alive', 'contested_focus'),
        targets=_array(SEAT, 7, 1), reason=TEXT),
    CallType.LOBBY_ROUTE: _schema('lobby_route', players=_array(_object(
        seat=SEAT, comp_id={'type': ['string', 'null']}, route=TEXT,
        lock=_choice('locked', 'flex', 'unknown'), contested=_array(TEXT, 4),
        threat=_choice('low', 'medium', 'high', 'lethal_spike'), evidence=TEXT,
    ), 7, 1)),
    CallType.STRATEGY_ARB: _schema('strategy_arb',
        confidence={'type': 'number', 'minimum': 0, 'maximum': 1},
        adjustments=_array(_object(option_id=TEXT,
                                  delta={'type': 'number', 'minimum': -.15, 'maximum': .15}), 3, 1),
        reason=TEXT),
}

ACTION_PARAMS = {
    'lock_comp': _object(comp_id={'type': ['string', 'null']}),
    'watch_comp': _object(comp_ids=_array(TEXT, 3, 1)),
    'set_risk_mode': _object(mode=_choice('climb_master', 'linear_avp', 'tournament_top1')),
    'set_deny_targets': _object(heroes=_array(TEXT, 3, 1), mode=_choice('add', 'replace')),
    'set_unlock_policy': _object(hero=TEXT, status=_choice('abandoned', 'pending')),
    'set_scout_focus': _object(seats=_array(SEAT, 7, 1)),
    'clear_ai_overrides': _object(),
}


def _number(value):
    return type(value) in (int, float) and -float('inf') < value < float('inf')


_TYPES = {'string': lambda value: isinstance(value, str), 'null': lambda value: value is None,
          'number': _number, 'integer': lambda value: type(value) is int,
          'array': lambda value: isinstance(value, list), 'object': lambda value: isinstance(value, dict)}


def conforms(value, schema):
    """Validate the same small schema subset sent to the model."""
    kind = schema['type']
    if isinstance(kind, list):
        return any(_TYPES[option](value) for option in kind)
    if not _TYPES[kind](value):
        return False
    if kind == 'object':
        fields = schema['properties']
        return value.keys() == fields.keys() and all(conforms(value[key], field) for key, field in fields.items())
    if kind == 'array':
        return schema['minItems'] <= len(value) <= schema['maxItems'] and all(
            conforms(item, schema['items']) for item in value)
    if kind in ('number', 'integer'):
        return schema['minimum'] <= value <= schema['maximum']
    return 'enum' not in schema or value in schema['enum']


PROPOSAL_START = '<<<ACTION_PROPOSALS>>>'
PROPOSAL_END = '<<<END_ACTION_PROPOSALS>>>'
