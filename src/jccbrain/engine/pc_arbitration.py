"""Only comparable local offer scores can receive a bounded semantic prior."""
from __future__ import annotations

from jccbrain.core.models import Phase


def offer_options(advice, db):
    offer = advice.live_intel.get('augment_offer')
    if not offer:
        return ()
    slots = sorted(offer['slots'], key=lambda slot: (-slot['score'], slot['index']))
    return tuple((f'A:{augment.id}', slot['name'], slot['score'], slot['index'])
                 for slot in slots if (augment := db.augment(slot['name'])))


def offer_fork(advice, observation, db):
    intel = advice.live_intel
    offer = intel.get('augment_offer')
    lives = observation.vital.typical_lives_left
    if advice.phase != Phase.AUGMENT or not offer or (lives is not None and lives <= 1):
        return ()
    options = offer_options(advice, db)
    if len(options) != 3:
        return ()
    span = options[0][2] - options[-1][2]
    if span <= 0 or offer['best_below_pool']:
        return ()
    if intel.get('augment_scope') and options[0][2] - options[1][2] > .05 * span:
        return ()
    return options


def normalized_priors(result, options):
    allowed = {option_id: index for option_id, _, _, index in options}
    return {allowed[row['option_id']]: row['delta'] * result['confidence']
            for row in result['adjustments'] if row['option_id'] in allowed}
