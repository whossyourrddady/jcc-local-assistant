"""Current-patch evidence for the read-only Windows coach."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from statistics import median

from jccbrain.engine.augment_strategy import evaluate_offer


def _current_builds(state, target, db):
    if not target or state.level is None or target.comp.source != 'dataj':
        return []
    owned = {unit.name for unit in state.units if unit.known}
    matches = []
    for build in db.comp_builds(target.comp.id):
        details = build['details']
        if (build['people'] != state.level or (build['sample_count'] or 0) < 50
                or details.get('version') != target.comp.game_version):
            continue
        names = [unit['name'] for unit in build['heroes'] if unit['name']]
        matches.append({'rank': build['rank'], 'sample_count': build['sample_count'], 'units': names,
                        'owned': [name for name in names if name in owned],
                        'avg_placement': details.get('avg_placement'), 'win_rate': build['win_rate']})
    return sorted(matches, key=lambda row: (-len(row['owned']), row['rank']))[:2]


def _board_gap(advice, db, observed):
    def value(units):
        return sum((hero.tier + 1) * star + 1.5 * len(equipment) for name, star, equipment in units
                   if (hero := db.hero(name)))

    rivals = [value((unit['name'], unit['star'], unit['items']) for unit in row['units'] if unit['zone'] == 'board')
              for row in advice.opponents if row['loaded'] and row['hp'] != 0 and row['stale_rounds'] <= 1
              and row['level'] and sum(unit['zone'] == 'board' for unit in row['units']) >= row['level']]
    if observed.board and rivals:
        own = value((unit.name, unit.star, unit.items) for unit in observed.board)
        return (median(rivals) - own) / 3.
    return None


def enrich(state, advice, db, rules, observation, mode, *, priors=None):
    """Use comparable augment samples and expose the underlying rows for inspection."""
    target = advice.target
    comp_id = target.comp.id if target and (advice.locked or target.fit >= .45) else ''
    names = {option.name for option in advice.augments}
    groups = defaultdict(dict)
    rows = []
    if names:
        for row in db.augment_stats:
            if row['comp_id'] not in ('', comp_id) or row['stage'] not in (state.stage, 'all'):
                continue
            if row['name'] in names:
                rows.append(row)
            if row['sample_count'] >= 50 and row['avg_placement'] is not None:
                groups[row['source'], row['comp_id'], row['stage'], row['cohort']][row['name']] = row
    ordered = [('dataj', comp_id, state.stage)] if comp_id else []
    ordered += [('dataj', '', state.stage), ('maomi', '', state.stage), ('dataj', '', 'all'), ('maomi', '', 'all')]
    group = next((key for scope in ordered for key in groups if key[:3] == scope and names <= groups[key].keys()), None)
    chosen = {name: groups[group][name] for name in names} if group else {}
    pool_rows = groups[group].values() if group and group[2] == state.stage else ()
    best_name = None
    offer = evaluate_offer(state, advice, db, rules.augment_strategy, observation.vital, chosen,
                           pool_rows=pool_rows, board_gap=_board_gap(advice, db, observation) if names else None,
                           mode=mode, priors=priors)
    if offer:
        best_name = next(slot.name for slot in offer.slots if slot.index == offer.best_slot)
        advice.headline = offer.headline
        for option, slot in zip(sorted(advice.augments, key=lambda option: option.index), offer.slots):
            option.reason = slot.reason
    elif chosen and len(names) == 3:
        rule = {option.name: option.score for option in advice.augments}
        best = min(chosen.values(), key=lambda row: (row['avg_placement'], -rule[row['name']]))
        advice.headline = f"强化选 {best['name']}"
        best_name = best['name']
        advice.notes.append(f"{'阵容内' if best['comp_id'] else '全局'}同口径统计，{best['sample_count']} 个样本")
    elif advice.augments and len(names) < 3:
        advice.headline = f'已识别 {len(names)}/3 项强化，等待完整选项'
    elif advice.augments:
        best_name = max(advice.augments, key=lambda option: option.score).name
    advice.comps = advice.comps[:3]
    guides = [row for row in db.tempo_profiles if target and row['comp_id'] == target.comp.id]
    return {'patch': db.game_version, 'augment_stats': rows, 'tempo_profiles': guides,
            'comp_id': comp_id, 'augment_pick': best_name, 'builds': _current_builds(state, target, db),
            'augment_scope': next(iter(chosen.values())) if chosen else None,
            'augment_offer': asdict(offer) if offer else None}
