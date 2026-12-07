"""Pick among visible hero-and-item pairs using the current local plan."""
from __future__ import annotations

from jccbrain.engine.items import equipment_catalog_matches
from jccbrain.engine.scout import round_index


def carousel_choices(state, db, previous):
    if not equipment_catalog_matches(state, db):
        return []
    candidates = {}
    for target in state.carousel_targets:
        hero = db.heroes.get(target.hero_id)
        item = db.items.get(target.item_id)
        if hero and hero.in_pool and item:
            candidates[(hero.id, item.id)] = (hero, item)
    if not candidates or previous is None:
        return []
    own, advice = previous
    if round_index(state.stage) - round_index(own.stage) > 1:
        return []
    needs = {}
    for plan in advice.item_plan:
        profile = db.equipment_profiles.get(plan.get('item_id'))
        if plan['action'] == '备料' and profile and profile.patch == db.game_version:
            for id in set(profile.recipe_ids) & set(plan['missing_ids']):
                needs[id] = db.items[profile.item_id].name
    core = set(advice.round_plan.core) if advice.round_plan else set()
    deny = advice.round_plan.deny if advice.round_plan else {}
    owned = own.owned_copies() if not own.units_stale else {}
    result = []
    for priority in ('装优先', '人优先', '卡对手'):
        scored = []
        for key, (hero, item) in candidates.items():
            copies = owned.get(hero.name, 0)
            if priority == '装优先' and item.id in needs:
                scored.append((copies == 2, hero.cost, key, f'补齐 {needs[item.id]} 的配方'))
            elif priority == '人优先' and hero.name in core:
                scored.append((copies in (2, 8), hero.cost, key,
                               '可立即补出升星' if copies in (2, 8) else '当前阵容核心'))
            elif priority == '卡对手' and hero.name in deny:
                scored.append((False, hero.cost, key, deny[hero.name]))
        if scored:
            _, _, key, reason = max(scored)
            hero, item = candidates.pop(key)
            result.append({'priority': priority, 'hero_id': hero.id, 'item_id': item.id,
                           'hero': hero.name, 'item': item.name, 'reason': reason})
    return result
