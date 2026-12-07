"""Equipment evidence derived once from the current GameDB catalogue."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from jccbrain.data.intel import dataj_matches_patch
from jccbrain.data.models import Item


TACTICS = {
    '破甲': ('破甲', '削减护甲', '护甲削减', '降低目标护甲'),
    '减魔抗': ('魔抗击碎', '削减魔抗', '降低目标魔抗', '降低魔法抗性'),
    '重伤': ('重伤', '降低所受治疗', '减少治疗效果'),
    '防控': ('免疫控制', '免疫所有控制', '控制免疫'),
    '防切': ('后排保护', '后排友军获得护盾', '后排友军获得伤害减免'),
}


def item_role(item: Item | None) -> str | None:
    if not item or not item.description:
        return None
    # The wearer's stats are on the first line. Effects on a target do not define the wearer's role.
    stats = item.description.split('\n', 1)[0]
    ad, ap = '物理加成' in stats, '法术加成' in stats
    if ad != ap:
        return 'AD' if ad else 'AP'
    if not ad and not ap and re.search('生命|护甲|魔抗|魔法抗性', stats) and not re.search('攻速|攻击速度|暴击', stats):
        return '坦克'
    return None


@dataclass(frozen=True)
class EquipmentProfile:
    item_id: str
    season_id: str
    patch: str | None
    kind: str | None
    role: str
    versatility: str
    tags: tuple[str, ...]
    recipe_ids: tuple[str, ...]
    trait_id: str | None
    comp_ids: tuple[str, ...]
    hero_ids: tuple[str, ...]
    recommendations: int


def build_equipment_profiles(items, heroes, hero_names, comps, season_id, patch):
    item_names = {item.name: item.id for item in items.values()}
    usage = defaultdict(set)
    for comp in comps:
        if (comp.source != 'dataj' or not dataj_matches_patch(patch, comp.game_version)
                or (comp.sample_count or 0) < 50):
            continue
        for unit in comp.heroes:
            hero = heroes.get(unit.hero_id) or hero_names.get(unit.name)
            if hero:
                for name in unit.items:
                    if name in item_names:
                        usage[item_names[name]].add((comp.id, hero.pool_id))

    profiles = {}
    for item in items.values():
        evidence = usage[item.id]
        comp_ids = tuple(sorted({comp for comp, _ in evidence}))
        holders = Counter(hero for _, hero in evidence)
        hero_ids = tuple(sorted(holders))
        if item.trait_id:
            versatility = '专装'
        elif len(comp_ids) < 4:
            versatility = '未知'
        elif max(holders.values()) / len(evidence) >= .8:
            versatility = '专装'
        else:
            versatility = '泛用' if len(holders) >= 3 else '半锁'
        text = item.description + ' ' + (item.effect_type or '')
        tags = tuple(tag for tag, evidence_words in TACTICS.items() if any(word in text for word in evidence_words))
        role = item_role(item) or ('功能' if tags or item.trait_id else '未知')
        recipe = item.recipe if len(item.recipe) == 2 and all(part in items for part in item.recipe) else ()
        profiles[item.id] = EquipmentProfile(item.id, season_id, patch, item.kind, role, versatility, tags,
                                             recipe, item.trait_id, comp_ids, hero_ids, len(evidence))
    return profiles
