"""Build the PC coach's shared system prefix and text-only live context."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256

from jccbrain.core.models import COPIES_PER_STAR
from jccbrain.core.pc_ai import PROPOSAL_END, PROPOSAL_START, CallType
from jccbrain.data.db import enabled_comp_sources
from jccbrain.engine.items import equipment_item
from jccbrain.engine.match_observations import confirmed_shop_slot


CORE = """你是金铲铲之战电脑版的对局教练。按当前局势比较当轮动作与下一步，整局目标是最大化风险加权的结算名次收益。
本地读取是事实，本地计算决定停手线和商店标记。对手路线只是推断。不要编造牌池、胜率或未读出的血量、装备和棋子；不能替玩家执行操作或指定商店格位。
? 表示未确认，~ 表示估计。H/I/T/A 分别为棋子、装备、羁绊、强化的当季 ID。棋子编码是 H:id*星[I:id]，文字名见 LABELS。手上持有与已穿装备分开，装备栏才是空闲库存。"""

TASK = {
    CallType.SCOUT_PLAN: """返回 JSON 侦察预案。targets 按观察优先顺序排列，只能用传入的存活对手编号。scope 为 candidates、all_alive 或 contested_focus。reason 用 30 字内说明目的。没有可靠候选时看当前存活对手，不猜编号。""",
    CallType.LOBBY_ROUTE: """返回 JSON players。只给本批 fresh 的编号，comp_id 取阵容表或 null。route 说可能路线，lock 取 locked/flex/unknown，threat 取 low/medium/high/lethal_spike，contested 只列已观测关键棋子的 H:id，evidence 用可见证据说明推断。""",
    CallType.STRATEGY_ARB: """返回 JSON，供本地在相近选项中参考。只能用 LOCAL 的选项 ID，adjustments 的 delta 为评分跨度的偏置比例，范围 ±0.15；confidence 在 0 至 1；reason 用一句话说明语义依据。金币、概率和实际执行由本地计算。""",
    CallType.MANUAL_CHAT: f"""先给 1 句结论和 2～3 条当前局势依据，通常不超过 150 字；追问可展开。优先以最新 LIVE_STATE 作答，历史仅供承接话题。尊重已锁阵容和玩家约束。
只有明确的策略变更意图才给 0～2 张提案。正文结束后附 {PROPOSAL_START}、JSON 数组、{PROPOSAL_END}。每项为 action_type、params、reason。白名单参数为：
lock_comp: comp_id（阵容索引或 null）；watch_comp: comp_ids（阵容索引 1～3 项）；
set_risk_mode: mode（climb_master/linear_avp/tournament_top1）；
set_deny_targets: heroes（高费棋子 H:id 1～3 项）, mode（add/replace）；
set_unlock_policy: hero（当前解锁任务棋子的 H:id）, status（abandoned/pending）；
set_scout_focus: seats（存活对手编号）；clear_ai_overrides: 空 params。
提案须由玩家确认。只有分析需求时不输出提案段。""",
}


def _text(value):
    return str(value) if value is not None else '?'


def _names(values):
    return ','.join(values) or '∅'


def hero_of(db, ref):
    return db.heroes.get(ref.removeprefix('H:')) or db.hero(ref)


def season_key(ctx):
    db = ctx.db
    return (db.season_id, db.game_version, db.stats_version, id(db.heroes), id(db.items), id(db.traits),
            id(db.augments), id(db.comps), id(db.official_comps), id(db.equipment_profiles),
            enabled_comp_sources(ctx.settings.data))


class EntityLabels:
    def __init__(self, db):
        self.db = db
        self._labels = {}
        self._items_by_name = {item.name: item for item in db.items.values()}

    def _ref(self, kind, row):
        if row is None:
            return '?'
        ref = f'{kind}:{row.id}'
        self._labels[ref] = row.name
        return ref

    def hero(self, value):
        return self._ref('H', hero_of(self.db, value))

    def item(self, value):
        item = (equipment_item(value, self.db, self._items_by_name) if isinstance(value, dict)
                else self.db.items.get(value) or self._items_by_name.get(value))
        ref = self._ref('I', item)
        profile = self.db.equipment_profiles.get(item.id) if item else None
        if profile and profile.patch == self.db.game_version:
            recipe = '+'.join(self._ref('I', self.db.items[id]) for id in profile.recipe_ids)
            fields = [role for role in (profile.role, profile.versatility, *profile.tags) if role != '未知']
            if recipe:
                fields.append(recipe)
            if fields:
                self._labels[ref] = f'{item.name}({",".join(fields)})'
        return ref

    def trait(self, value):
        return self._ref('T', self.db.trait(value))

    def augment(self, value):
        return self._ref('A', self.db.augments.get(value) or self.db.augment(value))

    def units(self, units):
        lines = []
        for unit in units:
            ref = self.hero(unit.name) if unit.known else '?'
            items = _names(self.item(item) for item in unit.items)
            lines.append(f'{ref}*{unit.star}' + (f'[{items}]' if unit.items else '') if ref != '?' else '?')
        return _names(lines)

    def block(self):
        return '[LABELS] ' + ' '.join(f'{ref}={label}' for ref, label in sorted(self._labels.items())) if self._labels else ''


class PcPrompt:
    def __init__(self):
        self._season_key = None
        self._season = ''

    def messages(self, kind, ctx, payload, history=()):
        if kind == CallType.SCOUT_PLAN:
            prefix = CORE
        else:
            db, rules = ctx.db, ctx.rules
            key = season_key(ctx)
            if self._season_key != key:
                self._season_key = key
                self._season = self._build_season(db, rules, ctx.enabled_comps())
            prefix = CORE + '\n\n' + self._season
        return ([{'role': 'system', 'content': prefix + '\n\n' + TASK[kind]}, *history,
                 {'role': 'user', 'content': payload}], sha256(prefix.encode()).hexdigest()[:16])

    @staticmethod
    def _build_season(db, rules, comps):
        pool = (_names(f'{tier}:{size}' for tier, size in sorted(rules.pool_size.items()))
                if rules.pool_size and not rules.borrowed else '?')
        xp = (','.join(f'{level}:{amount}' for level, amount in sorted(rules.xp_to_next.items()) if level in (8, 9))
              if not rules.borrowed else '') or '?'
        refs = EntityLabels(db)
        lines = [f'[SEASON] {db.season_id} patch={_text(db.game_version)} stats={_text(db.stats_version)} pool={pool} xp_8_9={xp} '
                 f'borrowed={int(rules.borrowed)} unlocks={int(rules.unit_unlocks)}',
                 '[COMPS] id|阵容|核心棋子[核心装备]']
        for comp in sorted((comp for comp in comps if comp.heroes), key=lambda row: row.id):
            cores = _names(refs.hero(hero.hero_id) + (f'[{_names(refs.item(value) for value in hero.items[:3])}]'
                           if hero.items and hero.is_carry else '')
                           for hero in comp.heroes if hero.is_core or hero.is_carry)
            lines.append(f'{comp.id}|{comp.name}|{cores}')
        return '\n'.join(filter(None, (*lines, refs.block())))


def scout_payload(db, scope, state, roster, latest, core, candidates):
    refs = EntityLabels(db)
    lobby = []
    for seat, player in roster.items():
        row = latest.get(seat, {})
        holdings = Counter()
        for unit in row.get('units', ()):
            if unit['name'] in core:
                holdings[unit['name']] += COPIES_PER_STAR.get(unit['star'], 1)
        inference = row.get('inference') or {}
        lobby.append(f'S{seat}|{_text(player.hp)}|cand={int(seat in candidates) if candidates else "?"}'
                     f'|seen={_text(row.get("round"))}|lock={_text(inference.get("lock"))}'
                     f'|held={_names(f"{refs.hero(name)}x{copies}" for name, copies in sorted(holdings.items())) if row else "?"}')
    return '\n'.join(filter(None, [f'[META] {db.season_id} patch={_text(db.game_version)} {scope.stage} {scope.phase}',
                      f'[ME] lv={_text(state.level)} hp={_text(state.hp)} core={_names(refs.hero(name) for name in core)}',
                      '[LOBBY] seat|hp|candidate|last_seen', *lobby, refs.block()]))


def lobby_payload(db, scope, shots, previous):
    refs = EntityLabels(db)
    lines = [f'[META] {scope.stage} {scope.phase}', '[SCOUT_BATCH]',
                      *(f'S{seat}|fresh=1|lv={_text(shot.level)}|'
                        f'traits={_names(f"{refs.trait(trait.name)}={_text(trait.count)}" for trait in shot.traits)}|'
                        f'board={refs.units(shot.board)}|bench={refs.units(shot.bench)}'
                        for seat, shot in shots.items()),
                      *(f'S{seat}|fresh=0|seen={row["round"]}|route={row["route"]}'
                        for seat, row in previous.items() if seat not in shots)]
    return '\n'.join(filter(None, (*lines, refs.block())))


def live_payload(db, scope, state, advice, observed, risk, deny=(), abandoned=(), lobby=(), options=()):
    refs = EntityLabels(db)
    vital = observed.vital
    hp = _text(vital.hp) + ('~' if vital.is_estimated else '')
    econ = advice.econ
    locked = advice.selection.get('lock_id') or (advice.target.comp.id if advice.target and advice.locked else None)
    lines = [f'[LIVE_STATE] {scope.stage} {scope.phase} risk={risk}',
             f'[ME] lv={_text(state.level)} xp={state.xp or "?"} hp={hp} '
             f'loss={vital.damage_range or "?"} lives={_text(vital.typical_lives_left)} '
             f'gold={_text(state.gold)} streak={_text(observed.streak)} alive={_text(vital.alive)}',
             f'board={refs.units(state.board) if state.board or not state.units_stale else "?"} '
             f'bench={refs.units(state.bench) if state.bench or not state.units_stale else "?"} '
             f'units_stale={int(state.units_stale)}',
             'traits=' + _names(f'{refs.trait(trait.name)}={_text(trait.count)}' for trait in state.traits),
             'idle_items=' + _names(refs.item(item) for item in state.item_bench),
             'shop=' + (_names(sorted(refs.hero(slot.name) for slot in state.shop if confirmed_shop_slot(slot)))
                        if state.shop_open else '?'),
             'augments=' + _names(refs.augment(name) for name in advice.augments_taken),
             f'[CONSTRAINTS] lock={_text(locked)} watch={_names(advice.selection.get("watch_ids", ()))} '
             f'deny={_names(refs.hero(id) for id in sorted(deny))} abandoned={_names(refs.hero(id) for id in sorted(abandoned))}',
             f'[LOCAL] {advice.headline}']
    if econ and econ.reason and econ.reason not in advice.headline:
        lines.append(econ.reason)
    if econ and econ.keep_gold:
        lines.append(f'stop_gold={econ.keep_gold}')
    if plan := advice.round_plan:
        if plan.unlock:
            lines.append(f'[UNLOCK] {plan.unlock}')
        if plan.stop_targets:
            lines.append('stop_units=' + _names(refs.hero(name) for name in plan.stop_targets))
        for route in plan.routes:
            lines.append(f'{route.label}|gold={_text(route.cost)}|{route.reason}')
        if plan.position:
            lines.append(plan.position)
        lines.extend(plan.notes[:2])
    for option_id, name, score, _ in options:
        lines.append(f'{option_id}|{name}|score={score:.2f}')
    if advice.augments:
        lines.extend(f'{refs.augment(option.name)}|{option.desc[:72]}' for option in advice.augments[:3])
    if state.carousel_targets:
        lines.append('carousel=' + _names(f'{refs.hero(choice.hero_id)}[{refs.item(choice.item_id)}]'
                                          for choice in state.carousel_targets))
        lines.extend(f'{choice["priority"]}|{refs.hero(choice["hero_id"])}|{choice["reason"]}'
                     for choice in advice.carousel)
    if advice.comps:
        lines.append('comp_candidates=' + _names(f'{match.comp.id}:{match.fit:.2f}' for match in advice.comps[:3]))
    if lobby:
        lines.append('[LOBBY] seat|hp|last_seen|board|route|lock')
        for seat, hp, row in lobby:
            inference = row.get('inference') or {}
            units = ','.join(f'{refs.hero(unit["name"])}*{unit["star"]}' for unit in row.get('units', ())
                             if unit['zone'] == 'board')
            lines.append(f'S{seat}|{hp}|{row.get("round") or "?"}|{units or "?"}|'
                         f'{inference.get("route") or "?"}|{inference.get("lock") or "?"}')
    return '\n'.join(filter(None, (*lines, refs.block())))
