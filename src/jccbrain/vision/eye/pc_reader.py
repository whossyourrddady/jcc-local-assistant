"""Local optical recognition of the Windows client's visible game HUD."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

from jccbrain.core.models import Phase, Player
from jccbrain.vision.eye.digits import read_digits
from jccbrain.vision.eye.image import crop, load_regions
from jccbrain.vision.eye.items import ItemCatalog, ItemReader
from jccbrain.vision.eye.player_panel import detect_candidate_slots, player_rows
from jccbrain.vision.eye.pc_units import BENCH, BOARD, BoardReader, exclusive_traits, pc_bars
from jccbrain.vision.eye.pc_view import viewed_player
from jccbrain.vision.eye.rapid import RapidOCR
from jccbrain.vision.eye.roi_diff import RegionDiff
from jccbrain.vision.eye.text import Dictionary, ints, norm_digits
from jccbrain.vision.eye.unit_embedder import UnitEmbedder, UnitReferences, available_model
from jccbrain.vision.eye.unit_panel import presence as panel_presence

if TYPE_CHECKING:
    import numpy as np

PROFILE = Path(__file__).with_name('profiles') / 'pc_16_9.json'
AUGMENT_ROUNDS = {'2-1', '3-2', '4-2'}
COMBAT_BANNER = ('战斗', '对手', '对阵')
PASSIVE_SCOUT_INTERVAL = 1.5
ROUND = re.compile(r'([1-9])\s*[-－—–·]?\s*([1-7])')
LEVEL = re.compile(r'(?:[Ll1][vV]\.?\s*)?(\d{1,2})\s*级?')
NUMBER = re.compile(r'\d{1,3}')
FRACTION = re.compile(r'(\d{1,3})\s*/\s*(\d{1,3})')


def _match(lines, pattern):
    for line in sorted(lines, key=lambda line: line.conf, reverse=True):
        result = pattern.fullmatch(norm_digits(line.text).strip())
        if result and line.conf >= .72:
            return result
    return None


def _number(lines, maximum):
    match = _match(lines, NUMBER)
    return int(match[0]) if match and int(match[0]) <= maximum else None


def _pair(lines, maximum):
    match = _match(lines, FRACTION)
    if match:
        current, limit = map(int, match.groups())
        if current <= limit <= maximum and limit:
            return [current, limit]
    return None


class PcReader:
    def __init__(self, db, profile: Path = PROFILE):
        self.db = db
        self.regions = load_regions(str(profile))
        self.dictionary = Dictionary.from_db(db)
        self.equipment_catalog = {'season': db.season_id, 'patch': db.game_version}
        self.ocr = RapidOCR(fallback=False, ort_threads=1, detection_workers=1)
        self.items = ItemReader(ItemCatalog.from_db(db))
        self.diff = RegionDiff()
        self.lines = {}
        self.items_seen = []
        self.references = UnitReferences(db.season_id)
        model = available_model()
        self.board_reader = BoardReader(UnitEmbedder(model) if model else None, self.references,
                                        self.items, self.dictionary.champion_traits)
        self.exclusive_traits = exclusive_traits(db)
        self._seen_traits: set[str] = set()
        self._known_players: set[str] = set()
        self._passive_reads: dict[str, float] = {}
        self.units_seen = {'board': [], 'bench': []}
        self.samples = {'board': [], 'bench': []}
        self._stage = None
        self._last_stage = None
        self._phase = Phase.UNKNOWN

    def close(self):
        self.ocr.pool.shutdown()

    def _scan(self, image, names):
        requested = []
        for name in names:
            region = self.regions[name]
            for slot in range(region.cols):
                key = f'{name}/{slot}'
                patch = crop(image, region.cell(slot, 0))
                if patch is not None and self.diff.changed(key, patch):
                    requested.append((key, name, patch))
        if requested:
            result = self.ocr.recognize_batch([patch for _, _, patch in requested],
                                              groups=[name for _, name, _ in requested])
            self.lines.update((entry[0], values) for entry, values in zip(requested, result))
        return len(requested)

    def _lines(self, name, slot=0):
        return self.lines.get(f'{name}/{slot}', ())

    def _digit(self, image, name, maximum):
        lines = self._lines(name)
        value = _number(lines, maximum)
        if value is not None or lines:
            return value
        patch = crop(image, self.regions[name])
        digits = read_digits(patch, image.shape[0]) if patch is not None else ''
        return int(digits) if digits.isascii() and digits.isdigit() and int(digits) <= maximum else None

    def _shop(self):
        slots = []
        for index in range(5):
            slot = None
            lines = sorted(self._lines('shop', index), key=lambda line: (line.y, line.conf), reverse=True)
            for line in lines:
                if line.conf < .72:
                    continue
                match = self.dictionary.match_champion(line.text)
                if match and match[2]:
                    name, tier, _ = match
                    hero = self.db.hero(name)
                    price = hero.cost if hero else tier
                    slot = {'name': name, 'cost': price, 'traits': self.dictionary.champion_traits[name],
                            'confidence': float(line.conf) if line.text.strip() == name else None,
                            '_identity_exact': line.conf >= .82 and line.text.strip() == name}
                    break
            slots.append(slot)
        return slots

    def _shop_odds(self):
        lines = sorted(self._lines('odds'), key=lambda line: line.x)
        odds = [n for line in lines if line.conf >= .73 for n in ints(line.text)]
        return odds if len(odds) == 5 and sum(odds) == 100 else None

    def _augments(self):
        options = []
        for index in range(3):
            lines = [line for line in self._lines('augment_cards', index) if line.conf >= .75]
            refresh = next((int(match[1]) == 1 for line in lines if
                            (match := re.fullmatch(r'(?:刷新|重掷)(?:次数)?\s*[:：×x]?\s*([01])\s*次?', line.text.strip()))), None)
            for line in sorted(lines, key=lambda row: row.y):
                name = self.dictionary.match_augment(line.text)
                if name in self.dictionary.augments:
                    official = self.db.augments_by_name.get(name)
                    options.append({'slot': index, 'name': name, 'desc': official.description if official else '',
                                    'refresh': refresh})
                    break
        return options

    def _traits(self):
        traits = []
        lines = self._lines('traits')
        for line in lines:
            label = line.text.strip()
            if label not in self.dictionary.traits or line.conf < .77:
                continue
            count = next((int(other.text) for other in lines
                          if other.text.isdigit() and 1 <= int(other.text) <= 12
                          and abs(other.y + other.h - line.y - line.h) < .019 and other.x < line.x), None)
            traits.append({'name': label, 'count': count, 'active': count is not None})
        return traits

    def _screen_phase(self, stage, banner, shop_visible, selection_open):
        if selection_open:
            return Phase.AUGMENT
        if '选秀' in banner or '选择英雄' in banner:
            return Phase.CAROUSEL
        if any(word in banner for word in COMBAT_BANNER):
            return Phase.COMBAT
        if '野怪' in banner:
            return Phase.PVE
        if '备战' in banner or '准备' in banner:
            return Phase.PLANNING
        if stage == self._stage and self._phase in (Phase.COMBAT, Phase.CAROUSEL, Phase.PVE):
            return self._phase
        return Phase.PLANNING if shop_visible else Phase.UNKNOWN

    def _selected_name(self, image):
        if panel_presence(image) < .25:
            return None
        self._scan(image, ('unit_panel',))
        lines = self._lines('unit_panel')
        fields = {line.text.strip() for line in lines if line.conf >= .82}
        traits = {line.text.strip() for line in lines if line.conf >= .73}
        names = [name for name in fields if name in self.dictionary.champions
                 and (expected := self.dictionary.champion_traits[name])
                 and len(traits.intersection(expected)) >= min(2, len(expected))]
        return names[0] if len(names) == 1 else None

    def scout_observation(self, image):
        self._scan(image, ('traits', 'level'))
        level = _match(self._lines('level'), LEVEL)
        return {'level': int(level[1]) if level and 1 <= int(level[1]) <= 11 else None,
                'traits': self._traits(),
                'board': [unit.row(index) for index, unit in enumerate(self.board_reader._units(image, BOARD))],
                'bench': [unit.row(index) for index, unit in enumerate(self.board_reader._units(image, BENCH, bench=True))]}

    def _spectate_frame(self, image: np.ndarray, stage: str, player: Player, now: float) -> dict[str, Any]:
        result = {'stage': stage, 'phase': Phase.SPECTATE.value, '_scene': Phase.SPECTATE.value,
                  'viewing': {'name': player.name}, 'units_stale': True, 'players_stale': True}
        if (player.name and now - self._passive_reads.get(player.name, -float('inf')) >= PASSIVE_SCOUT_INTERVAL
                and pc_bars(image, BOARD)):
            observation = self.scout_observation(image)
            if any(not unit['name'].startswith('?') for zone in ('board', 'bench') for unit in observation[zone]):
                self._passive_reads[player.name] = now
                result['_spectate_scout'] = {'name': player.name, 'round': stage, **observation}
        return result

    def _carousel_targets(self, image):
        choices = []
        arena = self.regions['arena']
        for unit in self.board_reader._units(image, arena):
            hero = self.db.hero(unit.name) if unit.source == 'reference' else None
            if hero and len(unit.items) == 1 and (item_id := unit.items[0].get('id')) in self.db.items:
                choices.append({'hero_id': hero.id, 'item_id': item_id})
        return choices

    def read(self, image: np.ndarray, *, cursor: tuple[float, float] | None = None) -> dict[str, Any]:
        started = perf_counter()
        regions = self._scan(image, ('stage', 'timer', 'level', 'banner', 'shop_buttons'))
        stage_match = _match(self._lines('stage'), ROUND)
        stage = '-'.join(stage_match.groups()) if stage_match else None
        level_match = _match(self._lines('level'), LEVEL)
        level = int(level_match[1]) if level_match and 1 <= int(level_match[1]) <= 11 else None
        banner = ' '.join(line.text for line in self._lines('banner') if line.conf >= .70)
        buttons = ' '.join(line.text for line in self._lines('shop_buttons') if line.conf >= .70)
        shop_visible = '购买经验' in buttons or '刷新' in buttons
        augment_open = ('强化符文' in banner or '选择一个' in banner) and '已选' not in banner
        round_banner = any(word in banner for word in ('选秀', '选择英雄', '野怪', '备战', '准备阶段', *COMBAT_BANNER))
        options = []
        if augment_open or stage in AUGMENT_ROUNDS:
            regions += self._scan(image, ('augment_cards',))
            options = self._augments()
        if not stage or not (level is not None or shop_visible or augment_open or round_banner or len(options) >= 2):
            self._stage, self._phase = None, Phase.UNKNOWN
            self._seen_traits.clear()
            self.units_seen = {'board': [], 'bench': []}
            self.samples = {'board': [], 'bench': []}
            return {'phase': 'unknown', '_scene': 'lobby', '_ocr_regions': regions,
                    '_ocr_ms': round((perf_counter() - started) * 1000, 1)}

        chosen_match = re.search(r'(?:已选择|已选定|已选中)\s*[:：]?\s*(.+)$', banner)
        chosen_augment = chosen_match[1].strip() if chosen_match else None
        phase = self._screen_phase(stage, banner, shop_visible or level is not None,
                                   '已选' not in banner and (augment_open or len(options) >= 2))
        if self._last_stage and stage[0] == '1' and self._last_stage[0] > '1':
            self.board_reader.clear()
            self._known_players.clear()
            self.items.reset()
            self.items_seen = []
            self.diff.clear()
        if stage != self._last_stage:
            self._passive_reads.clear()
        self._last_stage = stage
        if phase == Phase.CAROUSEL:
            self._stage, self._phase = stage, phase
            return {'stage': stage, 'phase': phase.value, '_scene': phase.value,
                    'carousel_targets': self._carousel_targets(image), 'units_stale': True, 'players_stale': True,
                    '_equipment_catalog': self.equipment_catalog,
                    '_ocr_regions': regions, '_ocr_ms': round((perf_counter() - started) * 1000, 1)}
        regions += self._scan(image, ('gold', 'xp', 'odds', 'shop', 'traits', 'board_count', 'players') if phase == Phase.PLANNING
                              else ('gold', 'xp', 'odds', 'shop', 'players') if phase == Phase.AUGMENT
                              else ('gold', 'xp', 'odds', 'shop'))
        _, player_lines = player_rows([line for line in self._lines('players') if line.conf >= .78])
        region = self.regions['players']
        players = [{**player, 'y': region.y + y * region.h} for player, y in player_lines]
        scoreboard = [Player(row.get('name'), row['hp'], bool(row.get('self')), y=row['y']) for row in players]
        if phase in (Phase.PLANNING, Phase.AUGMENT) and players:
            viewed = viewed_player(image, scoreboard)
            if viewed and not viewed.is_self:
                return self._spectate_frame(image, stage, viewed, started)
        slots = self._shop()
        self._stage, self._phase = stage, phase
        equipment_layout = self.regions['equipment']
        equipment_region = crop(image, equipment_layout)
        if equipment_region is not None and self.diff.changed('equipment', equipment_region, (20, 160), color=True):
            self.items.reset()
            self.items_seen = self.items.bench(image, equipment_layout)
        gold = self._digit(image, 'gold', 199)
        board_count = _pair(self._lines('board_count'), 15) if phase == Phase.PLANNING else None
        traits = self._traits()
        present = {row['name'] for row in traits if row['name'] in self.exclusive_traits}
        confirmed = [{'name': self.exclusive_traits[trait], 'trait': trait}
                     for trait in sorted(present & self._seen_traits)] if phase == Phase.PLANNING else []
        self._seen_traits = present if phase == Phase.PLANNING else set()
        selected = self._selected_name(image) if phase in (Phase.PLANNING, Phase.COMBAT) else None
        if phase == Phase.PLANNING:
            self.units_seen, self.samples = self.board_reader.read(
                image, stage, slots, gold, shop_visible or any(slots), traits,
                board_count[0] if board_count else None, selected,
                {unit['name'] for unit in confirmed}, cursor if selected else None)
        own = [player['hp'] for player in players if player.get('self')]
        health_visible = phase in (Phase.PLANNING, Phase.AUGMENT) and 2 <= len(players) <= 8 and len(own) == 1
        evidence = {}
        if phase == Phase.PLANNING and health_visible:
            counts = Counter(player.name for player in scoreboard if player.name)
            self._known_players = {player.name for player in scoreboard if player.name and counts[player.name] == 1
                                   and not player.is_self and player.hp > 0}
            candidates = detect_candidate_slots(image, region, scoreboard)
            if candidates is not None:
                evidence['verified_candidate_slots'] = candidates
        elif phase == Phase.COMBAT:
            names = {name for name in self._known_players
                     if any(line.conf >= .78 and name in line.text for line in self._lines('banner'))}
            if len(names) == 1:
                evidence['opponent'] = {'name': next(iter(names))}
        units = self.units_seen['board'] + self.units_seen['bench']
        units_stale = phase != Phase.PLANNING or not (board_count and board_count[0] == len(self.units_seen['board'])
                                                      and all(not unit['name'].startswith('?') for unit in units))
        return {'stage': stage, 'phase': phase.value, '_scene': phase.value, 'level': level,
                '_equipment_catalog': self.equipment_catalog,
                'timer': self._digit(image, 'timer', 99), 'gold': gold,
                'xp': _pair(self._lines('xp'), 120), 'board_count': board_count,
                'odds': self._shop_odds() if shop_visible or any(slots) else None,
                'players': players if health_visible else [], 'hp': own[0] if health_visible else None,
                'players_stale': not health_visible,
                'shop': {'open': shop_visible or any(slots), 'slots': slots}, 'traits': traits,
                'augments': options if phase == Phase.AUGMENT else [],
                'augments_taken': [chosen_augment] if chosen_augment in self.dictionary.augments else [],
                'item_bench': self.items_seen,
                **evidence,
                **self.units_seen, '_unit_samples': self.samples, 'units_stale': units_stale,
                'board_presence': confirmed, 'inspecting_unit': selected,
                '_unit_identity_events': self.board_reader.labels if phase == Phase.PLANNING else [],
                '_ocr_regions': regions, '_ocr_ms': round((perf_counter() - started) * 1000, 1)}
