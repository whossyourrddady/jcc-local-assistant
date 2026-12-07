"""PC棋盘和备战席的连续观察。读取链路只保留当前外观特征。"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from jccbrain.vision.eye.image import Region
from jccbrain.vision.eye.unit_panel import bind_selection
from jccbrain.vision.eye.units import Bar, star_of, unit_crop

BOARD = Region(.20, .113, .60, .494)
BENCH = Region(.207, .607, .57, .096)
BENCH_LEFT, BENCH_STEP = .253, .0615


def exclusive_traits(db):
    owners = defaultdict(set)
    for unit in db.heroes.values():
        for name in unit.traits:
            owners[name].add(unit.name)
    emblems = {item.trait_id for item in db.items.values() if item.trait_id}
    pool = {unit.name for unit in db.pool_heroes()}
    return {trait.name: next(iter(owners[trait.name])) for trait in db.traits.values()
            if trait.unique and trait.breakpoints == (1,) and trait.id not in emblems
            and len(owners[trait.name]) == 1 and owners[trait.name] <= pool}


def _pc_green(image, minimum=147):
    b, g, r = (image[..., channel].astype(np.int16) for channel in range(3))
    return (g >= minimum) & (g - r >= 15) & (g - b >= 21)


def _avatar_level(image, left, center):
    tag = image[center - 5:center + 6, left - 14:left - 2].astype(np.int16)
    b, g, r = tag.transpose(2, 0, 1)
    # The player's avatar bar has a blue level badge. Chess pieces have a star tab.
    return ((b > g + 8) & (b > r + 15) & (b < 150)).mean() >= .40


def pc_bars(image, region):
    height, width = image.shape[:2]
    x0, y0, x1, y1 = region.px(image)
    # Include the outline and left-hand tab even for bars close to a region boundary.
    scale = width / 1280
    pad = round(16 * scale)
    origin_x, origin_y = max(0, x0 - pad), max(0, y0 - pad)
    view = image[origin_y:y1 + pad, origin_x:x1 + pad]
    if width != 1280:
        view = cv2.resize(view, (round(view.shape[1] / scale), round(view.shape[0] / scale)),
                          interpolation=cv2.INTER_AREA)
    light = view.max(axis=2)
    bars = []
    # The lit core remains separate when the lower green rows merge with a green arena.
    for minimum, kernel, recovery in ((188, 5, True), (147, 3, False)):
        ink = _pc_green(view, minimum).astype(np.uint8)
        connected = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, kernel), np.uint8))
        _, _, parts, _ = cv2.connectedComponentsWithStats(connected)
        for left, top, length, thick, area in parts[1:]:
            if not (18 <= length <= 64 and 2 <= thick <= 8 and area >= .55 * length * thick):
                continue
            end_x, end_y = left + length, top + thick
            x = origin_x + round(left * scale)
            y = origin_y + round(top * scale)
            right = origin_x + round(end_x * scale) - 1
            bottom = origin_y + round(end_y * scale) - 1
            cx, cy = (x + right) / 2, (y + bottom) / 2
            if not (x0 <= cx < x1 and y0 <= cy < y1):
                continue
            if ink[top:end_y, left:end_x].mean() < .56:
                continue
            if recovery:
                bottom_edge = (light[end_y:end_y + 4, left:end_x] < 111).mean(axis=1).max()
                valid = 38 <= length <= 46 and thick <= 5 and bottom_edge >= .82
            else:
                upper = (light[top - 2:top, left:end_x] < 111).mean()
                lower = (light[end_y:end_y + 2, left:end_x] < 107).mean()
                valid = (39 <= length <= 44 and thick <= 4 and max(upper, lower) >= .42
                         or upper >= .34 and lower >= .68)
            if not valid or _avatar_level(view, left, (top + end_y) // 2):
                continue
            if any(abs(cx / width - bar.cx) <= .006 and abs(cy / height - bar.cy) <= .008 for bar in bars):
                continue
            bars.append(Bar(x, right, y, bottom, cx / width, cy / height))
    return bars


def _position_match(first, second):
    return abs(first.x - second.x) < .021 and abs(first.y - second.y) < .025


@dataclass
class Sight:
    bar: Bar
    slot: int | None
    rank: int | None
    features: np.ndarray | None
    items: list
    name: str | None = None
    source: str | None = None

    @property
    def x(self):
        return self.bar.cx

    @property
    def y(self):
        return self.bar.cy

    @property
    def zone(self):
        return 'board' if self.slot is None else 'bench'

    def row(self, index):
        return {'name': self.name or f'?{index}', 'star': self.rank or 1,
                'x': self.x, 'y': self.y, 'items': self.items,
                **({'slot': self.slot} if self.slot is not None else {})}


def _similarity(first, second):
    if first.features is None or second.features is None:
        return -1.
    return float(first.features @ second.features)


@dataclass
class Observation:
    stage: str
    board: list[Sight]
    bench: list[Sight]
    shop: tuple
    gold: int | None
    exact_slots: tuple[bool, ...]
    traits: frozenset[str]
    count: int | None
    at: float = field(default_factory=perf_counter)


class BoardReader:
    def __init__(self, embedder, references, items, champion_traits):
        self.embedder = embedder
        self.references = references
        self.items = items
        self.champion_traits = {name: frozenset(traits) for name, traits in champion_traits.items()}
        self.previous: Observation | None = None
        self.history: deque[Observation] = deque(maxlen=5)
        self.bench_anchors: dict[int, Sight] = {}
        self.panel_name = None
        self.panel_unit = None
        self.consumed_purchase = None
        self.labels = []

    def clear(self):
        self.previous = None
        self.history.clear()
        self.bench_anchors.clear()
        self.panel_name = self.panel_unit = None
        self.consumed_purchase = None
        self.labels = []
        self.references.clear_session()

    def _units(self, image, region, bench=False):
        units = {}
        for bar in pc_bars(image, region):
            slot = None
            if bench:
                slot = round((bar.cx - BENCH_LEFT) / BENCH_STEP)
                if not 0 <= slot < 9 or abs(bar.cx - BENCH_LEFT - slot * BENCH_STEP) > .025:
                    continue
            if bench and slot in units and units[slot].bar.width >= bar.width:
                continue
            patch = unit_crop(image, bar, gap=round(6 * image.shape[1] / 1280))
            features = self.embedder.extract(patch) if patch is not None and self.embedder else None
            name = self.references.match(features) if features is not None else None
            sight = Sight(bar, slot, star_of(image, bar), features, self.items.on_unit(image, bar, pc=True),
                          name, 'reference' if name else None)
            units[slot if bench else (bar.cx, bar.cy)] = sight
        return sorted(units.values(), key=(lambda u: u.slot) if bench else (lambda u: (u.y, u.x)))

    def _align(self, previous, observed):
        pairs = sorted([(-_similarity(old, new), i, j)
                        for i, old in enumerate(previous) for j, new in enumerate(observed)
                        if old.slot == new.slot and _position_match(old, new)])
        used_previous, used_observed = set(), set()
        for distance, i, j in pairs:
            if i in used_previous or j in used_observed or distance > -.73:
                continue
            old, new = previous[i], observed[j]
            used_previous.add(i)
            used_observed.add(j)
            if old.name and not new.name and distance <= -.78:
                new.name, new.source = old.name, old.source
        return ([u for i, u in enumerate(previous) if i not in used_previous],
                [u for j, u in enumerate(observed) if j not in used_observed])

    def _observe_shop(self, previous, current):
        if (previous.stage != current.stage or previous.gold is None or current.gold is None
                or not previous.shop or not current.shop or current.at-previous.at > 2.2):
            return
        before = {unit.slot for unit in previous.bench}
        after = {unit.slot for unit in current.bench}
        added = after - before
        changes = tuple(i for i, (old, new) in enumerate(zip(previous.shop, current.shop)) if old != new)
        if not changes or len(changes) != len(added) or not before <= after or sum(bool(row) for row in current.shop) < 2:
            return
        if any(not previous.shop[i] or current.shop[i] or not previous.exact_slots[i] for i in changes):
            return
        cards = {previous.shop[i] for i in changes}
        # Several copies of the same card can arrive between frames without ambiguity.
        if len(cards) != 1:
            return
        name, price = cards.pop()
        purchase = previous.stage, previous.shop, previous.gold, changes
        if purchase == self.consumed_purchase:
            return
        newcomers = [unit for unit in current.bench if unit.slot in added]
        if (previous.gold-current.gold != price * len(changes)
                or any(unit.features is None or (unit.name and unit.name != name and unit.source != 'reference')
                       for unit in newcomers)):
            return
        self.consumed_purchase = purchase
        slots = {'shop_slot': changes[0]} if len(changes) == 1 else {'shop_slots': changes}
        for unit in newcomers:
            self._confirm(unit, name, 'purchase', price=price, previous_gold=previous.gold, **slots)
        return True

    def _transfer(self, departed, arrived):
        if len(departed) != 1 or len(arrived) != 1:
            return
        before, after = departed[0], arrived[0]
        similarity = _similarity(before, after)
        if before.name and after.name in (None, before.name) and similarity >= .86:
            if before.slot is not None and before.slot != after.slot:
                self.bench_anchors.pop(before.slot, None)
            self._confirm(after, before.name, 'movement', from_zone=before.zone, similarity=round(similarity, 4))

    def _confirm(self, unit, name, source, **evidence):
        unit.name, unit.source = name, source
        if unit.features is not None:
            self.references.observe(name, unit.features, source)
        self.labels.append({'name': name, 'source': source, 'zone': unit.zone,
                            'slot': unit.slot, 'x': round(unit.x, 4), 'y': round(unit.y, 4), **evidence})

    def _confirm_traits(self, unit, traits):
        if unit.name or len(traits) < 2:
            return
        candidates = [name for name, known in self.champion_traits.items() if traits <= known]
        if len(candidates) == 1:
            self._confirm(unit, candidates[0], 'traits', traits=sorted(traits))

    def _reidentify_bench(self, bench):
        for unit in bench:
            previous = self.bench_anchors.get(unit.slot)
            if unit.name is None and previous is not None and _similarity(previous, unit) >= .94:
                unit.name, unit.source = previous.name, previous.source

    def _observe_panel(self, image, units, name, cursor):
        previous = self.panel_name
        self.panel_name = name
        if name is None:
            self.panel_unit = None
            return
        selected, _, _ = bind_selection(image, units)
        if selected:
            if selected.name != name:
                self._confirm(selected, name, 'panel')
            self.panel_unit = None
            return
        if name != previous:
            self.panel_unit = None
            if cursor is not None:
                width, height = image.shape[1], image.shape[0]
                x, y = cursor[0] * width, cursor[1] * height
                under_cursor = [unit for unit in units if abs(x-unit.x*width) <= .64*unit.bar.width
                                and unit.bar.max_y <= y <= unit.bar.max_y+1.42*unit.bar.width]
                if len(under_cursor) == 1:
                    self.panel_unit = under_cursor[0]
        elif self.panel_unit is not None:
            stable = [unit for unit in units if unit.slot == self.panel_unit.slot
                      and _position_match(unit, self.panel_unit) and _similarity(unit, self.panel_unit) >= .88]
            if len(stable) == 1:
                self._confirm(stable[0], name, 'panel_cursor')
            self.panel_unit = None

    def read(self, image, stage, shop, gold, shop_visible, traits, count, selected_name=None, confirmed=(), cursor=None):
        self.labels = []
        units = Observation(stage, self._units(image, BOARD), self._units(image, BENCH, bench=True),
                            tuple((row['name'], row['cost']) if row else None for row in shop) if shop_visible else (),
                            gold, tuple(bool(row and row['_identity_exact']) for row in shop),
                            frozenset(row['name'] for row in traits), count)
        self._reidentify_bench(units.bench)
        self._observe_panel(image, units.board + units.bench, selected_name, cursor)
        if (previous := self.previous) is not None:
            gone_board, new_board = self._align(previous.board, units.board)
            gone_bench, new_bench = self._align(previous.bench, units.bench)
            if previous.stage == units.stage:
                self._transfer(gone_bench, new_board)
                self._transfer(gone_board, new_bench)
                purchase = False
                for baseline in reversed(self.history):
                    if self._observe_shop(baseline, units):
                        purchase = True
                        break
                if not purchase and not gone_board and not new_board:
                    self._transfer(gone_bench, new_bench)
                if not gone_bench and not new_bench:
                    self._transfer(gone_board, new_board)
                if units.count == previous.count == 1 and len(units.board) == 1 and previous.traits == units.traits:
                    self._confirm_traits(units.board[0], units.traits)
                if (previous.count is not None and units.count == previous.count + 1
                        and not gone_board and len(new_board) == 1 and previous.traits <= units.traits):
                    self._confirm_traits(new_board[0], units.traits - previous.traits)
        if units.count == len(units.board):
            unknown = [unit for unit in units.board if not unit.name]
            missing = set(confirmed) - {unit.name for unit in units.board if unit.name}
            if len(unknown) == len(missing) == 1:
                self._confirm(unknown[0], missing.pop(), 'trait_position')
        for unit in units.bench:
            if unit.name and unit.source != 'reference':
                self.bench_anchors[unit.slot] = unit
        self.previous = units
        self.history.append(units)
        zones = {'board': units.board, 'bench': units.bench}
        return (
            {zone: [unit.row(index) for index, unit in enumerate(values, 1)] for zone, values in zones.items()},
            {zone: [unit.features.tolist() if unit.features is not None else None for unit in values]
             for zone, values in zones.items()},
        )
