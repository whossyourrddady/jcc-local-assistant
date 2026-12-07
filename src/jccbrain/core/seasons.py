"""DataJ 支持的赛季与本地游戏编号。旧编号仍用于识别历史快照。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Season:
    id: str                         # 官方 id，如 "18_S19"
    name: str                       # 如「自然之力」
    mode: str                       # 官方 mode，如 "18"
    season: str                     # 官方 season，如 "S19"
    dataj_set: int | None = None    # dataj.cc 的 setId，没有对应时为 None
    rules_set: str | None = None    # data/rules/<官方赛季id>.json（文件名不含 .json）

    @property
    def label(self) -> str:
        return self.name


MUSIC_SEASON_ID = "Mode19_S20"

# 旧快照的赛季顺序
SEASONS: tuple[Season, ...] = (
    Season("Mode11_S100030", "画之灵", "11", "S100030"),
    Season("Mode16_S100024", "英雄联盟传奇·恭喜发财", "16", "S100024"),
    Season("18_S19", "自然之力", "18", "S19", dataj_set=18, rules_set="18_S19"),
    Season("16_S19", "英雄联盟传奇", "16", "S19", dataj_set=16),
    Season("1_S1", "时空裂痕", "1", "S1"),
)

DEFAULT_SEASON_ID = "18_S19"

# 赛季与 DataJ setId、版本规则表的对应关系
_EXTRA = {s.id: s for s in SEASONS}
_EXTRA[MUSIC_SEASON_ID] = Season(MUSIC_SEASON_ID, "棱彩音乐盛典", "19", "S20", dataj_set=19, rules_set=MUSIC_SEASON_ID)
DATAJ_SEASONS = (_EXTRA[MUSIC_SEASON_ID], _EXTRA['18_S19'], _EXTRA['16_S19'])

# 旧版数据库/设置用 dataj setId 区分赛季，迁移时换成官方 id；没有对应的（如 dataj 的「星神」，官网已下架）丢弃
LEGACY_SET_IDS = {18: "18_S19", 16: "16_S19"}


def make_season(season_id: str, name: str, mode: str, season_code: str) -> Season:
    """官网列表里的一条 → Season，补上已知的 dataj / 规则表对应。"""
    known = _EXTRA.get(season_id)
    return Season(season_id, name, mode, season_code,
                  known.dataj_set if known else None, known.rules_set if known else None)


def season(season_id: str, catalog: tuple[Season, ...] | list[Season] = SEASONS) -> Season:
    """按 id 找赛季；不认识的 id 也能用（名称就是 id，mode/season 从 id 拆出）。"""
    hit = next((s for s in catalog if s.id == season_id), None) or _EXTRA.get(season_id)
    if hit:
        return hit
    mode, _, code = season_id.removeprefix("Mode").partition("_")
    return Season(season_id, season_id, mode, code)
