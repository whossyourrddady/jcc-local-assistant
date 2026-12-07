"""将本地历史快照转换为资料表。"""
from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)

# 旧快照的来源标识只用于存档校验。
GAMEDATA_BASE = "https://game.gtimg.cn/images/lol/act/jkzlk/js"
VERSION_INDEX = f"{GAMEDATA_BASE}/config/versiondataconfig.js"
BASIC_CONFIG = "https://jcc.qq.com/data-js/basicConfig.js"
LINEUP_TAGS_URL = "https://game.gtimg.cn/images/lol/act/jkzlkauto/json/tagJson/tag.json"
INGAME_HOME = "https://jcc.qq.com/ingame/"
INGAME_STAT_URL = "https://mlol.qt.qq.com/go/jgame/lineup_stat"
FILES = {"herourl": "chess", "traiturl": "trait", "equipurl": "equip", "hexurl": "hex",
         "adventureurl": "adventure", "galaxyurl": "galaxy", "missionurl": "mission"}
INGAME_SEASONS = {"18_S19": "19"}
LINEUP_TAGS = {"1": "新手推荐", "2": "高手进阶", "3": "趣味娱乐"}


class OfficialError(RuntimeError):
    pass


def normalize_lineup(ln: dict) -> dict:
    """统一官网、微社区记录的详情和作者格式，不修改原始记录。"""
    out = dict(ln)
    if isinstance(out.get("detail"), dict):
        out["detail"] = json.dumps(out["detail"], ensure_ascii=False)
    author = out.get("lineupauthor_data")
    if isinstance(author, str):
        try:
            author = json.loads(author)
        except ValueError:
            author = None
    out["lineupauthor_data"] = author if isinstance(author, dict) else None
    return out


def merge_lineups(web: list[dict], ingame: list[dict]) -> list[dict]:
    """官网内容优先，按 id 合并官方渠道，保留两个渠道各自的排序。"""
    web = [normalize_lineup(ln) for ln in web]
    ingame = [normalize_lineup(ln) for ln in ingame]
    web_ids = {str(ln["id"]) for ln in web}
    ingame_by_id = {str(ln["id"]): ln for ln in ingame}
    out = web + [ln for ln in ingame if str(ln["id"]) not in web_ids]
    for ln in out:
        gid = str(ln["id"])
        ln["_channels"] = (["web"] if gid in web_ids else []) + (["ingame"] if gid in ingame_by_id else [])
        try:
            ln["_ingame_sort"] = int(ingame_by_id[gid].get("sortID"))
        except (KeyError, TypeError, ValueError, OverflowError):
            ln["_ingame_sort"] = None
    return out


def apply_stats(guides: list[dict], stats: dict[str, dict]) -> int:
    """把官方微社区热度写入已转换攻略，返回匹配条数。"""
    hit = 0
    for guide in guides:
        stat = stats.get(str(guide["id"]))
        if stat is None:
            continue
        for source, target in (("use", "use_count"), ("week_use", "week_use"), ("collect", "collect_count"),
                               ("comment", "comment_count"), ("stat_date", "stat_date")):
            guide[target] = stat.get(source)
        hit += 1
    return hit


def _rename(d: dict, mapping: dict[str, str]) -> dict:
    out = dict(d)
    for src, dst in mapping.items():
        if src in d:
            out[dst] = d[src]
    return out


def to_gamedata(off: dict[str, list[dict]], dataj: dict | None = None) -> dict:
    """官方数据文件 → dataj /gamedata 结构，交给 sync.convert_gamedata 转成表行。

    官方没有的内容从 dataj 补（dataj 拿不到时留空）：英雄 AD/AP 标签、搜索别名，
    以及自然仙灵的出现回合和分类（官方只有每一级的描述和价格）。
    """
    dj = dataj or {}
    dj_heroes = {str(h.get("id")): h for h in dj.get("hero", [])}
    heroes = []
    for h in off.get("chess", []):
        r = _rename(h, {"species": "raceId", "class": "jobId", "initHP": "initHp", "initMP": "initMp",
                        "maxMP": "maxMp"})
        r["heroType"] = int(h.get("heroType") or 0)
        r["isVisible"] = True                       # 官方只列游戏里有的单位
        r["tag"] = dj_heroes.get(str(h.get("id")), {}).get("tag")
        heroes.append(r)

    traits = [_rename(t, {"desc": "descText", "desc2": "desc2Text", "values": "valuesText"})
              for t in off.get("trait", [])]
    equips = [_rename(e, {"desc": "descText", "fetterID": "fetterId", "EffectType": "effectType"})
              for e in off.get("equip", [])]
    hexes = [_rename(x, {"desc": "descText", "is_legend": "isLegend", "hero_enhancement_type": "heroEnhancementType"})
             for x in off.get("hex", [])]
    for x in hexes:
        x["level"] = int(x["level"]) if str(x.get("level", "")).isdigit() else x.get("level")

    # 自然仙灵：官方每一级单独一条（同名），第一条是基础版，后面是升级版
    dj_adv = {a["name"]: a for a in dj.get("adventure", [])}
    grouped: dict[str, list[dict]] = {}
    for a in off.get("adventure", []):
        grouped.setdefault(a.get("title") or "", []).append(a)
    adventures = []
    for title, rows in grouped.items():
        if not title:
            continue
        base, ups = rows[0], rows[1:]
        ref = dj_adv.get(title, {})
        adventures.append({
            "id": str(base["adventureId"]), "name": title, "descText": base.get("desc") or "",
            "price": base.get("price"), "categoryLabel": ref.get("categoryLabel") or base.get("category") or None,
            "roundSpans": ref.get("roundSpans") or [],
            "upgrades": [{"desc": u.get("desc") or "", "price": u.get("price"), "type": "upgrade"} for u in ups],
            "logo": base.get("logo"),
        })

    # 别名指向的是 dataj 的名字；经由英雄 id 换成官方名字（官方改了名也能搜到）
    off_name = {str(h.get("id")): h.get("name") for h in off.get("chess", [])}
    dj_to_off = {h.get("name"): off_name[i] for i, h in dj_heroes.items() if i in off_name}
    aliases = [{**a, "name": dj_to_off.get(a.get("name"), a.get("name"))} if a.get("entityType") == "hero" else a
               for a in dj.get("searchAlias", [])]

    return {"hero": heroes, "trait": traits, "equip": equips, "hex": hexes, "adventure": adventures,
            "searchAlias": aliases}


def convert_encounters(galaxy: list[dict]) -> list[dict]:
    """开局奇遇（官方叫 galaxy）→ encounters 表行。"""
    return [{"id": str(g["id"]), "name": g.get("name") or "", "description": g.get("desc") or "",
             "picture": g.get("logo")} for g in galaxy if g.get("id")]


def convert_unlocks(missions: list[dict]) -> list[dict]:
    """官方 mission.js 的静态解锁条件，保留原文；不推断某一局是否已解锁或卡池张数。"""
    out = []
    for group in missions:
        hid = _base_id(str(group.get("heroid") or ""))
        if not hid:
            continue
        for m in group.get("mission", []):
            out.append({"hero_id": hid, "id": str(m["id"]), "description": m.get("desc") or "",
                        "task_tips": m.get("tasktips") or "", "condition_id": str(m.get("conditionId", "")),
                        "visible": int(str(m.get("show", 1)) == "1"), "raw": json.dumps(m, ensure_ascii=False)})
    return out


def _base_id(hid: str) -> str:
    """官方英雄 id 的第一位是星级，去掉得到基础 id（与 heroes 表一致）。"""
    hid = str(hid or "")
    return hid[1:] if len(hid) == 5 else hid


def _ids(s: str | None) -> list[str]:
    return [x for x in str(s or "").split(",") if x]


# 攻略里的几套站位：detail 字段 → phase
GUIDE_BOARDS = {"hero_location": "final", "y21_early_heros": "early", "y21_metaphase_heros": "mid"}


def convert_guides(lineups: list[dict], adventures: list[dict] | None = None,
                   tags: dict[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    """官方推荐阵容（官网 jcc.qq.com/#/lineup）→ guides 行 + guide_heroes 行（每套站位一组，phase = final/early/mid/L<人口>）。

    攻略里推荐的自然仙灵是逐级的官方 adventureId，这里用官方 adventure 列表换成名称再存。
    """
    adv_name = {str(a.get("adventureId")): a.get("title") for a in adventures or []}
    tags = tags or LINEUP_TAGS
    guides, heroes = [], []
    for ln in lineups:
        try:
            det = json.loads(ln.get("detail") or "{}")
        except ValueError:
            log.warning("官方阵容 %s 详情解析失败，跳过", ln.get("id"))
            continue
        gid = str(ln["id"])
        hexbuff = det.get("hexbuff") or {}
        carry_eq = det.get("carry_hero_equip_replace") or {}
        guides.append({
            "id": gid, "name": det.get("line_name") or "", "quality": ln.get("quality"),
            "sort": int(ln.get("sortID") or 0), "game_version": ln.get("simulator_edition"),
            "released_at": ln.get("rel_time"),
            "category": tags.get(str(det.get("line_tag") or ""), None),
            "author": (ln.get("lineupauthor_data") or {}).get("name"),
            "channels": json.dumps(ln.get("_channels") or ["web"]), "ingame_sort": ln.get("_ingame_sort"),
            "use_count": None, "week_use": None, "collect_count": None, "comment_count": None, "stat_date": None,
            "early_info": det.get("early_info") or "", "d_time": det.get("d_time") or "",
            "location_info": det.get("location_info") or "", "enemy_info": det.get("enemy_info") or "",
            "hex_info": det.get("hex_info") or "", "equipment_info": det.get("equipment_info") or "",
            "adventure_info": det.get("adventure_info") or "",
            "hexes": json.dumps({"recommend": _ids(hexbuff.get("recomm")), "replace": _ids(hexbuff.get("replace"))}),
            "equipment_order": json.dumps(_ids(det.get("equipment_order"))),
            "carry_items": json.dumps({"main": _ids(carry_eq.get("main")), "backup": _ids(carry_eq.get("backup"))}),
            "three_star": json.dumps([_base_id(h) for h in _ids(det.get("level_3_heros"))]),
            "hero_replace": json.dumps([{"hero_id": _base_id(r.get("hero_id")),
                                         "replace": [_base_id(x) for x in _ids(r.get("replace_heros"))]}
                                        for r in det.get("hero_replace") or []]),
            "adventures": json.dumps({str(a.get("stage_num")): [adv_name.get(str(x), str(x)) for x in a.get("adventure") or []]
                                      for a in det.get("adventure") or []}, ensure_ascii=False),
        })
        boards = [(phase, det.get(key)) for key, phase in GUIDE_BOARDS.items()]
        boards += [(f"L{lv}", units) for lv, units in (det.get("levelMap") or {}).items()]
        for phase, units in boards:
            for i, u in enumerate(units or []):
                hid = str(u.get("hero_id") or "")
                if not hid:
                    continue
                heroes.append({
                    "guide_id": gid, "phase": phase, "sort": i, "hero_id": _base_id(hid),
                    "star": int(hid[0]) if len(hid) == 5 and hid[0].isdigit() else None,
                    "unit_type": u.get("chess_type") or "hero", "position": u.get("location"),
                    "is_carry": int(bool(u.get("is_carry_hero"))), "items": json.dumps(_ids(u.get("equipment_id"))),
                })
    return guides, heroes
