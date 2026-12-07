"""棱彩音乐盛典的公开强化统计。每张表行一组来源、阵容和回合。"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit

import httpx

DATAJ_HEX = "https://www.dataj.cc/hex"
MAOMI_CURRENT = "https://api.maomitft.com/live/jcc/current.json"
STAGES = frozenset(("2-1", "3-2", "4-2", "all"))
_NEXT_TEXT = re.compile(r'self\.__next_f\.push\(\[1,("(?:\\.|[^"\\])*")\]\)')


class IntelSourceError(ValueError):
    """公开数据入口返回了不同版本、空数据或不可用的格式。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dataj_matches_patch(patch: str | None, version: str | None) -> bool:
    return bool(version and patch in (version, f'{version.split(".", 1)[0]}.{version}'))


def parse_dataj_hex_page(page: str, version: str) -> list[dict]:
    stream = "".join(json.loads(part) for part in _NEXT_TEXT.findall(page))
    marker = stream.find('"initialRows":')
    if marker < 0:
        raise IntelSourceError("DataJ 强化页缺少公开快照")
    props, _ = json.JSONDecoder().raw_decode(stream[stream.rfind("{", 0, marker):])
    if props.get("initialSetId") != 19 or props.get("initialGameVersion") != version:
        raise IntelSourceError(f"DataJ 强化页版本为 {props.get('initialGameVersion')}，需要 {version}")
    rows = props.get("initialRows")
    if not isinstance(rows, list) or not rows:
        raise IntelSourceError("DataJ 强化快照为空")
    return rows


def _row(source: str, scope: str, stage: str, aid: str, name: str, cohort: str,
         samples, average, top4, first, play_rate, updated_at: str, fetched_at: str) -> dict | None:
    samples = int(samples or 0)
    if samples <= 0 or stage not in STAGES:
        return None
    average, top4, first = float(average), float(top4), float(first)
    if not (1 <= average <= 8 and 0 <= first <= top4 <= 1):
        raise IntelSourceError(f"{source} 的{name}名次统计超出范围")
    return {
        "source": source, "comp_id": scope, "stage": stage, "augment_id": aid,
        "name": name, "cohort": cohort, "sample_count": samples, "avg_placement": average,
        "top4_rate": top4, "first_place_rate": first, "source_play_rate": play_rate,
        "updated_at": updated_at, "fetched_at": fetched_at,
    }


def dataj_rows(raw: list[dict], names: dict[str, str], fetched_at: str, comp_id: str = "") -> list[dict]:
    rows = []
    for entry in raw:
        aid = str(entry["hexId"])
        if aid not in names:
            continue
        for stage, item in [("all", entry), *((r["roundLabel"], r) for r in entry.get("roundStats") or [])]:
            if not item.get('sampleCount'):
                continue
            result = _row("dataj", comp_id, stage, aid, names[aid], "站点样本",
                          item["sampleCount"], item["avgPlacement"], float(item["top4Rate"]) / 100,
                          float(item["topRate"]) / 100, item.get("playRate"), fetched_at, fetched_at)
            if result:
                rows.append(result)
    return rows


def load_dataj_global(client: httpx.Client, version: str, names: dict[str, str], fetched_at: str) -> list[dict]:
    raw = parse_dataj_hex_page(client.get(DATAJ_HEX).raise_for_status().text, version)
    rows = dataj_rows(raw, names, fetched_at)
    if not rows:
        raise IntelSourceError("DataJ 快照的符文与当季资料无法对应")
    return rows


def _name_key(name: str, tier) -> tuple[str, str]:
    return "".join(name.casefold().split()), str(tier)


def load_maomi(client: httpx.Client, patch: str, augments: list[dict], fetched_at: str) -> list[dict]:
    current = client.get(MAOMI_CURRENT).raise_for_status().json()
    url = urljoin(MAOMI_CURRENT, current["stats"])
    if urlsplit(url).netloc != "api.maomitft.com" or not urlsplit(url).path.startswith("/live/jcc/"):
        raise IntelSourceError("猫咪 TFT 快照入口已变化")
    snapshot = client.get(url).raise_for_status().json()
    if snapshot.get("patch") != patch or snapshot.get("schema") != "jcc-stats-v2":
        raise IntelSourceError(f"猫咪 TFT 快照版本为 {snapshot.get('patch')}，需要 {patch}")
    updated_at = datetime.fromtimestamp(snapshot["generated_at"], timezone.utc).isoformat(timespec="seconds")
    index = defaultdict(list)
    for a in augments:
        index[_name_key(a["name"], a["tier"])].append((a["id"], a["name"]))
    rows = []
    for a in snapshot["augments"]:
        matches = index.get(_name_key(a["name"], a["level"]), [])
        if len(matches) != 1:
            continue
        aid, name = matches[0]
        result = _row("maomi", "", a["round"], aid, name, snapshot["rank"],
                      a["samples"], a["avg_placement"], a["top4_rate"], a["win_rate"],
                      a.get("play_rate"), updated_at, fetched_at)
        if result:
            rows.append(result)
    if not rows:
        raise IntelSourceError("猫咪 TFT 快照的符文与当季资料无法对应")
    return rows
