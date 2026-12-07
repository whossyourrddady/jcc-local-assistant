"""TapTap 固定专题的已核对运营摘要。新候选先核实后才进摘要清单。"""
from __future__ import annotations

import json
from html.parser import HTMLParser
from urllib.parse import urljoin

from jccbrain.data.intel import IntelSourceError

TOPIC = "https://www.taptap.cn/app/176937/strategy/entity/32331531"
AUTHOR = "金铲铲鱼饼"
DESKTOP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/142.0.0.0 Safari/537.36"}
GUIDES = {
    "878361732945284174": ("132", "爵士乐金克丝", ("金克丝", "希瓦娜"), {
        "过渡": "前期可用芸阿娜携带主 C 装备过渡，先做鬼索和无尽。",
        "启动": "局势稳定时存经济。发现同行时考虑在 4-1 提前启动。",
        "止损": "优先让金克丝与希瓦娜达到两星，再评估是否升九。",
    }),
    "877974989351945428": ("134", "爵士编舞阿狸", ("阿狸", "盖伦"), {
        "过渡": "用卡尔萨斯暂带主 C 装备。",
        "启动": "有同行时可考虑 4-1 升八先搜两星阿狸。",
        "成型": "阵容稳定后考虑升九与解锁史密奇。",
    }),
    "877590030682427051": ("", "五杀乐队凯尔", ("凯尔", "约里克"), {
        "过渡": "前期可用三五杀过渡，优先准备凯尔的羊刀。",
        "启动": "有同行时可考虑 4-1 提前升八。其余情况按血量与经济选择时机。",
        "成型": "到九级先看场面质量，再决定是否继续升级。",
    }),
}


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.posts = {}
        self.meta = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("href", "").startswith("/moment/") and attrs.get("title"):
            self.posts[attrs["href"].split("?", 1)[0]] = attrs["title"]
        elif tag == "meta" and attrs.get("property") and attrs.get("content"):
            self.meta[attrs["property"]] = attrs["content"]


def _read_page(text: str) -> _Page:
    page = _Page()
    page.feed(text)
    return page


def load_community(client, patch: str, fetched_at: str) -> tuple[list[dict], int]:
    if patch != '19.19.1':
        raise IntelSourceError(f"TapTap 已核对攻略仅对应 19.19.1，当前补丁是 {patch}")
    index = _read_page(client.get(TOPIC, headers=DESKTOP_HEADERS).raise_for_status().text)
    if not index.posts:
        raise IntelSourceError("TapTap 攻略专题未返回文章列表")
    candidates = sum("S19" in title and ("盛典" in title) for title in index.posts.values())
    rows = []
    for mid, (comp_id, name, core, notes) in GUIDES.items():
        path = f"/moment/{mid}"
        url = urljoin(TOPIC, path)
        article = _read_page(client.get(url, headers=DESKTOP_HEADERS).raise_for_status().text)
        title = article.meta.get("og:title", "")
        summary = article.meta.get("og:description", "")
        published = article.meta.get("bytedance:published_time", "")
        if "S19" not in title or not all(hero in summary for hero in core) or not published.startswith("2026-12-"):
            raise IntelSourceError(f"TapTap 攻略 {name} 的赛季或阵容信息已变更")
        rows.append({"source_id": mid, "comp_id": comp_id, "name": name, "author": AUTHOR,
                     "source_url": url, "published_at": published, "fetched_at": fetched_at,
                     "notes": json.dumps(notes, ensure_ascii=False)})
    return rows, candidates
