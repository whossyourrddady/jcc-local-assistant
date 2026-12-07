import json
from pathlib import Path

import pytest

from jccbrain.data import official as off


def test_ingame_fixture_normalizes_and_converts_guides():
    fixture = Path(__file__).parent / "fixtures" / "ingame_lineups_18s19.json"
    body = json.loads(fixture.read_text(encoding="utf-8"))
    lineups = [off.normalize_lineup(lineup) for lineup in body["lineup_list"]]
    assert len(lineups) == 2
    assert all(isinstance(ln["detail"], str) for ln in lineups)
    assert all(isinstance(ln["lineupauthor_data"], dict) for ln in lineups)
    guides, heroes = off.convert_guides(lineups)
    assert len(guides) == 2
    assert all(guide["name"] and guide["author"] for guide in guides)
    assert {hero["guide_id"] for hero in heroes} == {guide["id"] for guide in guides}


def test_normalize_official_lineup_preserves_detail_and_decodes_author():
    lineup = {"id": "1", "detail": '{ "line_name": "测试阵容" }',
              "lineupauthor_data": '{"name":"测试作者"}'}
    normalized = off.normalize_lineup(lineup)
    assert normalized == {**lineup, "lineupauthor_data": {"name": "测试作者"}}
    assert normalized is not lineup
    assert isinstance(lineup["lineupauthor_data"], str)


def test_normalize_ingame_lineup_preserves_source_and_unicode():
    lineup = {"detail": {"line_name": "测试阵容"}, "lineupauthor_data": {"name": "测试作者"}}
    normalized = off.normalize_lineup(lineup)
    assert json.loads(normalized["detail"]) == lineup["detail"]
    assert "测试阵容" in normalized["detail"]
    assert isinstance(lineup["detail"], dict)
    assert normalized["lineupauthor_data"] is lineup["lineupauthor_data"]


@pytest.mark.parametrize("author", ["invalid JSON", '[]', '"name"', "null", None])
def test_normalize_unusable_author_becomes_none(author):
    assert off.normalize_lineup({"detail": "{}", "lineupauthor_data": author}) == {
        "detail": "{}", "lineupauthor_data": None}
