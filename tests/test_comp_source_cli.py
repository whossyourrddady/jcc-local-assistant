"""DataJ 在线同步入口、历史阵容渠道标签与去重。"""
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jccbrain import cli
from jccbrain.core.settings import Settings
from test_ingame_sources import channels


def test_cli_sync_uses_default_dataj_settings(monkeypatch):
    settings = Settings()
    ctx = SimpleNamespace(settings=settings, sync=Mock())
    monkeypatch.setattr(cli, '_ctx', lambda _: ctx)
    args = cli.build_parser().parse_args(['db', 'sync'])
    assert args.func(args) == 0
    assert settings.data.source_dataj
    assert not settings.data.source_official and not settings.data.source_ingame
    ctx.sync.assert_called_once_with(details=True, progress=print, season_id=None)


@pytest.mark.parametrize('value', [
    ','.join(group) for size in (1, 2, 3) for group in combinations(('official', 'ingame', 'dataj'), size)
] + ['unknown', 'official,bad', '', ' , '])
def test_cli_rejects_retired_sources_option_before_sync(value):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(['db', 'sync', '--sources', value])
    assert exc.value.code == 2


def test_cli_ingame_channel_keeps_original_name_and_default_ranked_semantics(channels, monkeypatch, capsys):
    ctx, _ = channels
    monkeypatch.setattr(cli, '_ctx', lambda _: ctx)
    args = cli.build_parser().parse_args(['comps', '--source', 'ingame', '--top', '100'])
    assert args.func(args) == 0
    output = capsys.readouterr().out
    assert 'community原始攻略' in output and '微社区' in output
    assert 'id=official:community' in output and '官网推荐' not in output.splitlines()[0]
    args = cli.build_parser().parse_args(['comps', '--top', '100'])
    assert args.func(args) == 0
    output = capsys.readouterr().out
    assert 'community原始攻略' not in output and 'id=104' in output
    ctx.settings.data.source_ingame = False
    args = cli.build_parser().parse_args(['comps', '--source', 'ingame'])
    assert args.func(args) == 0
    assert capsys.readouterr().out == ''
