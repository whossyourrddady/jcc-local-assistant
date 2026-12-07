"""Seed the local portable build with public game data and visual assets."""
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from jccbrain.core.seasons import MUSIC_SEASON_ID
from jccbrain.core.settings import Settings
from jccbrain.engine.llm import apply_preset

root = Path(__file__).resolve().parents[1]
source = root / 'var'
destination = Path(sys.argv[1]).resolve() / 'var'
destination.mkdir(parents=True, exist_ok=True)
source_db = source / 'jcc.sqlite3'
if not source_db.is_file():
    raise SystemExit('Sync the local database before building.')

with closing(sqlite3.connect(source_db)) as old, closing(sqlite3.connect(destination / 'jcc.sqlite3')) as new:
    old.backup(new)

settings_path = destination / 'settings.json'
if not settings_path.exists():
    settings = Settings()
    settings.data.season_id = MUSIC_SEASON_ID
    settings.data.source_official = settings.data.source_ingame = False
    apply_preset(settings.llm, 'terra')
    settings.save(settings_path)
icons = source / 'item_icons' / ('s' + MUSIC_SEASON_ID)
if icons.is_dir():
    shutil.copytree(icons, destination / 'item_icons' / icons.name, dirs_exist_ok=True)
cards = source / 'dataj_cards' / MUSIC_SEASON_ID
if cards.is_dir():
    shutil.copytree(cards, destination / 'dataj_cards' / cards.name, dirs_exist_ok=True)
