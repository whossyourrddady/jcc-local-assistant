"""Delete expired captures, local replays and rotated logs from the assistant."""
from __future__ import annotations

import argparse
import json
import re
import stat
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DAY = 24 * 60 * 60
RUNTIME = Path(__file__).resolve().parents[1] / 'var'
RECORDING = re.compile(r'\d{8}-\d{6}')
SCOUT = re.compile(r'\d{8}-\d{6}-\d{6}')
DIAGNOSTIC = re.compile(r'session-[0-9a-f]{32}')
DIAGNOSTIC_FILE = re.compile(r'roi-[0-9a-f]{64}\.jpg|event-\d{2}\.json')


@dataclass
class RunFiles:
    files: list[Path]
    folders: tuple[Path, ...] = ()


def plain(path: Path, kind) -> bool:
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return False
    return kind(entry.st_mode) and not (getattr(entry, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def folders(directory: Path, name: re.Pattern):
    if plain(directory, stat.S_ISDIR):
        for child in directory.iterdir():
            if name.fullmatch(child.name) and plain(child, stat.S_ISDIR):
                yield child


def recordings(root: Path):
    for folder in folders(root / 'sessions', RECORDING):
        frames = folder / 'frames'
        parts = {child.name for child in folder.iterdir()}
        if parts - {'STOP'} != {'frames', 'states.jsonl', 'events.jsonl'} or not plain(frames, stat.S_ISDIR):
            continue
        images = list(frames.iterdir())
        if all(re.fullmatch(r'\d{5,}\.jpg', image.name) for image in images):
            yield RunFiles([*images, *(folder / name for name in sorted(parts - {'frames'}))], (frames, folder))


def scout_runs(root: Path):
    scout = root / 'scout'
    if not plain(scout, stat.S_ISDIR):
        return
    paired = set()
    for folder in folders(scout, SCOUT):
        report = scout / f'{folder.name}.jsonl'
        paired.add(report.name)
        images = list(folder.iterdir())
        if images and all(re.fullmatch(r'\d+\.\d{6}-slot[0-7]\.png', image.name) for image in images):
            yield RunFiles([*images, *([report] if report.exists() else [])], (folder,))
    for report in scout.iterdir():
        if report.suffix == '.jsonl' and SCOUT.fullmatch(report.stem) and report.name not in paired:
            yield RunFiles([report])


def diagnostics(root: Path):
    for folder in folders(root / 'augment-diagnostics', DIAGNOSTIC):
        manifest = folder / 'manifest.json'
        if not plain(manifest, stat.S_ISREG):
            continue
        try:
            meta = json.loads(manifest.read_text(encoding='utf-8'))
        except ValueError:
            continue  # A partially written manifest cannot establish ownership of the files.
        if not (isinstance(meta, dict) and meta.get('format') == 'jccbrain.augment-diagnostics.v1' and meta.get('session') == folder.name
                and meta.get('complete') is True and isinstance(meta.get('files'), dict)):
            continue
        names = set(meta['files'])
        if all(DIAGNOSTIC_FILE.fullmatch(name) for name in names) and {entry.name for entry in folder.iterdir()} == names | {'manifest.json'}:
            yield RunFiles([*(folder / name for name in sorted(names)), manifest], (folder,))


def clean(root: Path, *, dry_run: bool, now: float | None = None) -> dict:
    if not plain(root, stat.S_ISDIR):
        raise ValueError(f'运行目录必须是本机普通目录：{root}')
    root = root.resolve()
    now = time.time() if now is None else now
    logs = root / 'logs'
    batches = [(run, now - DAY) for scan in (recordings, scout_runs, diagnostics) for run in scan(root)]
    replays = root / 'pc-replays'
    if plain(replays, stat.S_ISDIR):
        batches.extend((RunFiles([path]), now - DAY) for path in replays.iterdir()
                       if re.fullmatch(r'\d{8}-\d{6}-\d{6}\.jsonl', path.name))
    if plain(logs, stat.S_ISDIR):
        batches.extend((RunFiles([path]), now - 7 * DAY) for path in logs.iterdir()
                       if re.fullmatch(r'jcc\.log\.\d+', path.name))

    removed, errors = [], []
    for batch, cutoff in batches:
        try:
            if not all(plain(path, stat.S_ISREG) and path.resolve() == path and path.stat().st_mtime <= cutoff
                       for path in batch.files):
                continue
            for path in batch.files:
                if not dry_run:
                    path.unlink()
                removed.append(path.relative_to(root).as_posix())
            if not dry_run:
                for folder in batch.folders:
                    folder.rmdir()
        except OSError as exc:
            errors.append(str(exc))
    return {'time': datetime.fromtimestamp(now, timezone.utc).isoformat(timespec='seconds'),
            'dry_run': dry_run, 'files': removed, 'errors': errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    result = clean(RUNTIME, dry_run=args.dry_run)
    report = json.dumps(result, ensure_ascii=False, indent=2)
    if args.dry_run:
        print(report)
    else:
        logs = RUNTIME / 'logs'
        logs.mkdir(exist_ok=True)
        if not plain(logs, stat.S_ISDIR):
            raise ValueError('日志目录必须是本机普通目录')
        with tempfile.NamedTemporaryFile(dir=logs, mode='w', encoding='utf-8', prefix='cleanup-', delete=False) as output:
            output.write(report + '\n')
        Path(output.name).replace(logs / 'cleanup-last-run.json')
    return int(bool(result['errors']))


if __name__ == '__main__':
    raise SystemExit(main())
