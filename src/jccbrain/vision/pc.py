"""Windows game-window provider. Its frame buffer is owned by the capture session."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter
from typing import TYPE_CHECKING

from jccbrain.actuator.win_window import cursor_in
from jccbrain.actuator.window import WindowLocator
from jccbrain.core.models import GameState, Player
from jccbrain.engine.scout import ScoutShot
from jccbrain.vision.base import VisionProvider
from jccbrain.vision.eye.capture import CaptureError
from jccbrain.vision.eye.pc_reader import PcReader
from jccbrain.vision.eye.win_capture import WinWindowCapture, has_visible_content
from jccbrain.vision.win_perf import WinPerformance

if TYPE_CHECKING:
    import numpy as np

    from jccbrain.data.db import GameDB


class PcVisionProvider(VisionProvider):
    name = 'windows-rapidocr'

    def __init__(self, owner: str, db: GameDB) -> None:
        self.locator = WindowLocator(owner)
        self.db = db
        self.capture = WinWindowCapture(self.locator, interval_ms=180, timeout_s=1.1)
        self.reader = None
        self._reader_key = None
        self.frame_id = 0
        self.size: tuple[int, int] | None = None
        self.performance = WinPerformance()
        self._scout_ocr: ThreadPoolExecutor | None = None
        self._scout_reader: PcReader | None = None
        self._scout_reader_key = None

    def start(self):
        self.performance.start()

    def _catalog_key(self) -> tuple[str, str | None, int, int, int, int]:
        return (self.db.season_id, self.db.game_version, id(self.db.heroes), id(self.db.items),
                id(self.db.traits), id(self.db.augments))

    def read(self, fresh=True):
        started = perf_counter()
        try:
            frame, window = self.capture.grab()
        except CaptureError as exc:
            return GameState.from_dict({'_scene': 'waiting', '_message': str(exc)})
        capture_ms = round((perf_counter() - started) * 1000, 1)
        if not has_visible_content(frame):
            return GameState.from_dict({'_scene': 'waiting', '_message': '等待可见的游戏画面'})
        self.size = (int(window.width), int(window.height))
        cursor = cursor_in(window)
        key = self._catalog_key()
        if self._reader_key != key:
            if self.reader is not None:
                self.reader.close()
            self.reader = PcReader(self.db)
            self._reader_key = key
        data = self.reader.read(frame, cursor=cursor)
        self.frame_id += 1
        data.update(_frame=self.frame_id, _capture_ms=capture_ms, _client=self.size,
                    _performance=self.performance.read())
        return GameState.from_dict(data)

    def stop(self) -> None:
        self.capture.close()
        if self._scout_ocr is not None:
            self._scout_ocr.shutdown(wait=True, cancel_futures=True)
            self._scout_ocr = None
        if self._scout_reader is not None:
            self._scout_reader.close()
            self._scout_reader = None
            self._scout_reader_key = None
        if self.reader is not None:
            self.reader.close()
            self.reader = None
            self._reader_key = None
        self.size = None
        self.performance.stop()

    def capture_scout(self, state, own, targets, stopped):
        from jccbrain.vision.eye.pc_scout import capture_views

        if self.reader is None:
            raise CaptureError('先等待读到当前对局')
        return capture_views(self.capture, state, own, targets, self.reader.regions['players'], stopped)

    def read_scout(self, stage: str, targets: dict[int, Player],
                   frames: dict[int, np.ndarray]) -> Future[dict[int, ScoutShot]]:
        if self._scout_ocr is None:
            self._scout_ocr = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pc-scout-ocr')
        return self._scout_ocr.submit(self._read_scout, stage, dict(targets), frames)

    def _read_scout(self, stage: str, targets: dict[int, Player], frames: dict[int, np.ndarray]) -> dict[int, ScoutShot]:
        key = self._catalog_key()
        reader = self._scout_reader
        if reader is None or self._scout_reader_key != key:
            replacement = PcReader(self.db)
            if reader is not None:
                reader.close()
            reader = self._scout_reader = replacement
            self._scout_reader_key = key
        reader.diff.clear()
        return {seat: ScoutShot.from_dict(reader.scout_observation(image), name=targets[seat].name, round=stage)
                for seat, image in frames.items()}

    def status(self):
        return {'backend': self.name, 'client': self.size}
