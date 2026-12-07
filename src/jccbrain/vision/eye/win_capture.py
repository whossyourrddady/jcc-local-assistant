"""读取窗口最新的 WGC 帧。只保留一个原生帧，消费时再拷贝客户区。"""
from __future__ import annotations

import threading
import sys

import numpy as np
from windows_capture import WindowsCapture

from jccbrain.actuator.win_window import client_crop
from jccbrain.vision.eye.capture import CaptureError


def has_visible_content(frame: np.ndarray) -> bool:
    return bool(np.ptp(frame[::24, ::24], axis=(0, 1)).max() >= 10)


class WinWindowCapture:
    def __init__(self, locator, interval_ms: int = 125, timeout_s: float = 3):
        self.locator = locator
        self.interval_ms = interval_ms
        self.timeout_s = timeout_s
        self._condition = threading.Condition()
        self._control = None
        self._hwnd = None
        self._frame = None
        self._closed = False
        self._last_timespan = None

    def _start(self, hwnd: int) -> None:
        self.close()
        self._hwnd = hwnd
        self._closed = False
        try:
            interval = self.interval_ms if sys.getwindowsversion().build >= 26100 else None
            capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False,
                                     minimum_update_interval=interval)
            capture.frame_handler = self._on_frame
            capture.closed_handler = self._on_closed
            self._control = capture.start_free_threaded()
        except RuntimeError as exc:
            raise CaptureError(f'启动 Windows Graphics Capture 失败：{exc}') from exc

    def _on_frame(self, frame, _control) -> None:
        with self._condition:
            self._frame = frame
            self._condition.notify()

    def _on_closed(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def grab(self, *, timeout_s=None) -> tuple[np.ndarray, object]:
        window = self.locator.find(0)
        if window is None:
            self.close()
            raise CaptureError('未找到可见的金铲铲 PC 游戏窗口')
        if self._hwnd != window.window_id or self._control is None or self._closed or self._control.is_finished():
            self._start(window.window_id)
        with self._condition:
            def ready():
                return self._closed or (self._frame is not None and self._frame.timespan != self._last_timespan)

            timeout = self.timeout_s if timeout_s is None else timeout_s
            if not self._condition.wait_for(ready, timeout=timeout):
                raise CaptureError(f'{timeout:g} 秒内没有新的窗口画面')
            if self._closed:
                raise CaptureError('游戏窗口结束了取帧会话')
            frame = self._frame
            self._last_timespan = frame.timespan

        crop = client_crop(window, frame.width, frame.height)
        if crop is None:
            raise CaptureError(f'捕获尺寸 {frame.width}×{frame.height} 与游戏客户区不一致，请等待窗口缩放结束')
        ys, xs = crop
        return np.ascontiguousarray(frame.frame_buffer[ys, xs, :3]), window

    def close(self) -> None:
        control, self._control = self._control, None
        if control is not None and not control.is_finished():
            control.stop()
        with self._condition:
            self._hwnd = self._frame = self._last_timespan = None
