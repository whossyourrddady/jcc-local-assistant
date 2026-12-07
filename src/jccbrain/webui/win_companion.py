"""Scrollable Windows companion that shares the assistant's live event feed."""
from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes

import webview

from jccbrain.actuator.win_window import _physical_pixels
from jccbrain.hud.protocol import SHOP_TOP
from jccbrain.vision.eye.image import load_regions
from jccbrain.vision.eye.pc_reader import PROFILE
from jccbrain.webui.win_hud import HWND_TOPMOST, SWP_NOACTIVATE, user32


class MonitorInfo(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('monitor', wintypes.RECT),
                ('work', wintypes.RECT), ('flags', wintypes.DWORD)]


user32.GetMonitorInfoW.argtypes = (wintypes.HANDLE, ctypes.POINTER(MonitorInfo))
user32.MonitorFromWindow.argtypes = (wintypes.HWND, wintypes.DWORD)
user32.MonitorFromWindow.restype = wintypes.HANDLE
user32.GetDpiForWindow.argtypes = (wintypes.HWND,)
user32.GetDpiForWindow.restype = wintypes.UINT


def companion_bounds(game, work, dpi, *, compact=False):
    width = min(round(320 * dpi / 96), work.right - work.left, round(game.width * .43))
    top = max(round(game.y), work.top)
    right = round(game.x + game.width)
    bottom = min(round(game.y + game.height), work.bottom)
    if right + width + 6 <= work.right:
        x = right + 6
    else:
        players = load_regions(str(PROFILE))['players']
        clearance = max(round(115 * game.width / 1920), round((1 - players.x) * game.width) + 10)
        x = min(right - clearance, work.right) - width
        top = max(top, round(game.y + 64 * game.height / 1080))
        bottom = min(bottom, round(game.y + game.height * SHOP_TOP) - 8)
    height = bottom - top
    if compact:
        height = min(height, round(115 * dpi / 96))
    if height <= 0:
        return None
    return max(work.left, x), top, width, height


class WinCompanion:
    def __init__(self, locator, bus, url, api, running):
        self.locator, self.bus, self.running = locator, bus, running
        self.enabled = True
        self.compact = False
        self.hwnd = None
        self.geometry = None
        self._stop = threading.Event()
        self._focus_request = threading.Event()
        self._worker = None
        self.window = webview.create_window('金铲铲伴随面板', url + '#pc-companion', js_api=api,
                                             width=320, height=780, min_size=(270, 108),
                                             hidden=True, focus=False, frameless=True, easy_drag=False)
        self.window.events.loaded += self._loaded
        self.window.events.closed += self._closed

    def _loaded(self):
        self.hwnd = self.window.native.Handle.ToInt64()
        self.bus.attach(self.window.evaluate_js, 'pc-companion')
        if self._worker is None:
            self._worker = threading.Thread(target=self._follow, name='pc-companion', daemon=True)
            self._worker.start()

    def _hide(self):
        if self.geometry is not None:
            self._set_visible(False)
            self.geometry = None

    def _set_visible(self, visible):
        from System import Action, InvalidOperationException

        # WinForms must propagate visibility to the WebView2 child. Its public
        # show wrapper also activates the window, which would interrupt play.
        form = self.window.native
        try:
            form.Invoke(Action(form.Show if visible else form.Hide))
        except InvalidOperationException:
            if not self._stop.is_set():
                raise

    def _follow(self):
        with _physical_pixels():
            while not self._stop.wait(.18):
                game = self.locator.find(.16) if self.enabled and self.running() else None
                if game is None or user32.GetForegroundWindow() not in (game.window_id, self.hwnd):
                    self._hide()
                    continue
                monitor = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
                shell = user32.MonitorFromWindow(game.window_id, 2)
                if user32.GetMonitorInfoW(shell, ctypes.byref(monitor)):
                    geometry = companion_bounds(game, monitor.work, user32.GetDpiForWindow(game.window_id),
                                                compact=self.compact)
                    if geometry and geometry != self.geometry:
                        if not user32.SetWindowPos(self.hwnd, HWND_TOPMOST, *geometry, SWP_NOACTIVATE):
                            raise ctypes.WinError(ctypes.get_last_error())
                        if self.geometry is None:
                            self._set_visible(True)
                        self.geometry = geometry
                    if self.geometry and self._focus_request.is_set():
                        from System import Action

                        self._focus_request.clear()
                        form = self.window.native
                        form.Invoke(Action(lambda: form.Activate()))
                        self.bus.emit('pc_chat_focus', {'window': 'pc-companion'})

    def focus_chat(self):
        game = self.locator.find(.2)
        if game is None or user32.GetForegroundWindow() not in (game.window_id, self.hwnd):
            return False
        self.enabled = True
        self._focus_request.set()
        return True

    def _closed(self):
        self.bus.detach('pc-companion')
        self._stop.set()

    def close(self):
        if not self._stop.is_set():
            self._closed()
            # pywebview 的 destroy 会等待 shown，启动中断时应保留原始异常。
            if self.window.events.shown.is_set():
                self.window.destroy()
