"""Register only the three explicitly enabled coach shortcuts."""
from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes

user32 = ctypes.WinDLL('user32', use_last_error=True)
kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
user32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
user32.PeekMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT)
user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
user32.PostThreadMessageW.argtypes = (wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WinHotkeys:
    def __init__(self, callback):
        self.callback = callback
        self.thread = None
        self.thread_id = 0
        self.ready = threading.Event()
        self.failure = ''

    @property
    def enabled(self):
        return bool(self.thread and self.thread.is_alive() and self.ready.is_set() and not self.failure)

    def start(self):
        if self.enabled:
            return
        self.ready.clear()
        self.failure = ''
        self.thread = threading.Thread(target=self._listen, name='pc-hotkeys', daemon=True)
        self.thread.start()
        if not self.ready.wait(1.5):
            raise RuntimeError('Windows 快捷键启动超时')
        if self.failure:
            raise RuntimeError(self.failure)

    def _listen(self):
        self.thread_id = kernel32.GetCurrentThreadId()
        message = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)
        registered = []
        try:
            for number in (8, 9, 10):
                if not user32.RegisterHotKey(None, number, 0x4000, 0x6F + number):
                    self.failure = f'F{number} 已被占用，快捷键未启用'
                    return
                registered.append(number)
            self.ready.set()
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == 0x0312:
                    threading.Thread(target=self.callback, args=(int(message.wParam),), daemon=True).start()
        finally:
            for number in registered:
                user32.UnregisterHotKey(None, number)
            self.ready.set()

    def stop(self):
        if self.thread and self.thread.is_alive() and self.thread_id:
            user32.PostThreadMessageW(self.thread_id, 0x0012, 0, 0)
            self.thread.join(timeout=1)
