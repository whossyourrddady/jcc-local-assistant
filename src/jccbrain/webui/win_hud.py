"""Native Windows HUD. The top-level layered window has no interactive children."""
from __future__ import annotations

import ctypes
import logging
import threading
from ctypes import wintypes
from time import monotonic

from jccbrain.actuator.win_window import _physical_pixels

log = logging.getLogger(__name__)
user32 = ctypes.WinDLL('user32', use_last_error=True)
gdi32 = ctypes.WinDLL('gdi32', use_last_error=True)
kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
shell32 = ctypes.WinDLL('shell32')

WS_EX_LAYERED = 0x80000
WS_EX_TRANSPARENT = 0x20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x80
CLICK_THROUGH = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
WS_EX_TOPMOST = 0x08
WS_POPUP = 0x80000000
WM_PAINT, WM_ERASEBKGND, WM_NCHITTEST, WM_MOUSEACTIVATE = 0x0F, 0x14, 0x84, 0x21
HTTRANSPARENT, MA_NOACTIVATE = -1, 3
SW_HIDE, SWP_NOACTIVATE, SWP_SHOWWINDOW = 0, 0x10, 0x40
HWND_TOPMOST = wintypes.HWND(-1)
WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WindowClass(ctypes.Structure):
    _fields_ = [
        ('style', wintypes.UINT), ('proc', WNDPROC), ('class_extra', ctypes.c_int), ('window_extra', ctypes.c_int),
        ('instance', wintypes.HINSTANCE), ('icon', wintypes.HANDLE), ('cursor', wintypes.HANDLE),
        ('background', wintypes.HBRUSH), ('menu', wintypes.LPCWSTR), ('name', wintypes.LPCWSTR),
    ]


class PaintStruct(ctypes.Structure):
    _fields_ = [('dc', wintypes.HDC), ('erase', wintypes.BOOL), ('rect', wintypes.RECT),
                ('restore', wintypes.BOOL), ('update', wintypes.BOOL), ('reserved', ctypes.c_byte * 32)]


def _bind(dll, name, result, *args):
    function = getattr(dll, name)
    function.restype, function.argtypes = result, args
    return function


_user_module = _bind(kernel32, 'GetModuleHandleW', wintypes.HMODULE, wintypes.LPCWSTR)
_register = _bind(user32, 'RegisterClassW', wintypes.ATOM, ctypes.POINTER(WindowClass))
_unregister = _bind(user32, 'UnregisterClassW', wintypes.BOOL, wintypes.LPCWSTR, wintypes.HINSTANCE)
_create = _bind(user32, 'CreateWindowExW', wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
                wintypes.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
                wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID)
_destroy = _bind(user32, 'DestroyWindow', wintypes.BOOL, wintypes.HWND)
_default = _bind(user32, 'DefWindowProcW', ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_peek = _bind(user32, 'PeekMessageW', wintypes.BOOL, ctypes.POINTER(wintypes.MSG), wintypes.HWND,
              wintypes.UINT, wintypes.UINT, wintypes.UINT)
_dispatch = _bind(user32, 'DispatchMessageW', ctypes.c_ssize_t, ctypes.POINTER(wintypes.MSG))
_layer_alpha = _bind(user32, 'SetLayeredWindowAttributes', wintypes.BOOL, wintypes.HWND,
                     wintypes.DWORD, wintypes.BYTE, wintypes.DWORD)
_show = _bind(user32, 'ShowWindow', wintypes.BOOL, wintypes.HWND, ctypes.c_int)
_move = _bind(user32, 'SetWindowPos', wintypes.BOOL, wintypes.HWND, wintypes.HWND,
              ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT)
_foreground = _bind(user32, 'GetForegroundWindow', wintypes.HWND)
_dpi = _bind(user32, 'GetDpiForWindow', wintypes.UINT, wintypes.HWND)
_client = _bind(user32, 'GetClientRect', wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
_beginpaint = _bind(user32, 'BeginPaint', wintypes.HDC, wintypes.HWND, ctypes.POINTER(PaintStruct))
_endpaint = _bind(user32, 'EndPaint', wintypes.BOOL, wintypes.HWND, ctypes.POINTER(PaintStruct))
_fill = _bind(user32, 'FillRect', ctypes.c_int, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH)
_invalidate = _bind(user32, 'InvalidateRect', wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL)
_draw = _bind(user32, 'DrawTextW', ctypes.c_int, wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int,
              ctypes.POINTER(wintypes.RECT), wintypes.UINT)
_region = _bind(user32, 'SetWindowRgn', ctypes.c_int, wintypes.HWND, wintypes.HANDLE, wintypes.BOOL)
_round_rect = _bind(gdi32, 'CreateRoundRectRgn', wintypes.HANDLE, *([ctypes.c_int] * 6))
_combine_region = _bind(gdi32, 'CombineRgn', ctypes.c_int, wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE, ctypes.c_int)
_brush = _bind(gdi32, 'CreateSolidBrush', wintypes.HBRUSH, wintypes.DWORD)
_font = _bind(gdi32, 'CreateFontW', wintypes.HANDLE, *([ctypes.c_int] * 5), *([wintypes.DWORD] * 8), wintypes.LPCWSTR)
_select = _bind(gdi32, 'SelectObject', wintypes.HANDLE, wintypes.HDC, wintypes.HANDLE)
_delete = _bind(gdi32, 'DeleteObject', wintypes.BOOL, wintypes.HANDLE)
_textcolor = _bind(gdi32, 'SetTextColor', wintypes.DWORD, wintypes.HDC, wintypes.DWORD)
_bk_mode = _bind(gdi32, 'SetBkMode', ctypes.c_int, wintypes.HDC, ctypes.c_int)
_desktop_state = _bind(shell32, 'SHQueryUserNotificationState', ctypes.c_long, ctypes.POINTER(ctypes.c_int))


class HintWindow:
    def __init__(self, title='金铲铲对局提示', identity='main'):
        self.text = ''
        self.geometry = None
        self.border = 0
        self.color = 0x30241A
        self.hwnd = None
        self._procedure = WNDPROC(self._message)
        self._instance = _user_module(None)
        self._class = f'JccBrainHint_{threading.get_native_id()}_{identity}'
        self._brush = _brush(self.color)
        self._font = _font(-17, 0, 0, 0, 550, 0, 0, 0, 1, 0, 0, 5, 0, 'Microsoft YaHei UI')
        self._registered = bool(_register(ctypes.byref(
            WindowClass(proc=self._procedure, instance=self._instance, name=self._class))))
        try:
            if not self._registered:
                raise ctypes.WinError(ctypes.get_last_error())
            self.hwnd = _create(CLICK_THROUGH | WS_EX_TOPMOST, self._class, title, WS_POPUP,
                                0, 0, 1, 1, None, None, self._instance, None)
            if not self.hwnd or not _layer_alpha(self.hwnd, 0, 237, 2):
                raise ctypes.WinError(ctypes.get_last_error())
        except OSError:
            self.close()
            raise

    def _message(self, hwnd, message, wparam, lparam):
        if message == WM_NCHITTEST:
            return HTTRANSPARENT
        if message == WM_MOUSEACTIVATE:
            return MA_NOACTIVATE
        if message == WM_ERASEBKGND:
            return 1
        if message == WM_PAINT:
            paint, rect = PaintStruct(), wintypes.RECT()
            dc = _beginpaint(hwnd, ctypes.byref(paint))
            try:
                _client(hwnd, ctypes.byref(rect))
                _fill(dc, ctypes.byref(rect), self._brush)
                padding = 4 if self.border else 14
                rect.left += padding
                rect.right -= padding
                if self.border:
                    rect.bottom = min(rect.bottom, 26)
                previous = _select(dc, self._font)
                _textcolor(dc, 0x20140F if self.border else 0xFFFFFF)
                _bk_mode(dc, 1)
                _draw(dc, self.text, -1, ctypes.byref(rect), 0x8825)
                _select(dc, previous)
            finally:
                _endpaint(hwnd, ctypes.byref(paint))
            return 0
        return _default(hwnd, message, wparam, lparam)

    def pump(self):
        message = wintypes.MSG()
        while _peek(ctypes.byref(message), None, 0, 0, 1):
            _dispatch(ctypes.byref(message))

    def show(self, geometry, text, *, border=0, color=0x30241A):
        restyle = border != self.border or color != self.color
        if color != self.color:
            old_brush, self._brush = self._brush, _brush(color)
            _delete(old_brush)
            self.color = color
        if geometry != self.geometry or restyle:
            if self.geometry is None or geometry[2:] != self.geometry[2:] or border != self.border:
                width, height = geometry[2:]
                bounds = _round_rect(0, 0, width + 1, height + 1, 14, 14)
                if border and height > 28 + border and width > border * 2:
                    inner = _round_rect(border, 26, width + 1 - border, height + 1 - border, 10, 10)
                    combined = _combine_region(bounds, bounds, inner, 4)  # RGN_DIFF
                    _delete(inner)
                    if not combined:
                        _delete(bounds)
                        raise ctypes.WinError(ctypes.get_last_error())
                if not _region(self.hwnd, bounds, False):
                    _delete(bounds)
                    raise ctypes.WinError(ctypes.get_last_error())
            if not _move(self.hwnd, HWND_TOPMOST, *geometry, SWP_NOACTIVATE | SWP_SHOWWINDOW):
                raise ctypes.WinError(ctypes.get_last_error())
            self.geometry = geometry
        if text != self.text or restyle:
            self.text, self.border = text, border
            _invalidate(self.hwnd, None, False)

    def hide(self):
        if self.geometry is not None:
            _show(self.hwnd, SW_HIDE)
            self.geometry = None

    def close(self):
        if self.hwnd:
            _destroy(self.hwnd)
        if self._registered:
            _unregister(self._class, self._instance)
        _delete(self._brush)
        _delete(self._font)


class WinHud:
    def __init__(self, locator):
        self.locator = locator
        self.enabled = self.ready = False
        self.hwnd = None
        self.hint = '', ()
        self._last_geometry = None
        self._stop = threading.Event()
        self._initialized = threading.Event()
        self._thread = None
        self._error = None

    @property
    def status(self):
        return {'overlay': self.enabled, 'panel': False}

    def set_enabled(self, enabled):
        self.enabled = enabled
        if enabled and (self._thread is None or not self._thread.is_alive()):
            self._initialized.clear()
            self._error = None
            self._thread = threading.Thread(target=self._follow, name='pc-hud', daemon=True)
            self._thread.start()
            self._initialized.wait()
            if self._error:
                raise RuntimeError('无法创建 Windows 提示浮层') from self._error

    def update(self, text, marks=()):
        self.hint = text, tuple(marks)

    def _follow(self):
        native = None
        badges = {}
        try:
            with _physical_pixels():
                native = HintWindow()
                self.hwnd, self.ready = native.hwnd, True
                self._initialized.set()
                while not self._stop.is_set():
                    native.pump()
                    text, marks = self.hint
                    window = self.locator.find(.15) if self.enabled and (text or marks) else None
                    desktop_state = ctypes.c_int()
                    visible = False
                    if window and _foreground() == window.window_id:
                        _desktop_state(ctypes.byref(desktop_state))
                        if desktop_state.value != 3:
                            visible = True
                            width = min(round(320 * _dpi(window.window_id) / 96), round(window.width * .48))
                            height = max(43, min(66, round(window.height * .064)))
                            if text:
                                native.show((round(window.x + (window.width - width) / 2),
                                             round(window.y + window.height * .088), width, height), text)
                            else:
                                native.hide()
                            displayed = {mark['slot']: mark for mark in marks}
                            for slot in badges.keys() - displayed.keys():
                                badges[slot].hide()
                            for slot, mark in displayed.items():
                                if slot not in badges:
                                    badges[slot] = HintWindow(f'金铲铲商店建议 {slot + 1}', str(slot))
                                x, y, w, h = mark['bounds']
                                geometry = (round(window.x + window.width * x) + 2, round(window.y + window.height * y),
                                            round(window.width * w) - 4, round(window.height * h))
                                rgb = bytes.fromhex(mark['color'][1:])
                                color = int.from_bytes(rgb, 'little')
                                extra = 1 if mark['urgent'] and int(monotonic() * 2) % 2 == 0 else 0
                                label = ' / '.join((mark['badge'], *mark['secondary']))
                                badges[slot].show(geometry, label, border=mark['width'] + extra, color=color)
                        else:
                            native.hide()
                    else:
                        native.hide()
                    if not visible:
                        for badge in badges.values():
                            badge.hide()
                    self._last_geometry = native.geometry
                    self._stop.wait(.10 if self.enabled else .24)
        except OSError as exc:
            self._error = exc
            self.enabled = False
            log.exception('Windows 提示浮层已关闭')
        finally:
            self._initialized.set()
            for badge in badges.values():
                badge.close()
            if native is not None:
                native.close()
            self.hwnd, self.ready, self._last_geometry = None, False, None

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
