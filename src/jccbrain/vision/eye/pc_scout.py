"""Capture verified player views before running any opponent OCR."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from time import perf_counter

import numpy as np

from jccbrain.actuator.win_window import _user32
from jccbrain.vision.eye.capture import CaptureError
from jccbrain.vision.eye.pc_units import BOARD, pc_bars
from jccbrain.vision.eye.pc_view import viewed_player
from jccbrain.vision.eye.win_capture import has_visible_content


class _LastInput(ctypes.Structure):
    _fields_ = [('size', wintypes.UINT), ('tick', wintypes.DWORD)]


_user32.GetLastInputInfo.argtypes = (ctypes.POINTER(_LastInput),)
_user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
FIRST_VIEW_HINT = '未确认切换后的棋盘（可能被客户端拦截后台点击或窗口遮挡），可手动点击对手头像完成侦察'


def _last_input():
    info = _LastInput(ctypes.sizeof(_LastInput))
    if not _user32.GetLastInputInfo(ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return info.tick


def _click_row(window, player, x):
    # Client coordinates keep the switch confined to the verified game window.
    point = round(window.width * x) | (round(window.height * player.y) << 16)
    for message, buttons in ((0x0201, 1), (0x0202, 0)):
        if not _user32.PostMessageW(window.window_id, message, buttons, point):
            raise ctypes.WinError(ctypes.get_last_error())


def _arena(image):
    x0, y0, x1, y1 = BOARD.px(image)
    return image[y0:y1:12, x0:x1:12].astype(np.int16)


def capture_views(capture, state, own, targets, region, stopped):
    if not targets:
        return {}, '等待识别到可巡看的对手'
    frames = {}
    players = [player for player in state.players if player.y is not None]
    input_tick = _last_input()
    initial, window = capture.grab(timeout_s=.4)
    if abs(window.width / window.height - 16 / 9) > .10:
        return {}, '快扫需要 16:9 游戏窗口'
    if (view := viewed_player(initial, players)) and not view.is_self:
        return {}, '请先回到自己的棋盘'
    x = region.x + region.w + .01
    deadline = perf_counter() + min(4.2, state.timer - 4)
    previous = initial
    switched = False
    cancelled = lambda: stopped() or _last_input() != input_tick

    def read_player(player, limit, before):
        while perf_counter() < limit and not cancelled():
            shot, current = capture.grab(timeout_s=min(.25, max(.01, limit - perf_counter())))
            if current != window:
                raise CaptureError('窗口位置已变动，侦察已停止')
            view = viewed_player(shot, players)
            if ((view is player or player.is_self and view is None) and has_visible_content(shot)
                    and float(np.abs(_arena(shot) - _arena(before)).mean()) >= 3.
                    and pc_bars(shot, BOARD)):
                return shot
        return None

    error = ''
    try:
        for seat, player in targets:
            if cancelled() or perf_counter() + .25 >= deadline:
                break
            _click_row(window, player, x)
            switched = True
            shot = read_player(player, min(deadline, perf_counter() + .6), previous)
            if shot is None:
                error = '未确认切换后的棋盘，已结束快扫' if frames else FIRST_VIEW_HINT
                break
            frames[seat] = shot
            previous = shot
    except CaptureError as exc:
        error = f'{FIRST_VIEW_HINT}。{exc}' if switched and not frames else str(exc)
    finally:
        if switched and not cancelled():
            _click_row(window, own, x)
            try:
                returned = read_player(own, perf_counter() + .6, previous)
            except CaptureError:
                returned = None
            if returned is None:
                return_error = '未确认已返场，请检查当前视角'
                error = f'{error}。{return_error}' if error else return_error
    return frames, '玩家接手，已停止侦察' if cancelled() else error
