"""Runtime resource figures for the Windows recognition process."""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from time import perf_counter, process_time

kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
psapi = ctypes.WinDLL('psapi', use_last_error=True)
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.GetPriorityClass.argtypes = (wintypes.HANDLE,)
kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)


class MemoryCounters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in
        ('peak_ws', 'ws', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile', 'private')
    ]


psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)


class WinPerformance:
    def __init__(self):
        self.process = kernel32.GetCurrentProcess()
        self.priority = None
        self._stamp = perf_counter(), process_time()
        self._cpu_count = os.cpu_count() or 1

    def start(self):
        priority = kernel32.GetPriorityClass(self.process)
        if priority and kernel32.SetPriorityClass(self.process, 0x4000):
            self.priority = priority
        self._stamp = perf_counter(), process_time()

    def stop(self):
        if self.priority is not None:
            kernel32.SetPriorityClass(self.process, self.priority)
            self.priority = None

    def read(self):
        now = perf_counter(), process_time()
        since, cpu_since = self._stamp
        self._stamp = now
        memory = MemoryCounters()
        memory.cb = ctypes.sizeof(memory)
        rss = round(memory.ws / 1024**2, 1) if psapi.GetProcessMemoryInfo(self.process, ctypes.byref(memory), memory.cb) else None
        return {'cpu_pct': round((now[1] - cpu_since) / (now[0] - since) / self._cpu_count * 100, 2),
                'rss_mib': rss}
