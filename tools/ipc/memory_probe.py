"""Opt-in Windows process samples at the existing IPC solver phase boundaries."""


def memory_marks():
    import os
    if os.name != "nt" or os.environ.get("KTF_IPC_MEMORY_PROBE") != "1":
        return None, None, None

    import ctypes as c
    from ctypes import wintypes

    class Counters(c.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, c.c_size_t) for name in ("peak_working_set", "working_set",
                "peak_paged_pool", "paged_pool", "peak_nonpaged_pool", "nonpaged_pool",
                "pagefile", "peak_pagefile", "private_commit")
        ]

    query = c.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, c.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    current = c.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    process = current()
    counters = Counters()
    counters.cb = c.sizeof(counters)
    data = {}
    high_water_marks = []

    def mark(stage):
        if query(process, c.byref(counters), counters.cb):
            peak = data.setdefault(stage, [0, 0, 0])
            peak[0] = max(peak[0], counters.working_set)
            peak[1] = max(peak[1], counters.private_commit)
            peak[2] = max(peak[2], counters.peak_working_set)
            if not high_water_marks or high_water_marks[-1][1] < counters.peak_working_set:
                high_water_marks.append([stage, counters.peak_working_set])

    return mark, data, high_water_marks
