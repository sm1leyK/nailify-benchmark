"""A Windows job that terminates the worker tree when its handle closes."""
import ctypes
from ctypes import wintypes


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IOCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IOCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _checked(result, _function, _args):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


class WindowsJob:
    def __init__(self, pid):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)

        def bind(name, restype, *argtypes):
            function = getattr(kernel, name)
            function.restype = restype
            function.argtypes = argtypes
            function.errcheck = _checked
            return function

        handle, dword, boolean = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL
        create_job = bind("CreateJobObjectW", handle, ctypes.c_void_p, wintypes.LPCWSTR)
        configure = bind("SetInformationJobObject", boolean, handle, ctypes.c_int, ctypes.c_void_p, dword)
        open_process = bind("OpenProcess", handle, dword, boolean, dword)
        assign = bind("AssignProcessToJobObject", boolean, handle, handle)
        self._close = bind("CloseHandle", boolean, handle)
        self._handle = create_job(None, None)
        try:
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
            configure(self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            process = open_process(0x0100 | 0x0001, False, pid)  # SET_QUOTA | TERMINATE
            try:
                assign(self._handle, process)
            finally:
                self._close(process)
        except OSError:
            self.close()
            raise

    def close(self):
        if self._handle is not None:
            self._close(self._handle)
            self._handle = None
