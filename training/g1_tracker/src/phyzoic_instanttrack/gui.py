"""Own-process GUI visibility for Windows external-host launches."""
import ctypes
from ctypes import wintypes
import os


def reveal_host_window():
    user = ctypes.WinDLL('user32', use_last_error=True)
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user.IsWindowVisible.argtypes = [wintypes.HWND]
    user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user.GetAncestor.restype = wintypes.HWND
    user.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    windows = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(handle, _):
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        if pid.value != os.getpid():
            return True
        title = ctypes.create_unicode_buffer(1024)
        rect = wintypes.RECT()
        user.GetWindowTextW(handle, title, len(title))
        if 'phyzoic' in title.value.lower() and user.GetWindowRect(handle, ctypes.byref(rect)):
            windows.append(((rect.right - rect.left) * (rect.bottom - rect.top), handle, title.value))
        return True

    user.EnumWindows(visit, 0)
    if not windows:
        return None, dict(found=False)
    _, handle, title = max(windows)
    # Launchers may inherit SW_HIDE from a background shell. Show only the
    # simulator window owned by this process, without requesting foreground focus.
    user.ShowWindow(handle, 4)
    # The first ShowWindow can itself be overridden by STARTUPINFO's SW_HIDE.
    user.ShowWindow(handle, 4)
    ctypes.set_last_error(0)
    positioned = user.SetWindowPos(handle, None, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0040)
    error = ctypes.get_last_error()
    root = user.GetAncestor(handle, 2)
    root_pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(root, ctypes.byref(root_pid))
    if root and root != handle and root_pid.value == os.getpid():
        user.ShowWindow(root, 4)
        user.SetWindowPos(root, None, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0040)
    return handle, dict(found=True, title=title, visible=bool(user.IsWindowVisible(handle)),
                        show_window_succeeded=bool(positioned), win32_error=error,
                        visible_style=bool(user.GetWindowLongPtrW(handle, -16) & 0x10000000),
                        has_distinct_root=root != handle)
