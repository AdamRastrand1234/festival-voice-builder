"""Use the Windows Common Item Dialog in folder-selection mode."""

import ctypes
from ctypes import wintypes
from uuid import UUID

POINTER = ctypes.c_void_p
HRESULT = ctypes.c_long
OUT_POINTER = ctypes.POINTER(POINTER)
FLAGS = wintypes.DWORD


def checked(result):
    if result < 0:
        raise OSError(f"Windows folder dialog error 0x{result & 0xFFFFFFFF:08X}.")


def method(interface, index, return_type, *argument_types):
    table = ctypes.cast(interface, ctypes.POINTER(ctypes.POINTER(POINTER))).contents
    entry = ctypes.WINFUNCTYPE(return_type, POINTER, *argument_types)(table[index])
    return lambda *arguments: entry(interface, *arguments)


def folder():
    ole = ctypes.windll.ole32
    user = ctypes.windll.user32
    user.GetForegroundWindow.restype = wintypes.HWND
    user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    ole.CoCreateInstance.argtypes = [POINTER, POINTER, FLAGS, POINTER, OUT_POINTER]
    ole.CoTaskMemFree.argtypes = [POINTER]
    file_open_dialog = (ctypes.c_byte * 16).from_buffer_copy(UUID("dc1c5a9c-e88a-4dde-a5a1-60f82a20aef7").bytes_le)
    interface_id = (ctypes.c_byte * 16).from_buffer_copy(UUID("d57c7288-d4ad-4768-be02-9d969532d960").bytes_le)
    instance, item, path = POINTER(), POINTER(), POINTER()
    checked(ole.CoInitializeEx(None, 2))  # COINIT_APARTMENTTHREADED
    try:
        checked(ole.CoCreateInstance(ctypes.byref(file_open_dialog), None, 1, ctypes.byref(interface_id),
                                     ctypes.byref(instance)))
        options = FLAGS()
        # Interface slots follow IUnknown, IModalWindow and IFileDialog in the Windows SDK.
        checked(method(instance, 10, HRESULT, ctypes.POINTER(FLAGS))(ctypes.byref(options)))
        checked(method(instance, 9, HRESULT, FLAGS)(options.value | 0x20 | 0x40))  # PICKFOLDERS, FORCEFILESYSTEM
        checked(method(instance, 17, HRESULT, wintypes.LPCWSTR)("Choose Output Folder"))
        window = user.GetForegroundWindow()
        class_name = ctypes.create_unicode_buffer(256)
        user.GetClassNameW(window, class_name, len(class_name))
        owner = window if class_name.value.startswith(("Chrome_WidgetWin_", "MozillaWindowClass")) else None
        result = method(instance, 3, HRESULT, wintypes.HWND)(owner)
        if result & 0xFFFFFFFF == 0x800704C7:  # ERROR_CANCELLED
            return ""
        checked(result)
        checked(method(instance, 20, HRESULT, OUT_POINTER)(ctypes.byref(item)))
        checked(method(item, 5, HRESULT, FLAGS, OUT_POINTER)(0x80058000, ctypes.byref(path)))  # SIGDN_FILESYSPATH
        return ctypes.wstring_at(path)
    finally:
        if path:
            ole.CoTaskMemFree(path)
        for interface in (item, instance):
            if interface:
                method(interface, 2, wintypes.ULONG)()
        ole.CoUninitialize()


if __name__ == "__main__":
    if selected := folder():
        print(selected)
