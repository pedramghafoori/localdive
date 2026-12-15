import base64
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from localdive.interfaces import Shot


@dataclass(frozen=True)
class WindowInfo:
    title: str = ""
    app: str = ""


def enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    import ctypes

    with suppress(AttributeError, OSError):
        ctypes.windll.shcore.SetProcessDpiAwareness(2)


def _cursor_position() -> tuple[int, int]:
    from pynput.mouse import Controller

    x, y = Controller().position
    return round(x), round(y)


def downscale(image: Image.Image, max_side: int = 1280) -> tuple[Image.Image, float]:
    if max_side < 1:
        raise ValueError("max_side must be positive")
    largest = max(image.size)
    factor = min(1.0, max_side / largest)
    if factor == 1.0:
        return image.copy(), factor
    size = tuple(max(1, round(side * factor)) for side in image.size)
    return image.resize(size, Image.Resampling.LANCZOS), factor


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def png_base64(image: Image.Image) -> str:
    return base64.b64encode(png_bytes(image)).decode("ascii")


class MSSScreen:
    def __init__(
        self,
        backend: Any | None = None,
        cursor: Callable[[], tuple[int, int]] | None = None,
    ) -> None:
        enable_dpi_awareness()
        self._backend = backend
        self._cursor = cursor or _cursor_position

    @property
    def backend(self) -> Any:
        if self._backend is None:
            import mss

            self._backend = mss.mss()
        return self._backend

    def capture(self, monitor: int | None = None) -> Shot:
        monitors = self.backend.monitors
        if len(monitors) < 2:
            raise RuntimeError("No monitor is available for capture")
        selected = monitor if monitor is not None else self._monitor_under_cursor(monitors)
        if selected < 1 or selected >= len(monitors):
            raise ValueError(f"Monitor must be between 1 and {len(monitors) - 1}")
        area = monitors[selected]
        captured = self.backend.grab(area)
        image = Image.frombytes(
            "RGB",
            (captured.width, captured.height),
            captured.rgb,
        )
        scale = captured.width / area["width"]
        origin = (round(area["left"] * scale), round(area["top"] * scale))
        return Shot(image=image, monitor=selected, origin=origin, scale=scale)

    def _monitor_under_cursor(self, monitors: list[dict[str, int]]) -> int:
        try:
            x, y = self._cursor()
        except Exception:
            return 1
        for index, area in enumerate(monitors[1:], start=1):
            if (
                area["left"] <= x < area["left"] + area["width"]
                and area["top"] <= y < area["top"] + area["height"]
            ):
                return index
        return 1


def active_window() -> WindowInfo:
    try:
        if sys.platform == "win32":
            return _windows_active_window()
        if sys.platform == "darwin":
            return _macos_active_window()
        return _linux_active_window()
    except Exception:
        return WindowInfo()


def _windows_active_window() -> WindowInfo:
    import ctypes

    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return WindowInfo()
    length = user32.GetWindowTextLengthW(hwnd)
    title_buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, title_buffer, length + 1)
    path_buffer = ctypes.create_unicode_buffer(1024)
    user32.GetWindowModuleFileNameW(hwnd, path_buffer, len(path_buffer))
    return WindowInfo(title=title_buffer.value, app=Path(path_buffer.value).stem)


def _macos_active_window() -> WindowInfo:
    from AppKit import NSWorkspace
    from Quartz import (
        CGWindowListCopyWindowInfo,
        kCGNullWindowID,
        kCGWindowListExcludeDesktopElements,
        kCGWindowListOptionOnScreenOnly,
    )

    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return WindowInfo()
    options = kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements
    windows = CGWindowListCopyWindowInfo(options, kCGNullWindowID) or []
    title = ""
    for window in windows:
        if window.get("kCGWindowOwnerPID") == app.processIdentifier() and window.get(
            "kCGWindowLayer"
        ) == 0:
            title = str(window.get("kCGWindowName", ""))
            if title:
                break
    return WindowInfo(title=title, app=str(app.localizedName() or ""))


def _linux_active_window() -> WindowInfo:
    if shutil.which("xprop") is None:
        return WindowInfo()
    root = subprocess.run(
        ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
        capture_output=True,
        text=True,
        timeout=1,
        check=False,
    )
    match = re.search(r"window id # (0x[0-9a-fA-F]+)", root.stdout)
    if match is None:
        return WindowInfo()
    details = subprocess.run(
        ["xprop", "-id", match.group(1), "WM_NAME", "WM_CLASS"],
        capture_output=True,
        text=True,
        timeout=1,
        check=False,
    )
    title_match = re.search(r'WM_NAME\([^)]*\) = "((?:[^"\\]|\\.)*)"', details.stdout)
    if title_match is None:
        title_match = re.search(r'WM_NAME = "((?:[^"\\]|\\.)*)"', details.stdout)
    classes = re.search(r'WM_CLASS\([^)]*\) = (.+)', details.stdout)
    app = ""
    if classes:
        names = re.findall(r'"((?:[^"\\]|\\.)*)"', classes.group(1))
        if names:
            app = names[-1]
    return WindowInfo(
        title=title_match.group(1) if title_match else "",
        app=app,
    )


enable_dpi_awareness()
