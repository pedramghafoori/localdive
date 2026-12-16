"""No posted input unless explicitly running the isolated macOS fixture."""

import os
import queue
import selectors
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("Quartz")
from localdive.vision import control as mac  # noqa: E402


@pytest.fixture
def controls(monkeypatch):
    instance = mac.Control(Mock(), Mock(), Mock())
    instance._tap = object()
    monkeypatch.setattr(mac, "foreground", lambda: ("Fixture", 9))
    monkeypatch.setattr(mac.q, "CGEventTapIsEnabled", lambda tap: True)
    monkeypatch.setattr(mac.q, "CGEventSourceFlagsState", lambda state: 0)
    monkeypatch.setattr(mac.q, "CGEventPost", Mock(side_effect=AssertionError))
    monkeypatch.setattr(mac.subprocess, "run", Mock(side_effect=AssertionError))
    return instance


@pytest.mark.parametrize(
    "action",
    [
        {"kind": "open", "app": "Terminal"},
        {"kind": "key", "key": "enter"},
        {"kind": "type", "text": "abc"},
        {"kind": "click", "x": False, "y": 42},
        {"kind": "scroll", "direction": "diagonal"},
    ],
)
def test_disallowed(controls, action):
    with pytest.raises(ValueError):
        controls.execute(action, lambda: True, True)


@pytest.mark.parametrize("kind", ["key", "click"])
def test_needs_confirmation(controls, kind):
    with pytest.raises(PermissionError):
        controls.execute(dict(kind=kind), lambda: True)


def test_change_before_dispatch(controls):
    checks = iter([True, False])
    with pytest.raises(RuntimeError, match="changed"):
        controls.execute(dict(kind="key", key="tab"), lambda: next(checks), True)


def test_human_priority(controls):
    q = mac.q

    def interrupt():
        controls._event(None, q.kCGEventMouseMoved, q.CGEventCreate(None), None)
        return True

    with pytest.raises(RuntimeError, match="changed"):
        controls.execute(dict(kind="key", key="tab"), interrupt, True)
    controls._on_input.assert_called_once()


def test_double_escape_and_own_events(controls):
    q = mac.q
    event = q.CGEventCreateKeyboardEvent(controls._source, 53, True)
    controls._event(None, q.kCGEventKeyDown, event, None)
    controls._on_input.assert_not_called()
    event = q.CGEventCreateKeyboardEvent(None, 53, True)
    controls._event(None, q.kCGEventKeyDown, event, None)
    controls._on_input.assert_called_once()
    controls._event(None, q.kCGEventKeyDown, event, None)
    controls._on_stop.assert_called_once()
    assert controls._kill.stopped


def test_confirm_key(controls, monkeypatch):
    q = mac.q
    event = q.CGEventCreateKeyboardEvent(None, 100, True)
    read = q.CGEventGetIntegerValueField
    monkeypatch.setattr(
        q,
        "CGEventGetIntegerValueField",
        lambda e, k: 0 if k == q.kCGEventSourceUnixProcessID else read(e, k),
    )
    q.CGEventSetFlags(event, 0)
    assert controls._event(None, q.kCGEventKeyDown, event, None) is None
    controls._on_confirm.assert_called_once()
    controls._on_input.assert_not_called()


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("VISION_LIVE_BUTTON") != "1", reason="requires a local desktop")
def test_live_button():
    """Time actual dispatch through receipt of a local AppKit button callback."""
    from localdive.vision.feed import Vision

    hits = queue.Queue()

    def change(frame, selected):
        if not frame.changed or frame.display != mac.q.CGMainDisplayID():
            return
        px = int(x * frame.image.width / frame.logical_width)
        py = int((y + 42) * frame.image.height / frame.logical_height)
        r, g, b = frame.image.getpixel((px, py))
        if abs(r - b) > 100:
            hits.put((r > b, time.monotonic()))

    control = mac.Control(Mock(), Mock())
    vision = Vision(semantic=False, on_frame=change)
    fixture = Path(__file__).parent / "fixtures" / "vision_button.py"
    process = subprocess.Popen([sys.executable, str(fixture)], stdout=subprocess.PIPE, bufsize=0)

    def valid():
        return mac.foreground()[1] == process.pid and process.poll() is None

    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            control.start()
            for _ in range(50):
                mac.q.CFRunLoopRunInMode(mac.q.kCFRunLoopDefaultMode, 0.01, False)
                if valid() and "Counter" in control.targets():
                    break
                time.sleep(0.1)
            assert valid()
            x, y = control._targets()["Counter"]
            vision.start()
            for action in [dict(kind="click", target="Counter"), dict(kind="click", x=x, y=y)]:
                durations = []
                for _ in range(10):
                    assert valid()
                    assert selector.select(4), vision.error
                    start, color = process.stdout.readline().split()
                    start = float(start)
                    while True:
                        red, detected = hits.get(timeout=1)
                        if red == (color == b"red") and detected >= start:
                            break
                    control.execute(action, valid, True)
                    assert selector.select(2) and process.stdout.readline().strip() == b"pressed"
                    end = time.monotonic()
                    durations.append([round((t - start) * 1000, 2) for t in (detected, end)])
                print("AX" if "target" in action else "coordinate", durations)
    finally:
        vision.stop()
        control.stop()
        process.terminate()
        process.wait(timeout=3)


def test_navigation_exemption_is_narrow(monkeypatch):
    monkeypatch.setattr(mac, "focused", lambda: object())
    monkeypatch.setattr(mac, "_attribute", lambda _, key: "AXWebArea" if key == "AXRole" else False)
    assert mac.navigation({"kind": "key", "key": "tab"})
    assert not mac.navigation({"kind": "key", "key": "escape"})
    assert not mac.navigation({"kind": "click", "target": "Delete"})
    monkeypatch.setattr(mac, "_attribute", lambda _, key: "AXTextField")
    assert not mac.navigation({"kind": "key", "key": "tab"})
