"""A closed set of Mac actions guarded by a session event tap and live AX hit tests."""

from __future__ import annotations

import secrets
import subprocess
from collections import Counter
from collections.abc import Callable
from threading import Event, Thread

import ApplicationServices as ax
import objc
import Quartz as q
from AppKit import NSWorkspace

from localdive.a11y.ax import AxSource
from localdive.a11y.base import clean_name
from localdive.safety.killswitch import KillSwitch

APPS = {
    name: f"/System/Applications/{name}.app"
    for name in ("Calculator", "TextEdit", "Notes", "Calendar")
}
APPS.update(Finder="/System/Library/CoreServices/Finder.app", Safari="/Applications/Safari.app")
KEYS = {"left": 123, "right": 124, "up": 126, "down": 125, "tab": 48, "escape": 53}
_F8 = 100
_MODIFIERS = (
    q.kCGEventFlagMaskCommand
    | q.kCGEventFlagMaskControl
    | q.kCGEventFlagMaskAlternate
    | q.kCGEventFlagMaskShift
)
_MASK = sum(
    q.CGEventMaskBit(t)
    for t in (
        q.kCGEventMouseMoved,
        q.kCGEventLeftMouseDown,
        q.kCGEventRightMouseDown,
        q.kCGEventOtherMouseDown,
        q.kCGEventLeftMouseDragged,
        q.kCGEventRightMouseDragged,
        q.kCGEventOtherMouseDragged,
        q.kCGEventScrollWheel,
        q.kCGEventKeyDown,
        q.kCGEventKeyUp,
        q.kCGEventFlagsChanged,
    )
)


def foreground() -> tuple[str, int]:
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        raise RuntimeError("Bring the target app to the front and try again.")
    return str(app.localizedName()), int(app.processIdentifier())


def _hit(point, pid):
    error, _, count = q.CGGetDisplaysWithPoint(point, 1, None, None)
    if error or not count:
        raise ValueError("Target is outside the connected displays.")
    error, element = ax.AXUIElementCopyElementAtPosition(
        ax.AXUIElementCreateSystemWide(), *point, None
    )
    if error or ax.AXUIElementGetPid(element, None) != (0, pid):
        raise RuntimeError("Target is covered or belongs to another app. Try again.")
    return element


def _attribute(element, name):
    error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    return None if error else value


def focused():
    return _attribute(ax.AXUIElementCreateSystemWide(), "AXFocusedUIElement")


def navigation(action):
    """Only explicit Tab navigation in a read-only browsing context is exempt."""
    if action != {"kind": "key", "key": "tab"}:
        return False
    element = focused()
    return bool(
        element
        and _attribute(element, "AXRole")
        in {"AXWebArea", "AXGroup", "AXScrollArea", "AXList", "AXTable", "AXOutline", "AXLink"}
        and not _attribute(element, "AXEditable")
    )


class Control:
    def __init__(self, on_input, on_stop, on_confirm=None, on_motion=None):
        self._on_motion = on_motion
        self._on_input, self._on_stop, self._on_confirm = on_input, on_stop, on_confirm
        self._kill = KillSwitch()
        self._tag = secrets.randbits(60) + 1
        self._source = q.CGEventSourceCreate(q.kCGEventSourceStatePrivate)
        q.CGEventSourceSetUserData(self._source, self._tag)
        self._ready = Event()
        self._loop = self._thread = self._tap = None
        self._swallow = False
        self._generation = 0

    def start(self):
        if self._thread and self._thread.is_alive():
            raise RuntimeError("Input monitor already running.")
        if not ax.AXIsProcessTrusted():
            raise RuntimeError("Enable Accessibility in Privacy & Security, then restart.")
        self._kill.reset()
        self._ready.clear()
        self._thread = Thread(target=self._listen, daemon=True, name="vision-input")
        self._thread.start()
        if not self._ready.wait(3) or self._tap is None:
            self.stop()
            raise RuntimeError("Enable Input Monitoring and Accessibility, then restart.")

    def stop(self):
        self._kill.stop()
        if self._loop is not None:
            q.CFRunLoopStop(self._loop)

    def _listen(self):
        with objc.autorelease_pool():
            try:
                self._tap = q.CGEventTapCreate(
                    q.kCGSessionEventTap,
                    q.kCGHeadInsertEventTap,
                    q.kCGEventTapOptionDefault,
                    _MASK,
                    self._event,
                    None,
                )
                if self._tap is None:
                    return
                self._loop = q.CFRunLoopGetCurrent()
                source = q.CFMachPortCreateRunLoopSource(None, self._tap, 0)
                q.CFRunLoopAddSource(self._loop, source, q.kCFRunLoopDefaultMode)
                q.CGEventTapEnable(self._tap, True)
                self._ready.set()
                if not self._kill.stopped:
                    q.CFRunLoopRun()
            finally:
                if self._tap is not None:
                    q.CFMachPortInvalidate(self._tap)
                self._tap = self._loop = None
                self._ready.set()
                if not self._kill.stopped:
                    self._kill.stop()
                    self._on_stop()

    def _event(self, proxy, kind, event, context):
        # Callbacks must only signal cancellation or enqueue work, never block the tap.
        try:
            if kind in (q.kCGEventTapDisabledByTimeout, q.kCGEventTapDisabledByUserInput):
                self.stop()
                self._on_stop()
                return event
            field = q.CGEventGetIntegerValueField
            if field(event, q.kCGEventSourceUserData) == self._tag:
                return event
            if kind in (q.kCGEventKeyDown, q.kCGEventKeyUp):
                code = field(event, q.kCGKeyboardEventKeycode)
                repeat = field(event, q.kCGKeyboardEventAutorepeat)
                if code == _F8 and self._on_confirm:
                    if kind == q.kCGEventKeyUp and self._swallow:
                        self._swallow = False
                        return None
                    if kind == q.kCGEventKeyDown:
                        physical = field(event, q.kCGEventSourceUnixProcessID) == 0
                        if physical and not repeat and not q.CGEventGetFlags(event) & _MODIFIERS:
                            self._swallow = self._on_confirm() is not False
                        if self._swallow:
                            return None
                if kind == q.kCGEventKeyUp:
                    return event
                if code == KEYS["escape"] and not repeat and self._kill.escape():
                    self.stop()
                    self._on_stop()
                    return event
            if kind == q.kCGEventMouseMoved and self._on_motion:
                self._generation += 1
                self._on_motion(
                    field(event, q.kCGMouseEventDeltaX), field(event, q.kCGMouseEventDeltaY)
                )
                return event
            # Fn may be needed to produce F8 on laptop keyboards.
            if kind != q.kCGEventFlagsChanged or q.CGEventGetFlags(event) & _MODIFIERS:
                self._generation += 1
                self._on_input()
        except Exception:
            self.stop()
            self._on_stop()
        return event

    def _targets(self):
        snapshot = AxSource().snapshot(timeout_s=0.5)
        items = [e for e in snapshot.elements if e.enabled and e.name]
        counts = Counter(e.name for e in items)
        return {e.name: e.center for e in items if counts[e.name] == 1}

    def targets(self) -> list[str]:
        return list(self._targets())

    def execute(self, action: dict, valid: Callable[[], bool], confirmed=False) -> str:
        generation = self._generation
        app, pid = foreground()

        def check():
            self._kill.check()
            if not self._tap or not q.CGEventTapIsEnabled(self._tap):
                raise RuntimeError("Input monitoring stopped. Restart before trying again.")
            if q.CGEventSourceFlagsState(q.kCGEventSourceStateHIDSystemState) & _MODIFIERS:
                raise RuntimeError("Release the modifier keys and try again.")
            if foreground()[1] != pid or not valid() or generation != self._generation:
                raise RuntimeError("Desktop changed. Repeat your instruction.")
            self._kill.check()

        check()
        kind = action.get("kind")
        if kind in ("key", "click") and confirmed is not True and not navigation(action):
            raise PermissionError("Confirm this action first.")
        if kind == "open" and action.get("app") in APPS:
            name = action["app"]
            check()
            subprocess.run(["/usr/bin/open", APPS[name]], check=True, timeout=5)
            return f"Requested {name}."
        if kind == "key" and action.get("key") in KEYS:
            events = [
                q.CGEventCreateKeyboardEvent(self._source, KEYS[action["key"]], down)
                for down in (True, False)
            ]
        elif kind == "scroll" and action.get("direction") in ("up", "down"):
            point = tuple(q.CGEventGetLocation(q.CGEventCreate(None)))
            _hit(point, pid)
            delta = 5 if action["direction"] == "up" else -5
            events = [
                q.CGEventCreateScrollWheelEvent(self._source, q.kCGScrollEventUnitLine, 1, delta)
            ]
            q.CGEventSetLocation(events[0], point)
        elif kind == "click":
            if action.get("target"):
                target = action["target"]
                point = self._targets().get(target)
                if not point:
                    raise ValueError("Target missing or ambiguous. Try a more specific request.")
                element = _hit(point, pid)
                label = clean_name(_attribute(element, "AXTitle")) or clean_name(
                    _attribute(element, "AXDescription")
                )
                if label != target or not _attribute(element, "AXEnabled"):
                    raise RuntimeError("The named control moved or is disabled. Try again.")
                check()
                if ax.AXUIElementPerformAction(element, "AXPress"):
                    raise RuntimeError(
                        "Mac did not confirm the press. Check the app before retrying."
                    )
                return f"Pressed {target} in {app}."
            point = action.get("x"), action.get("y")
            if not all(type(v) is int and abs(v) < 2**24 for v in point):
                raise ValueError("Expected integer screen coordinates.")
            _hit(point, pid)
            events = [
                q.CGEventCreateMouseEvent(self._source, t, point, q.kCGMouseButtonLeft)
                for t in (q.kCGEventLeftMouseDown, q.kCGEventLeftMouseUp)
            ]
        else:
            raise ValueError("Unsupported action. Try opening Calculator or scrolling down.")
        for event in events:
            q.CGEventSetFlags(event, 0)
        check()
        # Always send the matching release to avoid a stuck key or mouse button.
        for event in events:
            q.CGEventPost(q.kCGSessionEventTap, event)
        return f"Sent {kind} to {app}."
