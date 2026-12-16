"""Main-thread, nonactivating feedback. No history of partial transcripts."""

import time
from collections import deque

import AppKit as a


class Indicator:
    def __init__(self):
        self.events = deque(maxlen=1)
        self.deadline = 0
        app = a.NSApplication.sharedApplication()
        app.setActivationPolicy_(a.NSApplicationActivationPolicyAccessory)
        self.panel = panel = a.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (374, 52)),
            a.NSWindowStyleMaskNonactivatingPanel | a.NSWindowStyleMaskBorderless,
            a.NSBackingStoreBuffered,
            False,
        )
        panel.setOpaque_(False)
        panel.setBackgroundColor_(a.NSColor.clearColor())
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setLevel_(a.NSFloatingWindowLevel)
        panel.setCollectionBehavior_(
            a.NSWindowCollectionBehaviorCanJoinAllSpaces
            | a.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        view = panel.contentView()
        view.setWantsLayer_(True)
        view.layer().setCornerRadius_(18)
        view.layer().setBackgroundColor_(a.NSColor.colorWithWhite_alpha_(0.09, 0.94).CGColor())
        self.label = label = a.NSTextField.labelWithString_("")
        label.setFrame_(((16, 15), (342, 22)))
        label.setFont_(a.NSFont.systemFontOfSize_weight_(15, a.NSFontWeightMedium))
        label.setTextColor_(a.NSColor.whiteColor())
        label.setLineBreakMode_(a.NSLineBreakByTruncatingHead)
        view.addSubview_(label)

    def update(self):
        message = self.events.popleft() if self.events else None
        if message is not None:
            if message.startswith(
                (
                    "Hearing ",
                    "Listening •",
                    "Working •",
                    "Paused",
                    "Checking result",
                    "Loading local",
                    "Didn't catch",
                    "Speech interrupted",
                    "Audio interrupted",
                    "Cannot speak",
                    "Cancelled",
                )
            ):
                screen = a.NSScreen.mainScreen()
                if not screen:
                    return
                rect = screen.visibleFrame()
                self.panel.setFrameOrigin_(
                    (rect.origin.x + (rect.size.width - 374) / 2, rect.origin.y + 24)
                )
                self.label.setStringValue_("●  " + message[-96:])
                self.panel.orderFrontRegardless()
                self.deadline = time.monotonic() + (3 if message.startswith("Hearing") else 12)
            else:
                self.deadline = 0
        if self.panel.isVisible() and time.monotonic() >= self.deadline:
            self.panel.orderOut_(None)
            self.label.setStringValue_("")
