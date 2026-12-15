import sys
import time

import AppKit as a

app = a.NSApplication.sharedApplication()
app.setActivationPolicy_(a.NSApplicationActivationPolicyRegular)


class Counter(a.NSObject):
    red = False

    def tick_(self, timer):
        self.red = not self.red
        print(time.monotonic(), "red" if self.red else "blue", flush=True)
        w.setBackgroundColor_(a.NSColor.redColor() if self.red else a.NSColor.blueColor())

    def count_(self, sender):
        print("pressed", flush=True)


counter = Counter.alloc().init()
w = a.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
    ((300, 300), (300, 120)), a.NSWindowStyleMaskTitled, a.NSBackingStoreBuffered, False
)
w.setTitle_("LocalDive test")
b = a.NSButton.buttonWithTitle_target_action_("Counter", counter, "count:")
b.setFrame_(((30, 30), (220, 60)))
w.contentView().addSubview_(b)
w.makeKeyAndOrderFront_(None)
app.activateIgnoringOtherApps_(True)
if "--static" not in sys.argv:
    a.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        0.55, counter, "tick:", None, True
    )
app.run()
