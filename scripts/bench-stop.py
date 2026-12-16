import os
import subprocess as sp
import sys
import time
from pathlib import Path

import Quartz as q

from localdive.vision.control import KEYS, foreground

if sys.argv[1:] != ["--live-fixture"]:
    sys.exit("Start Dive and pass --live-fixture to exercise double Escape.")
launcher = str(Path("build/LocalDiveVision.app/Contents/MacOS/LocalDiveVision").resolve())
pid = int(
    sp.check_output(
        [
            "pgrep",
            "-P",
            sp.check_output(["pgrep", "-f", f"^{launcher}( |$)"], text=True).strip(),
            "-f",
            " -m localdive.vision$",
        ],
        text=True,
    ).strip()
)


def alive():
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def focus():
    q.CFRunLoopRunInMode(q.kCFRunLoopDefaultMode, 0.02, False)
    return foreground()[1] == fixture.pid and fixture.poll() is None


fixture = sp.Popen([sys.executable, "tests/fixtures/vision_button.py", "--static"])
try:
    for _ in range(50):
        if focus():
            break
        time.sleep(0.05)
    if not focus() or not alive():
        sys.exit("Lost fixture focus or assistant stopped.")
    for i in range(2):
        if not focus() or not alive():
            sys.exit("Lost fixture focus or assistant stopped.")
        t = time.monotonic()
        for down in [True, False]:
            q.CGEventPost(
                q.kCGHIDEventTap, q.CGEventCreateKeyboardEvent(None, KEYS["escape"], down)
            )
        if i == 0:
            time.sleep(0.15)
    for _ in range(400):
        if not alive():
            break
        time.sleep(0.01)
    print("exited", not alive(), "seconds after second Escape", time.monotonic() - t)
    if alive():
        sys.exit("Assistant did not exit in time.")
finally:
    fixture.terminate()
    fixture.wait()
