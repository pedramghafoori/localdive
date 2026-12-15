"""Ask the live planner about a notification absent from the last replay frame."""
import time

from localdive.vision.assistant import plan
from localdive.vision.feed import Vision

feed = Vision(replay=150).start()
try:
    if not feed.done.wait(10) or feed.error:
        raise RuntimeError(feed.error or "Replay timed out")
    time.sleep(1)
    history = feed.summary()
    start = time.monotonic()
    reply = plan(
        "What did the brief notification say before it disappeared?",
        feed.latest(),
        history,
        [],
        [],
    )
    print(reply, "seconds", round(time.monotonic() - start, 3))
    if reply["kind"] != "answer" or "records saved" not in reply["text"].lower():
        raise RuntimeError("No exact recall of the transient message")
finally:
    feed.stop()
