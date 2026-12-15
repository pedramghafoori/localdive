"""Controlled two-button prediction task. Never sends desktop input."""

import statistics
import time

from PIL import Image, ImageDraw, ImageFont

from localdive.vision.assistant import ground, plan
from localdive.vision.feed import Frame


def fixture(i):
    image = Image.new("RGB", (900, 600), "#efefef")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    left = 60 + (i % 3) * 70
    y = 70 + i % 4 * 100
    for x, label in [(left, "Continue"), (left + 360, "Cancel")]:
        draw.rounded_rectangle((x, y, x + 205, y + 60), 10, "#165ac9")
        draw.text((x + 103, y + 30), label, font=font, fill="white", anchor="mm")
    return Frame(image, 1, 1, time.monotonic(), 0, 0, 900, 600, None), left, y


if __name__ == "__main__":
    import sys

    times = []
    for i in range(10):
        frame, x, y = fixture(i)
        start = time.monotonic()
        if "--plan" in sys.argv:
            a = plan("Select Continue", frame, "", [], ["Continue", "Cancel"])
            correct = a.get("kind") == "click" and a.get("target") == "Continue"
        else:
            a = ground(frame, "Continue", [])
            correct = x <= a["x"] <= x + 205 and y <= a["y"] <= y + 60
        times.append((time.monotonic() - start) * 1000)
        print(i, a, correct, round(times[-1]), flush=True)
    print("median/p95 ms", statistics.median(times), max(times))
