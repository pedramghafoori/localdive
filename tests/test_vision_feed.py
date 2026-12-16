import json
import time

import httpx
import pytest
from PIL import Image

from localdive.vision.feed import FEED, WINDOW, Event, Frame, Selector, Vision


def test_logical_coordinates_and_revision():
    image = Image.new("RGB", (1600, 901))
    frame = Frame(image, 9, 1, 1.0, -2560, -200, 2560, 1440, None)
    assert frame.point(800, 450) == (-1280, 519)
    assert frame.point(0, 0) == (-2560, -200)
    for x, y in ((-1, 1), (1600, 100), (100, 901)):
        with pytest.raises(ValueError):
            frame.point(x, y)
    assert frame.signature != Frame(image, 9, 2, 1.01, -2560, -200, 2560, 1440, None).signature


def test_detect_static_and_motion():
    selector = Selector()
    image = Image.new("RGB", (160, 160))
    assert selector.detect(image, 0) == ((0, 0, 160, 160), True)
    assert selector.detect(image, 0.1) == (None, False)
    image.paste("white", (8, 40, 16, 48))
    assert selector.detect(image, 1) == ((8, 40, 16, 48), True)
    image.paste("white", (16, 40, 24, 48))
    assert selector.detect(image, 1.04) == ((16, 40, 24, 48), False)
    assert selector.seq == 3


def test_forget_expired_visual_data_and_pending_inference():
    v = Vision()
    image = Image.new("RGB", (8, 8))
    now = time.monotonic()
    old = Event(now - WINDOW - 1, 1, image, 64, "old")
    new = Event(now, 2, image, 64, "new")
    v._history.extend([old, new])
    v._pending.update({1: old, 2: new})
    summary = v.summary()
    assert "new" in summary and "old" not in summary
    assert list(v._history) == [new] and v._pending == {2: new}
    v.stop()
    assert v.summary() == "" and not v._pending


def test_visual_inference_is_loopback_and_stateful():
    def receive(req):
        assert str(req.url) == "http://127.0.0.1:11439/api/chat"
        message = json.loads(req.content)["messages"][0]
        assert "loading" in message["content"] and len(message["images"]) == 1
        return httpx.Response(200, json={"message": {"content": "done"}})

    image = Image.new("RGB", (8, 8))
    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        assert (
            Vision()._describe(client, [Event(1, 1, image, 64, "loading"), Event(2, 1, image, 64)])
            == "done"
        )


@pytest.mark.skipif(not FEED.exists(), reason="Compile DisplayFeed with scripts/build-vision.sh")
def test_replay_captures_brief_notification_and_dismissal():
    selected = []
    v = Vision(
        semantic=False, replay=150, on_frame=lambda f, s: selected.append(f.changed) if s else None
    ).start()
    try:
        assert v.done.wait(15)
        assert not v.error
        assert v.stats["frames"] == 150
        assert 4 <= v.stats["selected"] < 15
        assert selected[-2:] == [(320, 52, 1244, 540), (884, 52, 1244, 140)]
        assert v.latest().seq > len(selected)
    finally:
        v.stop()
    assert not v.latest()


def test_context_keeps_prior_semantics_and_transient_on_same_display():
    image = Image.new("RGB", (8, 8))
    v = Vision()
    start = Event(0, 1, image, 64, "loading")
    flash = Event(2, 1, image, 50)
    final = Event(3, 1, image, 50)
    v._history.extend([start, Event(1, 1, image, 3), flash, Event(2, 2, image, 64), final])
    v._pending[1] = final
    assert v._context() == [start, flash, final]
    assert not v._pending


def test_interrupted_capture_invalidates_stale_frame_before_reconnect(monkeypatch):
    from unittest.mock import Mock

    from localdive.vision import feed

    vision = Vision(semantic=False)
    vision.displays = [1]
    vision._remaining = 1
    first, second = Mock(), Mock()
    vision._sources = [first]
    monkeypatch.setattr(feed.subprocess, "Popen", lambda *args, **kwargs: second)
    vision._latest[1] = object()
    cancelled = []
    vision.on_disconnect = lambda: cancelled.append(vision.latest())

    def read(source, display, selector):
        if source is first:
            selector.seq = 8
            raise RuntimeError("ScreenCaptureKit stopped: connection being interrupted")
        assert source is second
        assert selector.seq == 8
        assert selector.reference is None

    monkeypatch.setattr(vision, "_read", read)
    vision._consume(first, 1)
    assert cancelled == [None]
    assert vision.stats["reconnects"] == 1
    assert vision.done.is_set()
    assert not vision.error


def test_repeated_motion_is_deferred_but_dialog_preempts():
    v = Vision()
    image = Image.new("RGB", (8, 8))
    minor = Event(10.2, 1, image, 1, significant=False)
    dialog = Event(10.3, 2, image, 64)
    v._last_call.update({1: 10, 2: 10})
    v._pending.update({1: minor, 2: dialog})
    assert v._due(minor) == 13
    assert v._due(dialog) < 11
    assert v._context() == [dialog]
    assert v._context() == [minor]
    v.adaptive = False
    assert v._due(minor) == minor.time


def test_transition_urgency_survives_followup_and_preserves_flash():
    v = Vision()
    image = Image.new("RGB", (32, 32))
    flash = Event(2, 1, image, 64)
    minor = Event(2.1, 1, image, 1, significant=False)
    v._last_call[1] = 1.9
    for e in (flash, minor):
        v._history.append(e)
        v._queue(e)
    assert v._due(minor) == pytest.approx(2.28)
    assert v._context() == [flash, minor]


def test_narrow_moving_change_distinguished_from_blink():
    selector = Selector()
    image = Image.new("RGB", (1280, 800))
    selector.detect(image, 1)
    image.paste("white", (8, 8, 16, 36))
    selector.detect(image, 1.5)
    image.paste("white", (16, 8, 24, 36))
    selector.detect(image, 1.54)
    assert selector.advancing and selector.motion == "right"
    image.paste("black", (16, 8, 24, 36))
    selector.detect(image, 1.58)
    assert not selector.advancing and not selector.motion


def test_foreground_and_motion_are_part_of_summary():
    v = Vision()
    event = Event(
        time.monotonic(), 1, Image.new("RGB", (8, 8)), 64, "Loading", app="Finder", motion="right"
    )
    v._history.append(event)
    assert "foreground Finder" in v.summary()
    assert "moved right" in v.summary()
