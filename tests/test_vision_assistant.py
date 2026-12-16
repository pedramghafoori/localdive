from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("Quartz")
from localdive.vision import assistant as a  # noqa: E402
from localdive.vision.feed import Frame  # noqa: E402


@pytest.fixture
def session(monkeypatch):
    frame = Frame(Image.new("RGB", (800, 600)), 1, 1, 0, 0, 0, 400, 300, None)
    feed = SimpleNamespace(error="", latest=Mock(return_value=frame), summary=lambda: "")
    runner = a.Assistant(feed, Mock(), lambda: ("Fixture", 42))
    runner.control = Mock()
    runner.control.targets.return_value = ["Counter"]
    runner.control.execute.side_effect = lambda *args, **kwargs: "ok"
    monkeypatch.setattr(a, "infer", Mock(side_effect=AssertionError))
    return runner


def test_commands(session):
    assert a.direct("Open Calculator.") == {"kind": "open", "app": "Calculator"}
    assert a.direct("Open Terminal") is None
    assert a.direct("press enter") is None
    assert a.direct("scroll down and send") is None
    assert not session.confirm()
    session.submit("click Counter")
    session.submit("cancel")
    assert not session.job


def test_click(session):
    def status(message):
        if message.startswith("Approve "):
            assert session.confirm()
            assert not session.confirm()

    session.status = status
    session.perform("click counter", Event())
    args = session.control.execute.call_args
    assert args.args[0] == dict(kind="click", target="Counter")
    assert args.kwargs["confirmed"]


def test_screen_change_during_approval(session):
    def status(message):
        if message.startswith("Approve "):
            session.vision.latest.return_value = None

    session.status = status
    with pytest.raises(RuntimeError, match="changed"):
        session.perform("click counter", Event())
    session.control.execute.assert_not_called()
    assert not session.confirm()


def test_planned_scroll_requires_confirmation(session, monkeypatch):
    monkeypatch.setattr(a, "plan", lambda *_: dict(kind="scroll", direction="up"))
    cancel = Event()
    session.status = lambda s: cancel.set() if s.startswith("Approve ") else None
    with pytest.raises(RuntimeError):
        session.perform("Show previous section", cancel)
    session.control.execute.assert_not_called()


def test_ground_rejects_missing(session, monkeypatch):
    monkeypatch.setattr(a, "locate", lambda *_: '{"not_found": true}')
    with pytest.raises(ValueError, match="not found"):
        session.perform("click unknown", Event())
    session.control.execute.assert_not_called()


@pytest.mark.parametrize(
    "phrase",
    [
        "Open the calculator",
        "Open Calculator, please.",
        "Could you please open the Calculator app for me?",
        "Please launch Calculator",
        "Open up Calculator",
    ],
)
def test_exact_launch_requests(phrase):
    assert a.direct(phrase) == {"kind": "open", "app": "Calculator"}


@pytest.mark.parametrize(
    "phrase",
    [
        "Don't open Calculator",
        "Open Calculator and send",
        "Open any app",
        "You said open Calculator",
        "Open Calculator if ready",
        "Please open Terminal",
    ],
)
def test_no_launch_from_partial_or_unsupported_request(phrase):
    assert a.direct(phrase) is None


def test_launch_waits_for_foreground_after_visual_change(session):
    session.front = Mock(
        side_effect=[
            ("Fixture", 42),
            ("Fixture", 42),
            ("Fixture", 42),
            ("Calculator", 99),
            ("Calculator", 99),
        ]
    )
    assert session.perform("open the calculator", Event()) == "Opened Calculator"
    session.control.execute.assert_called_once()
