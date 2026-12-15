"""Pinned local models from the upstream registry."""

from localdive.config import available_profiles

_profiles = available_profiles()
FAST = _profiles["balanced"]["brain"]["model"]
PLAN = _profiles["max"]["brain"]["model"]

HOST = "127.0.0.1:11439"
URL = "http://" + HOST

if __name__ == "__main__":
    print(FAST, PLAN)
