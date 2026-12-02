"""Heartbeat ping tests (spec: the heartbeat never raises, and is tested via an injectable getter).

The network is never touched. ``Heartbeat`` is the committed implementation in
``src/tradingagent/adapters/heartbeat.py`` — this module only tests it.
"""

from __future__ import annotations

from tradingagent.adapters.heartbeat import Heartbeat


def test_none_url_returns_false_and_never_calls_getter() -> None:
    called: list[str] = []

    def get(url: str, headers: dict[str, str]) -> tuple[int, str]:
        called.append(url)
        raise AssertionError("the getter must not be called when url is None")

    hb = Heartbeat(None, get=get)

    assert hb.ping() is False
    assert called == []


def test_200_returns_true_and_calls_getter_with_the_url() -> None:
    url = "https://hc-ping.com/uuid"

    seen: list[str] = []

    def get(u: str, headers: dict[str, str]) -> tuple[int, str]:
        seen.append(u)
        return 200, "ok"

    hb = Heartbeat(url, get=get)

    assert hb.ping() is True
    assert seen == [url]


def test_non_2xx_status_returns_false() -> None:
    url = "https://hc-ping.com/uuid"

    for status in (301, 400, 403, 429, 500):

        def get(u: str, headers: dict[str, str], status: int = status) -> tuple[int, str]:
            return status, "nope"

        hb = Heartbeat(url, get=get)
        assert hb.ping() is False, f"status {status} should be False"


def test_getter_raising_returns_false_and_never_raises() -> None:
    url = "https://hc-ping.com/uuid"

    def boom(u: str, headers: dict[str, str]) -> tuple[int, str]:
        raise ConnectionError("network down")

    hb = Heartbeat(url, get=boom)

    # The heartbeat must not propagate the exception — it must never kill the loop.
    assert hb.ping() is False


def test_call_alias_behaves_identically_to_ping() -> None:
    url = "https://hc-ping.com/uuid"

    seen: list[str] = []

    def get(u: str, headers: dict[str, str]) -> tuple[int, str]:
        seen.append(u)
        return 200, "ok"

    hb = Heartbeat(url, get=get)

    assert hb() is True  # __call__ alias
    assert hb.ping() is True  # ping
    assert seen == [url, url]
