"""Telegram diagnostics: startup warnings, the one-shot health check, rate-limited poll and
reply warnings, the foreign-chat-id warning, the /status Telegram line, and the daily heartbeat.

Nothing here touches the network: everything is driven through the injected `get`/`post`
callables and the injected `Clock`.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.logging.setup import SecretRedactingFormatter
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.notify.telegram_commands import TelegramCommands
from tradingagent.adapters.storage.digest_state import DigestState
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.config.loader import load_config
from tradingagent.domain.models import Side, Signal
from tradingagent.engine.commands import CommandHandler
from tradingagent.engine.digest import check_daily_digest, send_digest
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.orchestrator import Deps
from tradingagent.risk.chain import RiskChain
from tradingagent.wiring import build_live

# 21:45 UTC is 16:45 New York: still the trading day of 18 Nov (it rolls at 17:00).
BAR = datetime(2024, 11, 18, 21, 45, tzinfo=UTC)
NEXT_DAY = datetime(2024, 11, 19, 12, 0, tzinfo=UTC)
NOW_TS = int(datetime(2024, 1, 2, 10, 0, tzinfo=UTC).timestamp())


def _make_config_dir(tmp_path: Path) -> Path:
    d = tmp_path / "cfg"
    d.mkdir()
    (d / "settings.yaml").write_text("mode: signal_only\n")
    (d / "symbols.yaml").write_text(
        "forex:\n  enabled: true\n  provider: yahoo\n"
        "  symbols: ['EUR_USD']\n  timeframes: ['15m']\n"
    )
    (d / "strategies.yaml").write_text(
        "trend_pullback:\n"
        "  enabled: true\n  mode: 'shadow'\n  version: '1.0.0'\n  sessions: ['london']\n"
        "  params:\n    ema_trend: 50\n"
    )
    (d / "risk.yaml").write_text(
        "risk_per_trade_pct: 0.5\nmin_risk_reward: 1.5\nmax_open_signals: 5\n"
        "max_net_currency_exposure_pct: 1.5\ndaily_loss_limit_r: 3\n"
        "consecutive_loss_pause: 4\ncooldown_candles: 4\nmax_stop_distance_atr: 4\n"
        "account_currency: USD\nlot_step_units: 1000\n"
        "equity_env: ACCOUNT_EQUITY\nequity_fallback: 100\n"
    )
    return d


def _make_env(tmp_path: Path, *, token="", chat="", extra=None) -> dict[str, str]:
    env = {
        "OANDA_API_KEY": "key",
        "TELEGRAM_BOT_TOKEN": token,
        "TELEGRAM_CHAT_ID": chat,
    }
    if extra:
        env.update(extra)
    return env


class _FakeData:
    """Stand-in data provider: build_live only stores it, never calls it when injected."""

    def get_candles(self, *args, **kwargs):  # pragma: no cover - not used by these tests
        raise AssertionError("the diagnostic tests must not fetch candles")


def _build(tmp_path: Path, env: dict[str, str], http_get=None, http_post=None, clock=None):
    cfg = _make_config_dir(tmp_path)
    clock = clock or FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC))
    return build_live(
        load_config(cfg),
        cfg,
        env,
        db_path=tmp_path / "db" / "a.db",
        clock=clock,
        data=_FakeData(),
        store=InMemoryStore(),
        notifier=RecordingNotifier(),
        http_get=http_get or (lambda url, headers: (200, '{"ok": true}')),
        http_post=http_post or (lambda url, payload: (200, "ok")),
    ), clock


# ---------------------------------------------------------------------------
# 1-2. DISABLED warning at startup
# ---------------------------------------------------------------------------


def test_disabled_warning_names_the_missing_token(tmp_path: Path, caplog) -> None:
    setup, _ = _build(tmp_path, _make_env(tmp_path, token=""))
    assert isinstance(setup.deps.notify, RecordingNotifier)
    messages = [rec.getMessage() for rec in caplog.records if "DISABLED" in rec.getMessage()]
    assert any("TELEGRAM_BOT_TOKEN" in m for m in messages), messages
    assert not any("secret" in m.lower() for m in messages)


def test_disabled_warning_names_the_missing_chat(tmp_path: Path, caplog) -> None:
    setup, _ = _build(tmp_path, _make_env(tmp_path, chat=""))
    messages = [rec.getMessage() for rec in caplog.records if "DISABLED" in rec.getMessage()]
    assert any("TELEGRAM_CHAT_ID" in m for m in messages), messages


def test_no_disabled_warning_when_both_secrets_present(tmp_path: Path, caplog) -> None:
    _build(tmp_path, _make_env(tmp_path, token="t", chat="1"))
    messages = [rec.getMessage() for rec in caplog.records if "DISABLED" in rec.getMessage()]
    assert messages == []


# ---------------------------------------------------------------------------
# 3-6. one-shot startup health check
# ---------------------------------------------------------------------------


def test_health_check_logs_the_bot_username_on_200(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO)

    def get(url, headers):
        assert url.endswith("/getMe"), url
        return 200, json.dumps({"ok": True, "result": {"username": "my_signal_bot"}})

    _build(tmp_path, _make_env(tmp_path, token="t", chat="1"), http_get=get)
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Telegram remote control is active (bot @my_signal_bot" in m for m in messages)


def test_health_check_warns_on_non_200_without_raising(tmp_path: Path, caplog) -> None:
    def get(url, headers):
        assert url.endswith("/getMe"), url
        return 401, '{"ok":false,"error_code":401}'

    _build(tmp_path, _make_env(tmp_path, token="bad", chat="1"), http_get=get)
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Telegram health check failed: HTTP 401" in m for m in messages), messages


def test_health_check_does_not_raise_when_transport_raises(tmp_path: Path, caplog) -> None:
    def get(url, headers):
        raise ConnectionError("boom")

    setup, _ = _build(tmp_path, _make_env(tmp_path, token="t", chat="1"), http_get=get)
    assert setup is not None  # startup completed despite the transport failure


def test_health_check_survives_a_json_body_that_is_not_an_object(tmp_path: Path, caplog) -> None:
    """A 200 with a body that is not a JSON object must not crash the startup."""

    caplog.set_level(logging.INFO)

    def get(url, headers):
        return 200, "[]"

    setup, _ = _build(tmp_path, _make_env(tmp_path, token="t", chat="1"), http_get=get)
    assert setup is not None
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Telegram remote control is active" in m for m in messages), messages


def test_health_check_body_without_result_key(tmp_path: Path, caplog) -> None:
    """A 200 with valid JSON but no ``result`` key must not crash and still reads active."""

    caplog.set_level(logging.INFO)

    def get(url, headers):
        return 200, '{"ok": true}'

    setup, _ = _build(tmp_path, _make_env(tmp_path, token="t", chat="1"), http_get=get)
    assert setup is not None
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Telegram remote control is active" in m for m in messages), messages


# ---------------------------------------------------------------------------
# 7-11. TelegramCommands: rate limits, foreign chat, failed reply
# ---------------------------------------------------------------------------


def _commands(
    get=None,
    post=None,
    clock=None,
    token="TOKEN",
    chat_id="99999",
    handler=None,
):
    clock = clock or FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC))

    def default_handler(command: str, args: list[str]) -> str:
        return f"reply to {command}"

    def default_get(url: str, headers) -> tuple[int, str]:
        return 200, json.dumps({"result": []})

    def default_post(url: str, payload) -> tuple[int, str]:
        return 200, "ok"

    return TelegramCommands(
        token,
        chat_id,
        handler=handler or default_handler,
        clock=clock,
        get=get or default_get,
        post=post or default_post,
        offset_path=None,
    )


def test_poll_warns_on_non_200_and_never_raises(tmp_path: Path, caplog) -> None:
    calls = []
    bot = _commands(get=lambda url, headers: calls.append((url, dict(headers))) or (401, "nope"))
    assert bot.poll() == 0
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("telegram poll returned HTTP 401" in m for m in messages), messages


def test_poll_warning_is_rate_limited(tmp_path: Path, caplog) -> None:
    clock = FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC))
    bot = _commands(get=lambda url, headers: (401, "nope"), clock=clock, token="T", chat_id="1")
    bot.poll()
    bot.poll()
    bot.poll()
    first = [r.getMessage() for r in caplog.records]
    assert sum("telegram poll returned HTTP 401" in m for m in first) == 1, first
    caplog.clear()
    clock.advance(timedelta(minutes=16))
    bot.poll()
    second = [r.getMessage() for r in caplog.records]
    assert sum("telegram poll returned HTTP 401" in m for m in second) == 1, second


def test_foreign_chat_id_is_warned_and_not_handled(tmp_path: Path, caplog) -> None:
    handled = []
    bot = _commands(
        token="T",
        chat_id="99999",
        handler=lambda command, args: handled.append(command) or "reply",
        get=lambda url, headers: (
            200,
            json.dumps(
                {
                    "result": [
                        {
                            "update_id": 1,
                            "message": {"date": NOW_TS, "chat": {"id": "12345"}, "text": "/status"},
                        }
                    ],
                }
            ),
        ),
        clock=FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
    )
    assert bot.poll() == 0
    assert handled == []
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("telegram message from chat 12345 ignored" in m for m in messages), messages
    assert any("the configured chat id is never logged" in m for m in messages), messages
    assert "99999" not in " ".join(messages), messages


def test_malformed_update_does_not_stop_the_batch(tmp_path: Path, caplog) -> None:
    """A bad update (no update_id) followed by a good /status: the good one is still handled."""
    handled = []
    bot = _commands(
        token="T",
        chat_id="99999",
        handler=lambda command, args: handled.append(command) or "reply",
        get=lambda url, headers: (
            200,
            json.dumps(
                {
                    "result": [
                        {"message": {"date": NOW_TS, "chat": {"id": "99999"}, "text": "/noop"}},
                        {
                            "update_id": 5,
                            "message": {
                                "date": NOW_TS,
                                "chat": {"id": "99999"},
                                "text": "/status",
                            },
                        },
                    ],
                }
            ),
        ),
        clock=FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
    )
    assert bot.poll() == 1
    assert handled == ["status"]
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("without a usable update_id" in m for m in messages), messages


def test_poll_never_raises_on_null_chat(tmp_path: Path, caplog) -> None:
    """An update whose message.chat is null must not raise."""
    bot = _commands(
        token="T",
        chat_id="99999",
        get=lambda url, headers: (
            200,
            json.dumps(
                {
                    "result": [
                        {
                            "update_id": 1,
                            "message": {
                                "date": NOW_TS,
                                "chat": None,
                                "text": "/status",
                            },
                        }
                    ],
                }
            ),
        ),
        clock=FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
    )
    assert bot.poll() == 0


def test_poll_never_raises_when_result_is_not_a_list(tmp_path: Path, caplog) -> None:
    """A body whose result is a dict must not crash poll."""
    bot = _commands(
        token="T",
        chat_id="99999",
        get=lambda url, headers: (200, json.dumps({"result": {"a": 1}})),
        clock=FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
    )
    assert bot.poll() == 0


def test_offset_advances_past_a_bad_update(tmp_path: Path) -> None:
    """After a bad update followed by a good one, the offset advances past the bad update."""
    offset_path = tmp_path / "telegram_offset.txt"
    bot = TelegramCommands(
        "T",
        "99999",
        handler=lambda command, args: f"reply to {command}",
        clock=FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
        get=lambda url, headers: (
            200,
            json.dumps(
                {
                    "result": [
                        {"message": {"date": NOW_TS, "chat": {"id": "99999"}, "text": "/noop"}},
                        {
                            "update_id": 9,
                            "message": {
                                "date": NOW_TS,
                                "chat": {"id": "99999"},
                                "text": "/status",
                            },
                        },
                    ],
                }
            ),
        ),
        post=lambda url, payload: (200, "ok"),
        offset_path=offset_path,
    )
    assert bot.poll() == 1
    assert int(offset_path.read_text()) == 10  # 9 + 1: offset advanced past the bad update too


def test_failed_reply_logs_status_and_does_not_raise(tmp_path: Path, caplog) -> None:
    bot = _commands(
        token="T",
        chat_id="99999",
        post=lambda url, payload: (403, '{"ok":false,"error_code":403}'),
        get=lambda url, headers: (
            200,
            json.dumps(
                {
                    "result": [
                        {
                            "update_id": 1,
                            "message": {
                                "date": NOW_TS,
                                "chat": {"id": "99999"},
                                "text": "/status",
                            },
                        }
                    ],
                }
            ),
        ),
        clock=FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
    )
    assert bot.poll() == 1
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("sendMessage returned HTTP 403" in m for m in messages), messages


def test_successful_command_reply_logs_no_warning(tmp_path: Path, caplog) -> None:
    bot = _commands(
        token="T",
        chat_id="99999",
        get=lambda url, headers: (
            200,
            json.dumps(
                {
                    "result": [
                        {
                            "update_id": 1,
                            "message": {
                                "date": NOW_TS,
                                "chat": {"id": "99999"},
                                "text": "/status",
                            },
                        }
                    ],
                }
            ),
        ),
        clock=FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
    )
    assert bot.poll() == 1
    assert not [r for r in caplog.records if r.levelname == "WARNING"], [
        r.getMessage() for r in caplog.records
    ]


# ---------------------------------------------------------------------------
# 10. /status Telegram line
# ---------------------------------------------------------------------------


def _handler(telegram_status=None) -> CommandHandler:
    return CommandHandler(
        InMemoryStore(),
        None,
        None,
        Path("/tmp/kill_switch"),
        FakeClock(datetime(2024, 1, 2, 10, 0, tzinfo=UTC)),
        telegram_status=telegram_status,
    )


def status_line(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("Telegram:"):
            return line
    raise AssertionError(f"no Telegram line in {text!r}")


def _setup_handler_for_status(h: CommandHandler) -> None:
    """Give the handler enough state for /status to render (store, overrides, proposals)."""
    from tradingagent.learning.overrides import OverrideStore
    from tradingagent.learning.proposals import ProposalStore

    h._store = InMemoryStore()
    h._overrides = OverrideStore(Path("/tmp/overrides.json"))
    h._proposals = ProposalStore(Path("/tmp/proposals"))


def test_status_shows_ok_when_telegram_active() -> None:
    h = _handler("OK (@my_signal_bot)")
    _setup_handler_for_status(h)
    assert status_line(h.handle("status", [])) == "Telegram: OK (@my_signal_bot)"


def test_status_shows_disabled_when_remote_control_off() -> None:
    h = _handler(None)
    _setup_handler_for_status(h)
    assert (
        status_line(h.handle("status", []))
        == "Telegram: DISABLED (no token/chat id in the environment)"
    )


def test_status_shows_failed_when_health_check_failed() -> None:
    h = _handler("FAILED (HTTP 401)")
    _setup_handler_for_status(h)
    assert status_line(h.handle("status", [])) == "Telegram: FAILED (HTTP 401)"


# ---------------------------------------------------------------------------
# 12-14. daily heartbeat
# ---------------------------------------------------------------------------


def _signal(at: datetime, *, mode="shadow") -> Signal:
    return Signal(
        timestamp=at,
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="trend_pullback",
        strategy_version="1.0.0",
        side=Side.BUY,
        entry=1.0935,
        stop_loss=1.0928,
        take_profit=1.0949,
        reason="test",
        mode=mode,
    )


def _make_digest_deps(tmp_path: Path, clock: FakeClock):
    store, notifier = InMemoryStore(), RecordingNotifier()
    deps = Deps(
        data=None,  # type: ignore[arg-type]
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[],
        risk=RiskChain(),
        kill_switch=KillSwitch(),
        digest_state=DigestState(tmp_path / "digest_state.json"),
    )
    return deps, notifier, store


def test_send_digest_sends_on_a_zero_signal_day(tmp_path: Path) -> None:
    deps, notifier, _ = _make_digest_deps(tmp_path, FakeClock(BAR))
    assert send_digest(deps, datetime(2024, 11, 18).date()) is True
    assert notifier.admin_messages == ["Shadow summary (18 Nov) — no signals."]


def test_check_daily_digest_first_run_marks_yesterday_without_sending(tmp_path: Path) -> None:
    deps, notifier, _ = _make_digest_deps(tmp_path, FakeClock(BAR))  # today = 18 Nov
    assert check_daily_digest(deps) is False
    assert notifier.admin_messages == []
    assert deps.digest_state.last_day == datetime(2024, 11, 17).date()


def test_check_daily_digest_sends_on_day_after_first_run_even_with_no_signals(
    tmp_path: Path,
) -> None:
    deps, notifier, _ = _make_digest_deps(tmp_path, FakeClock(BAR))  # today = 18 Nov
    check_daily_digest(deps)  # first run: marks 17 Nov, sends nothing (no signals)
    deps.clock.set(NEXT_DAY)  # today = 19 Nov; the due day is 18 Nov
    assert check_daily_digest(deps) is True
    assert notifier.admin_messages == ["Shadow summary (18 Nov) — no signals."]


def test_digest_goes_out_once_per_trading_day_not_once_per_run(tmp_path: Path) -> None:
    deps, notifier, _ = _make_digest_deps(tmp_path, FakeClock(BAR))  # today = 18 Nov
    check_daily_digest(deps)  # first run: marks 17 Nov, sends nothing
    deps.clock.set(NEXT_DAY)  # today = 19 Nov; the due day is 18 Nov
    assert check_daily_digest(deps) is True  # sends 18 Nov's heartbeat
    assert len(notifier.admin_messages) == 1
    assert check_daily_digest(deps) is False  # not twice
    assert len(notifier.admin_messages) == 1


# ---------------------------------------------------------------------------
# F3 (fix round 1) — formatter-aware assertions against the real redactor.
# caplog reports record.getMessage() (raw); the production log applies
# SecretRedactingFormatter, so we assert on the *formatted* text.
# ---------------------------------------------------------------------------


def test_disabled_warning_formatted_names_the_missing_token(tmp_path: Path, caplog) -> None:
    _build(tmp_path, _make_env(tmp_path, token="", chat="111"))
    env = _make_env(tmp_path, token="", chat="111")
    lines = [
        SecretRedactingFormatter(env).format(rec)
        for rec in caplog.records
        if "DISABLED" in rec.getMessage()
    ]
    assert any("TELEGRAM_BOT_TOKEN" in line for line in lines), lines
    assert not any("TELEGRAM_CHAT_ID" in line for line in lines), lines


def test_disabled_warning_formatted_names_the_missing_chat(tmp_path: Path, caplog) -> None:
    _build(tmp_path, _make_env(tmp_path, token="t", chat=""))
    env = _make_env(tmp_path, token="t", chat="")
    lines = [
        SecretRedactingFormatter(env).format(rec)
        for rec in caplog.records
        if "DISABLED" in rec.getMessage()
    ]
    assert any("TELEGRAM_CHAT_ID" in line for line in lines), lines
    assert not any("TELEGRAM_BOT_TOKEN" in line for line in lines), lines


def test_health_check_active_formatted_shows_username(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO)

    def get(url, headers):
        assert url.endswith("/getMe"), url
        return 200, json.dumps({"ok": True, "result": {"username": "my_signal_bot"}})

    token = "Tg1234567890ABCDEF"  # distinctive: must not appear in "@my_signal_bot"
    _build(tmp_path, _make_env(tmp_path, token=token, chat="1"), http_get=get)
    env = _make_env(tmp_path, token=token, chat="1")
    lines = [
        SecretRedactingFormatter(env).format(rec)
        for rec in caplog.records
        if "remote control is active" in rec.getMessage()
    ]
    assert any("@my_signal_bot" in line for line in lines), lines


def test_health_check_failure_formatted_shows_http_401(tmp_path: Path, caplog) -> None:
    def get(url, headers):
        assert url.endswith("/getMe"), url
        return 401, '{"ok":false,"error_code":401}'

    _build(tmp_path, _make_env(tmp_path, token="bad", chat="1"), http_get=get)
    env = _make_env(tmp_path, token="bad", chat="1")
    lines = [
        SecretRedactingFormatter(env).format(rec)
        for rec in caplog.records
        if "health check failed" in rec.getMessage()
    ]
    assert any("HTTP 401" in line for line in lines), lines


def test_token_value_never_survives_the_formatter(tmp_path: Path) -> None:
    env = {"TELEGRAM_BOT_TOKEN": "super-secret-token-12345"}
    record = logging.LogRecord(
        "test",
        logging.WARNING,
        "setup.py",
        1,
        "Telegram remote control is DISABLED: TELEGRAM_BOT_TOKEN not set in "
        "the environment. Value is super-secret-token-12345.",
        None,
        None,
    )
    out = SecretRedactingFormatter(env).format(record)
    assert "super-secret-token-12345" not in out, out
    assert "***" in out, out


def test_chat_id_does_not_corrupt_unrelated_text(tmp_path: Path, caplog) -> None:
    # A chat id is a plain number; redacting it must not rewrite unrelated digits.
    env = {"TELEGRAM_CHAT_ID": "1"}
    record = logging.LogRecord(
        "test", logging.WARNING, "setup.py", 1, "09:51:43 HTTP 401", None, None
    )
    out = SecretRedactingFormatter(env).format(record)
    assert "09:51:43 HTTP 401" in out, out
    assert "1" in out  # the chat id value stays visible, it is not masked
