import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.integration.test_wiring import ENV, make_config
from tests.unit.test_adapters_http import fake_get
from tests.unit.test_models import make
from tradingagent import cli
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.notify.telegram_commands import TelegramCommands
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.config.loader import load_config
from tradingagent.domain.models import Outcome, SignalStatus
from tradingagent.engine.commands import CommandHandler
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import PENDING, ProposalStore
from tradingagent.wiring import build_live

NOW = datetime(2024, 1, 2, 12, 0, tzinfo=UTC)


# ---------------------------------------------------------------- command handler
@pytest.fixture
def handler_parts(tmp_path: Path):
    store, overrides = InMemoryStore(), OverrideStore(tmp_path / "o.json")
    proposals = ProposalStore(tmp_path / "p")
    flag = tmp_path / "KILL_SWITCH"
    handler = CommandHandler(store, overrides, proposals, flag, FakeClock(NOW))
    return handler, store, overrides, proposals, flag


def test_help_and_unknown(handler_parts) -> None:
    handler = handler_parts[0]
    assert "/status" in handler.handle("help", [])
    assert "Unknown command /dance" in handler.handle("dance", [])


def test_pause_and_resume_use_the_kill_switch_file(handler_parts) -> None:
    handler, _, _, _, flag = handler_parts
    assert "Signals paused: no" in handler.handle("status", [])
    handler.handle("pause", [])
    assert flag.exists() and "Signals paused: YES" in handler.handle("status", [])
    handler.handle("resume", [])
    assert not flag.exists()
    handler.handle("resume", [])  # resuming twice is harmless


def test_status_shows_learning_state(handler_parts) -> None:
    handler, _, overrides, proposals, _ = handler_parts
    overrides.demote("trend_pullback", "bad", NOW)
    overrides.block_segment("ema_adx", "USD_JPY", None, "bad", NOW)
    overrides.set_model("meta", "v2", "shadow", 0.55)
    proposals.create("params", "s", {"params": {}}, [], "tune", NOW)
    text = handler.handle("status", [])
    assert "Learning demotions: trend_pullback" in text and "ema_adx/USD_JPY/*" in text
    assert "meta@v2 (shadow)" in text and "Proposals waiting: 1" in text


def test_proposal_flow_through_commands(handler_parts) -> None:
    handler, _, overrides, proposals, _ = handler_parts
    assert handler.handle("proposals", []) == "No proposals waiting."
    first = proposals.create("params", "s", {"params": {"x": 7}}, [], "tune s", NOW)
    second = proposals.create(
        "params", "s", {"params": {"x": 9}}, [], "other", NOW + timedelta(seconds=1)
    )
    assert first.id in handler.handle("proposals", []) and "tune s" in handler.handle(
        "proposals", []
    )
    assert "Approved" in handler.handle("approve", [first.id])
    assert overrides.get_params("s") == {"x": 7}
    assert "Rejected" in handler.handle("reject", [second.id])
    assert overrides.get_params("s") == {"x": 7}  # rejection changed nothing
    assert "Could not do that" in handler.handle("approve", [first.id])  # already decided
    assert "Could not do that" in handler.handle("approve", ["20990101000000-1"])  # unknown
    assert "usage" in handler.handle("approve", [])


def test_report(handler_parts) -> None:
    handler, store, *_ = handler_parts
    assert "No resolved signals" in handler.handle("report", [])
    for i, r in enumerate([2.0, -1.0, 2.0]):
        sig = make(timestamp=NOW - timedelta(days=2, hours=i), strategy="s")
        store.save_signal(sig)
        result = SignalStatus.TP_HIT if r > 0 else SignalStatus.SL_HIT
        store.save_outcome(Outcome(sig.id, sig.timestamp + timedelta(hours=1), result, r, 2))
    text = handler.handle("report", [])
    assert "3 trades" in text and "- s: 3 trades" in text and "TP_HIT 2" in text


# ---------------------------------------------------------------- telegram listener
def updates(*items):
    return json.dumps({"ok": True, "result": list(items)})


def msg(update_id: int, text: str, chat: int = 111, age: int = 5) -> dict:
    return {
        "update_id": update_id,
        "message": {"chat": {"id": chat}, "text": text, "date": int(NOW.timestamp()) - age},
    }


class Net:
    def __init__(self, body: str, status: int = 200) -> None:
        self.body, self.status, self.urls, self.sent = body, status, [], []

    def get(self, url, headers):
        self.urls.append(url)
        return self.status, self.body

    def post(self, url, payload):
        self.sent.append(payload)
        return 200, "ok"


def listener(net: Net, handler=None, offset_path=None, **kw) -> TelegramCommands:
    calls = handler or (lambda cmd, args: f"{cmd}:{','.join(args)}")
    return TelegramCommands(
        "TOKEN",
        "111",
        calls,
        FakeClock(NOW),
        get=net.get,
        post=net.post,
        offset_path=offset_path,
        **kw,
    )


def test_owner_commands_are_executed_and_answered(tmp_path: Path) -> None:
    net = Net(updates(msg(10, "/status"), msg(11, "/approve@my_bot 123 456")))
    assert listener(net, offset_path=tmp_path / "off").poll() == 2
    assert [p["text"] for p in net.sent] == ["status:", "approve:123,456"]
    assert all(p["chat_id"] == "111" for p in net.sent)
    assert (tmp_path / "off").read_text() == "12"


def test_offset_is_remembered_across_restarts(tmp_path: Path) -> None:
    net = Net(updates(msg(10, "/status")))
    listener(net, offset_path=tmp_path / "off").poll()
    net2 = Net(updates())
    listener(net2, offset_path=tmp_path / "off").poll()  # a new process
    assert "offset=11" in net2.urls[0] and "offset" not in net.urls[0]


def test_strangers_old_messages_and_plain_text_are_ignored(tmp_path: Path) -> None:
    net = Net(
        updates(
            msg(1, "/approve 1", chat=999),  # someone else's chat
            msg(2, "/approve 1", age=7200),  # stale: must never fire late
            msg(3, "hello there"),  # not a command
        )
    )
    assert listener(net, offset_path=tmp_path / "off").poll() == 0
    assert net.sent == [] and (tmp_path / "off").read_text() == "4"  # but they are consumed


def test_a_failing_command_does_not_stop_the_rest() -> None:
    def handler(cmd: str, args: list[str]) -> str:
        if cmd == "boom":
            raise RuntimeError("bug")
        return "ok"

    net = Net(updates(msg(1, "/boom"), msg(2, "/fine")))
    assert listener(net, handler).poll() == 1 and [p["text"] for p in net.sent] == ["ok"]


def test_network_problems_never_raise_or_leak_the_token(caplog) -> None:
    def down(url, headers):
        raise TimeoutError(url)  # the URL contains the bot token

    bot = TelegramCommands("TOKEN-XYZ", "111", lambda c, a: "x", FakeClock(NOW), get=down)
    with caplog.at_level("WARNING"):
        assert bot.poll() == 0
    assert "TOKEN-XYZ" not in caplog.text
    assert listener(Net("{}", status=500)).poll() == 0
    assert listener(Net("not json")).poll() == 0
    with pytest.raises(ValueError):
        TelegramCommands("", "1", lambda c, a: "x", FakeClock(NOW))


# ---------------------------------------------------------------- live hot reload
def routed_get(clock: FakeClock, telegram: Net):
    oanda = fake_get([], clock)

    def get(url, headers):
        return telegram.get(url, headers) if "api.telegram.org" in url else oanda(url, headers)

    return get


def live(tmp_path: Path, telegram: Net):
    clock = FakeClock(datetime(2024, 1, 2, 10, 7, tzinfo=UTC))
    cfg = make_config(tmp_path, provider="oanda")
    # Create .env file for load_env to pick up OANDA_API_KEY
    (cfg / ".env").write_text("OANDA_API_KEY=test_key\n")
    env = {**ENV, "TELEGRAM_BOT_TOKEN": "TOK", "TELEGRAM_CHAT_ID": "111"}
    setup = build_live(
        load_config(cfg),
        cfg,
        env,
        db_path=tmp_path / "db" / "a.db",
        clock=clock,
        http_get=routed_get(clock, telegram),
        http_post=telegram.post,
    )
    return setup, clock


def test_approved_parameters_reach_the_running_strategy(tmp_path: Path) -> None:
    setup, _ = live(tmp_path, Net(updates()))
    strategy = setup.deps.strategies[0].strategy
    assert strategy.rsi_level == 40.0  # type: ignore[attr-defined]
    setup.overrides.set_params("trend_pullback", {"rsi_pullback_level": 38.0})
    setup.refresh()
    new = setup.deps.strategies[0].strategy
    assert new.rsi_level == 38.0 and new.ema_trend == 50  # tuned value + config value  # type: ignore[attr-defined]
    assert setup.deps.strategies[0].mode == "shadow"  # mode still comes from config


def test_bad_approved_parameters_keep_the_old_strategy(tmp_path: Path) -> None:
    setup, _ = live(tmp_path, Net(updates()))
    before = setup.deps.strategies[0].strategy
    setup.overrides.set_params("trend_pullback", {"not_a_param": 1})
    setup.refresh()
    assert setup.deps.strategies[0].strategy is before


def test_telegram_approve_changes_live_behaviour_end_to_end(tmp_path: Path) -> None:
    net = Net(updates())
    setup, clock = live(tmp_path, net)
    proposal = setup.proposals.create(
        "params",
        "trend_pullback",
        {"params": {"rsi_pullback_level": 37.0}},
        [],
        "tune",
        clock.now(),
    )
    net.body = json.dumps(
        {
            "ok": True,
            "result": [
                {
                    "update_id": 50,
                    "message": {
                        "chat": {"id": 111},
                        "text": f"/approve {proposal.id}",
                        "date": int(clock.now().timestamp()),
                    },
                }
            ],
        }
    )
    setup.refresh()  # polls Telegram, approves, replies
    assert setup.proposals.get(proposal.id).status == "approved"
    assert "Approved" in net.sent[-1]["text"]
    net.body = updates()
    setup.refresh()  # next pass notices the new overrides and rebuilds the strategy
    assert setup.deps.strategies[0].strategy.rsi_level == 37.0  # type: ignore[attr-defined]
    assert setup.proposals.items(PENDING) == []


def test_pause_from_telegram_stops_signals(tmp_path: Path) -> None:
    net = Net(updates())
    setup, clock = live(tmp_path, net)
    net.body = json.dumps(
        {
            "ok": True,
            "result": [
                {
                    "update_id": 1,
                    "message": {
                        "chat": {"id": 111},
                        "text": "/pause",
                        "date": int(clock.now().timestamp()),
                    },
                }
            ],
        }
    )
    setup.refresh()
    assert setup.deps.kill_switch.engaged()


# ---------------------------------------------------------------- CLI
def test_cli_learning_commands(tmp_path: Path, capsys) -> None:
    db = str(tmp_path / "data" / "agent.db")
    assert cli.main(["learn", "--db", db, "--no-notify", "--skip-tuning", "--skip-ml"]) == 0
    assert "Analytics: 0 resolved signals" in capsys.readouterr().out
    assert cli.main(["status", "--db", db]) == 0 and "Signals paused: no" in capsys.readouterr().out
    assert (
        cli.main(["proposals", "--db", db]) == 0
        and "No proposals waiting." in capsys.readouterr().out
    )
    ProposalStore(tmp_path / "data" / "proposals").create(
        "params",
        "trend_pullback",
        {"params": {"rsi_pullback_level": 36.0}},
        [{"name": "deflated_sharpe", "passed": True, "value": 0.95, "threshold": 0.9}],
        "tune",
        NOW,
    )
    assert cli.main(["proposals", "--db", db]) == 0
    listing = capsys.readouterr().out
    assert "[params] pending" in listing and "deflated_sharpe" in listing
    proposal_id = listing.split()[0]
    assert (
        cli.main(["approve", proposal_id, "--db", db]) == 0
        and "Approved" in capsys.readouterr().out
    )
    assert OverrideStore(tmp_path / "data" / "overrides.json").get_params("trend_pullback") == {
        "rsi_pullback_level": 36.0
    }
    assert (
        cli.main(["reject", proposal_id, "--db", db]) == 0
        and "Could not do that" in capsys.readouterr().out
    )


def test_cli_learn_can_be_switched_off(tmp_path: Path, capsys) -> None:
    config = tmp_path / "cfg"
    config.mkdir()
    for name in ("settings.yaml", "risk.yaml", "symbols.yaml", "strategies.yaml"):
        (config / name).write_text(
            (Path(__file__).resolve().parents[2] / "config" / name).read_text()
        )
    (config / "learning.yaml").write_text("enabled: false\n")
    assert cli.main(["learn", "--config-dir", str(config), "--db", str(tmp_path / "a.db")]) == 0
    assert "disabled" in capsys.readouterr().out
    assert RecordingNotifier  # imported for symmetry
