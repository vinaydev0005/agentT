"""verify_staging: the gate between download artifacts and seeding (Finding 1).

The staged 15m file starts with a `# format_version: 2` header, so the loader
must parse it with comment handling — a bare `pd.read_csv` misparses it into a
single column named after the header and crashes on the OHLC columns (the
KeyError the full pipeline died on). These tests pin the verifier to the REAL
loader (`_load_staging`) and to loud, per-pair reporting.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagent.adapters.data.seed import (
    _load_staging,
    _staging_path,
    _write_staging,
    verify_staging,
)

SYMBOL = "EUR_USD"


def _frame(ts: pd.DatetimeIndex, closes: list[float]) -> pd.DataFrame:
    n = len(ts)
    return pd.DataFrame(
        {
            "open": [float(c) for c in closes],
            "high": [float(c) + 0.001 for c in closes],
            "low": [float(c) - 0.001 for c in closes],
            "close": [float(c) for c in closes],
            "volume": [100.0] * n,
        },
        index=pd.DatetimeIndex(ts, tz="UTC"),
    )


def _times(n: int, start: str = "2025-06-02 08:00") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="15min", tz="UTC")


def test_versioned_staging_file_passes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_staging(_frame(_times(4), [1.1, 1.2, 1.3, 1.4]), _staging_path(data_dir, SYMBOL))
    checks = verify_staging([SYMBOL], data_dir)
    assert len(checks) == 1
    check = checks[0]
    assert check.symbol == SYMBOL
    assert check.ok is True
    assert check.bars == 4
    # The verifier must accept exactly the bytes the real loader accepts...
    assert _load_staging(_staging_path(data_dir, SYMBOL)) is not None


def test_staging_with_nan_prices_is_rejected(tmp_path: Path) -> None:
    """A NaN bar in the staging file must fail verification loudly."""
    data_dir = tmp_path / "data"
    frame = _frame(_times(3), [1.1, 1.2, 1.3])
    frame.iloc[1, frame.columns.get_loc("close")] = float("nan")
    _write_staging(frame, _staging_path(data_dir, SYMBOL))
    checks = verify_staging([SYMBOL], data_dir)
    assert checks[0].ok is False
    assert "NaN" in checks[0].reason


def test_staging_with_non_positive_prices_is_rejected(tmp_path: Path) -> None:
    """Non-positive prices are corruption: they must fail verification."""
    data_dir = tmp_path / "data"
    frame = _frame(_times(3), [1.1, 1.2, 1.3])
    frame.iloc[1, frame.columns.get_loc("open")] = 0.0
    _write_staging(frame, _staging_path(data_dir, SYMBOL))
    checks = verify_staging([SYMBOL], data_dir)
    assert checks[0].ok is False
    assert "non-positive" in checks[0].reason


def test_staging_with_missing_ohlc_column_is_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    frame = _frame(_times(2), [1.1, 1.2])
    frame = frame.drop(columns=["low"])
    _write_staging(frame, _staging_path(data_dir, SYMBOL))
    checks = verify_staging([SYMBOL], data_dir)
    assert checks[0].ok is False
    assert "low" in checks[0].reason


def test_unversioned_staging_file_is_rejected(tmp_path: Path) -> None:
    """Old-format staging (no version header) is never trusted (Finding G)."""
    data_dir = tmp_path / "data"
    path = _staging_path(data_dir, SYMBOL)
    path.parent.mkdir(parents=True)
    _frame(_times(2), [1.1, 1.2]).to_csv(path, index_label="time")
    checks = verify_staging([SYMBOL], data_dir)
    assert checks[0].ok is False
    assert _load_staging(path) is None  # the real loader rejects it too


def test_missing_staging_file_is_reported_not_crashed(tmp_path: Path) -> None:
    """A pair with no staging file is listed as failing; the verifier returns."""
    checks = verify_staging([SYMBOL], tmp_path / "data")
    assert checks[0].ok is False
    assert "no staging file" in checks[0].reason


def test_each_pair_is_reported_and_a_bad_pair_never_hides_a_good_one(
    tmp_path: Path,
) -> None:
    """One corrupt pair must not crash the sweep or mask the healthy pair."""
    data_dir = tmp_path / "data"
    _write_staging(_frame(_times(4), [1.1, 1.2, 1.3, 1.4]), _staging_path(data_dir, "EUR_USD"))
    gbp_path = _staging_path(data_dir, "GBP_USD")
    gbp_path.parent.mkdir(parents=True, exist_ok=True)
    _frame(_times(2), [1.1, 1.2]).to_csv(gbp_path, index_label="time")  # unversioned
    checks = verify_staging(["EUR_USD", "GBP_USD"], data_dir)
    by_symbol = {c.symbol: c for c in checks}
    assert by_symbol["EUR_USD"].ok is True
    assert by_symbol["GBP_USD"].ok is False


def test_cli_verify_staging_exits_zero_when_a_pair_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import tradingagent.cli as cli

    data_dir = tmp_path / "data"
    _write_staging(_frame(_times(4), [1.1, 1.2, 1.3, 1.4]), _staging_path(data_dir, SYMBOL))
    monkeypatch.setattr(
        "tradingagent.config.loader.load_config",
        lambda config_dir: SimpleNamespace(
            symbols=SimpleNamespace(forex=SimpleNamespace(symbols=[SYMBOL]))
        ),
    )
    args = argparse.Namespace(config_dir="config", db=str(data_dir / "agent.db"))
    rc = cli._cmd_verify_staging(args)
    out = capsys.readouterr().out
    assert rc == 0
    assert "OK" in out and SYMBOL in out
    assert "1/1" in out


def test_cli_verify_staging_fails_with_no_valid_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Zero valid pairs => exit 1 and a clear failure line (never seed, never learn)."""
    import tradingagent.cli as cli

    data_dir = tmp_path / "data"
    # unversioned staging: rejected
    staging_path = _staging_path(data_dir, SYMBOL)
    staging_path.parent.mkdir(parents=True)
    _frame(_times(2), [1.1, 1.2]).to_csv(staging_path, index_label="time")
    monkeypatch.setattr(
        "tradingagent.config.loader.load_config",
        lambda config_dir: SimpleNamespace(
            symbols=SimpleNamespace(forex=SimpleNamespace(symbols=[SYMBOL]))
        ),
    )
    args = argparse.Namespace(config_dir="config", db=str(data_dir / "agent.db"))
    rc = cli._cmd_verify_staging(args)
    out = capsys.readouterr().out
    assert rc == 1
    assert "0/1" in out
    assert "no pair" in out.lower()


def test_cli_verify_staging_lists_every_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """One line per configured pair, failing pairs included."""
    import tradingagent.cli as cli

    data_dir = tmp_path / "data"
    _write_staging(_frame(_times(4), [1.1, 1.2, 1.3, 1.4]), _staging_path(data_dir, SYMBOL))
    monkeypatch.setattr(
        "tradingagent.config.loader.load_config",
        lambda config_dir: SimpleNamespace(
            symbols=SimpleNamespace(forex=SimpleNamespace(symbols=[SYMBOL, "USD_JPY"]))
        ),
    )
    args = argparse.Namespace(config_dir="config", db=str(data_dir / "agent.db"))
    cli._cmd_verify_staging(args)
    out = capsys.readouterr().out
    assert f"{SYMBOL}:" in out
    assert "USD_JPY:" in out
