"""Deterministic contract, annualization, edge-case, and consumer parity tests."""

from __future__ import annotations

import math
import sys
import types
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from nexustrade.backtest.engine import BacktestEngine, BacktestResult
from nexustrade.backtest.metrics import (
    BacktestMetrics,
    compute_metrics,
    resolve_annualization_periods,
)
from nexustrade.backtest.report import format_report
from nexustrade.cli.main import _format_backtest_table
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote
from nexustrade.runtime.backtest_runner import _result_to_dict, run_backtest
from nexustrade.runtime.state import RuntimeState, reset_runtime_state
from nexustrade.web.app import app


def _make_bars(
    closes: list[float],
    *,
    symbol: str = "RELIANCE.NS",
    timeframe: str = "1d",
    step: timedelta = timedelta(days=1),
) -> list[OHLCV]:
    start = datetime(2025, 1, 1, 9, 15, tzinfo=UTC)
    bars: list[OHLCV] = []
    for i, c in enumerate(closes):
        bars.append(
            OHLCV(
                timestamp=start + i * step,
                open=c,
                high=c * 1.01,
                low=c * 0.99,
                close=c,
                volume=1000.0,
                symbol=symbol,
                timeframe=timeframe,
                source="synthetic",
            )
        )
    return bars


class _StubDataProvider(DataProviderInterface):
    def __init__(self, bars: list[OHLCV]) -> None:
        self._bars = bars

    @property
    def name(self) -> str:
        return "stub_provider"

    @property
    def supported_markets(self) -> list[str]:
        return ["india_equity", "us_equity", "forex", "precious_metals"]

    async def get_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> list[OHLCV]:
        return list(self._bars)

    async def get_quote(self, symbol: str) -> Quote:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. Hand-calculated deterministic verification
# ---------------------------------------------------------------------------


class TestDeterministicCalculations:
    def test_hand_calculated_daily_metrics(self) -> None:
        # Equity curve: returns [+10%, -10%, +10%, -5%] over 4 periods (daily, 252/yr)
        equity = [100_000.0, 110_000.0, 99_000.0, 108_900.0, 103_455.0]
        trades = [
            {
                "qty": 100.0,
                "price": 200.0,
                "commission": 0.0,
                "pnl": 6000.0,
                "entry_date": "2025-01-02T00:00:00+00:00",
                "exit_date": "2025-01-04T00:00:00+00:00",
            },
            {
                "qty": 100.0,
                "price": 200.0,
                "commission": 0.0,
                "pnl": -2545.0,
                "entry_date": "2025-01-05T00:00:00+00:00",
                "exit_date": "2025-01-06T00:00:00+00:00",
            },
        ]

        m = compute_metrics(
            equity, trades, initial_capital=100_000.0, risk_free_rate=0.0, timeframe="1d"
        )

        expected_total_return = 0.03455
        expected_years = 4.0 / 252.0
        expected_ann = (1.03455 ** (252.0 / 4.0)) - 1.0
        expected_period_vol = math.sqrt(0.010625)
        expected_vol = expected_period_vol * math.sqrt(252.0)
        expected_sharpe = (0.0125 / expected_period_vol) * math.sqrt(252.0)
        expected_downside_dev = math.sqrt(0.0125 / 4.0)
        expected_sortino = (0.0125 / expected_downside_dev) * math.sqrt(252.0)
        expected_calmar = expected_ann / 0.10

        assert m.total_return == pytest.approx(expected_total_return)
        assert m.total_return_pct == pytest.approx(3.455)
        assert m.years_covered == pytest.approx(expected_years)
        assert m.annualized_return == pytest.approx(expected_ann)
        assert m.annualized_return_pct == pytest.approx(expected_ann * 100.0)
        assert m.volatility == pytest.approx(expected_vol)
        assert m.sharpe_ratio == pytest.approx(expected_sharpe)
        assert m.sortino_ratio == pytest.approx(expected_sortino)
        assert m.max_drawdown == pytest.approx(0.10)
        assert m.max_drawdown_pct == pytest.approx(10.0)
        assert m.max_drawdown_duration_bars == 3
        assert m.max_drawdown_duration_days == pytest.approx(3.0)
        assert m.calmar_ratio == pytest.approx(expected_calmar)

        assert m.total_trades == 2
        assert m.num_trades == 2
        assert m.win_rate == pytest.approx(0.5)
        assert m.win_rate_pct == pytest.approx(50.0)
        assert m.expectancy == pytest.approx(1727.5)
        assert m.avg_trade_return == pytest.approx(0.086375)
        assert m.avg_trade_pct == pytest.approx(8.6375)
        assert m.profit_factor == pytest.approx(6000.0 / 2545.0)
        assert m.trade_frequency_per_year == pytest.approx(126.0)
        assert m.avg_holding_period_days == pytest.approx(1.5)

    def test_risk_free_rate_affects_sharpe_and_sortino(self) -> None:
        equity = [100_000.0, 110_000.0, 99_000.0, 108_900.0, 103_455.0]
        m_zero = compute_metrics(equity, [], initial_capital=100_000.0, risk_free_rate=0.0)
        m_four = compute_metrics(equity, [], initial_capital=100_000.0, risk_free_rate=0.04)

        assert m_zero.sharpe_ratio is not None and m_four.sharpe_ratio is not None
        assert m_zero.sortino_ratio is not None and m_four.sortino_ratio is not None
        assert m_four.sharpe_ratio < m_zero.sharpe_ratio
        assert m_four.sortino_ratio < m_zero.sortino_ratio

    def test_intraday_holding_period_is_fractional_days(self) -> None:
        equity = [100_000.0, 101_000.0, 102_000.0]
        trades = [
            {
                "pnl": 1000.0,
                "entry_date": "2025-01-02T09:15:00+00:00",
                "exit_date": "2025-01-02T15:15:00+00:00",  # 6 hours = 0.25 days
            }
        ]
        m = compute_metrics(equity, trades, timeframe="1h", market="india_equity")
        assert m.avg_holding_period_days == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 2. Timeframe- and market-aware annualization
# ---------------------------------------------------------------------------


class TestTimeframeAnnualization:
    @pytest.mark.parametrize(
        "timeframe,market,expected_ppy",
        [
            ("1d", "india_equity", 252.0),
            ("1d", "us_equity", 252.0),
            ("1d", "forex", 260.0),
            ("1d", "precious_metals", 260.0),
            ("1d", "crypto", 365.0),
            ("15m", "india_equity", 6300.0),      # 25 bars/day * 252
            ("15m", "us_equity", 6552.0),         # 26 bars/day * 252
            ("15m", "forex", 24960.0),            # 96 bars/day * 260
            ("1h", "india_equity", 1575.0),       # 6.25 bars/day * 252
            ("1h", "us_equity", 1638.0),          # 6.5 bars/day * 252
            ("1h", "precious_metals", 6240.0),    # 24 bars/day * 260
            ("4h", "india_equity", 393.75),
            ("4h", "us_equity", 409.5),
            ("4h", "forex", 1560.0),              # 6 bars/day * 260
            ("4h", "crypto", 2190.0),             # 6 bars/day * 365
        ],
    )
    def test_resolve_annualization_periods(
        self, timeframe: str, market: str, expected_ppy: float
    ) -> None:
        ppy, _ = resolve_annualization_periods(timeframe=timeframe, market=market)
        assert ppy == pytest.approx(expected_ppy)

    @pytest.mark.parametrize("timeframe", ["15m", "1h", "4h", "1d"])
    def test_intraday_curves_scale_consistently_with_timeframe(self, timeframe: str) -> None:
        equity = [100_000.0, 100_500.0, 100_200.0, 101_000.0, 101_200.0]
        trades = [{"pnl": 1200.0}]
        m = compute_metrics(
            equity, trades, initial_capital=100_000.0, risk_free_rate=0.0,
            timeframe=timeframe, market="india_equity",
        )
        expected_ppy, _ = resolve_annualization_periods(timeframe, "india_equity")
        assert m.periods_per_year == pytest.approx(expected_ppy)
        assert m.trade_frequency_per_year == pytest.approx(1.0 / (4.0 / expected_ppy))
        assert m.annualized_return == pytest.approx((1.012 ** (expected_ppy / 4.0)) - 1.0)

    def test_unknown_timeframe_rejected_without_explicit_periods(self) -> None:
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            resolve_annualization_periods(timeframe="2h", market="india_equity")

        ppy, _ = resolve_annualization_periods(
            timeframe="2h", market="india_equity", periods_per_year=750.0
        )
        assert ppy == 750.0


# ---------------------------------------------------------------------------
# 3. Edge cases and numeric safety
# ---------------------------------------------------------------------------


class TestMetricEdgeCases:
    def test_empty_and_single_observation_curves(self) -> None:
        for curve in ([], [100_000.0]):
            m = compute_metrics(curve, [], initial_capital=100_000.0)
            assert m.total_return == 0.0
            assert m.annualized_return is None
            assert m.sharpe_ratio is None
            assert m.sortino_ratio is None
            assert m.calmar_ratio is None
            assert m.trade_frequency_per_year is None
            assert m.total_trades == 0

    def test_two_observations_has_total_return_but_no_annualization(self) -> None:
        m = compute_metrics([100_000.0, 102_000.0], [{"pnl": 2000.0}], timeframe="15m")
        assert m.total_return == pytest.approx(0.02)
        assert m.annualized_return is None
        assert m.sharpe_ratio is None
        assert m.sortino_ratio is None
        assert m.trade_frequency_per_year is None

    def test_all_winning_trades_and_zero_downside(self) -> None:
        equity = [100_000.0, 101_000.0, 102_000.0, 103_000.0]
        trades = [{"pnl": 1000.0}, {"pnl": 2000.0}]
        m = compute_metrics(equity, trades, risk_free_rate=0.0)
        assert m.win_rate == 1.0
        assert m.profit_factor is None  # zero gross losses
        assert m.sortino_ratio is None  # zero downside deviation
        assert m.calmar_ratio is None   # zero drawdown
        assert m.expectancy == 1500.0

    def test_all_losing_trades(self) -> None:
        equity = [100_000.0, 99_000.0, 97_000.0, 96_000.0]
        trades = [{"pnl": -1000.0}, {"pnl": -3000.0}]
        m = compute_metrics(equity, trades, risk_free_rate=0.0)
        assert m.win_rate == 0.0
        assert m.profit_factor == 0.0
        assert m.expectancy == -2000.0
        assert m.max_drawdown == pytest.approx(0.04)
        assert m.max_drawdown_duration_bars == 3

    def test_zero_volatility_curve(self) -> None:
        equity = [100_000.0, 100_000.0, 100_000.0, 100_000.0]
        m = compute_metrics(equity, [])
        assert m.volatility == 0.0
        assert m.sharpe_ratio is None
        assert m.sortino_ratio is None
        assert m.max_drawdown == 0.0
        assert m.max_drawdown_duration_bars == 0

    def test_overflow_annualization_returns_none_not_inf(self) -> None:
        # Doubling in 2 15-minute bars on a 24/5 market would overflow 2^(24960/2).
        m = compute_metrics(
            [100_000.0, 150_000.0, 200_000.0],
            [],
            timeframe="15m",
            market="forex",
        )
        assert m.total_return == pytest.approx(1.0)
        assert m.annualized_return is None

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite_inputs(self, bad_val: float) -> None:
        with pytest.raises(ValueError):
            compute_metrics([100_000.0, bad_val], [])
        with pytest.raises(ValueError):
            compute_metrics([100_000.0, 101_000.0], [{"pnl": bad_val}])
        with pytest.raises(ValueError):
            compute_metrics([100_000.0, 101_000.0], [], initial_capital=bad_val)

    def test_rejects_missing_trade_pnl(self) -> None:
        with pytest.raises(ValueError, match="pnl"):
            compute_metrics([100_000.0, 101_000.0], [{"qty": 1}])


# ---------------------------------------------------------------------------
# 4. Consumer parity: Engine -> Runner -> API -> CLI -> Report -> Dashboard
# ---------------------------------------------------------------------------


def _import_dashboard_helpers():
    if "streamlit" not in sys.modules:
        st = types.ModuleType("streamlit")
        st.sidebar = types.SimpleNamespace(**{
            k: MagicMock() for k in ("title", "caption", "radio", "divider", "subheader", "columns", "button", "selectbox", "expander", "error", "warning", "success", "info")
        })
        for attr in (
            "set_page_config", "title", "caption", "subheader", "divider",
            "metric", "info", "warning", "error", "success", "toast", "json",
            "markdown", "dataframe", "line_chart", "area_chart", "bar_chart",
            "container", "expander", "radio", "selectbox", "text_input",
            "number_input", "slider", "checkbox", "form", "form_submit_button",
            "button", "spinner", "file_uploader", "download_button",
            "data_editor", "session_state", "rerun", "text_area", "tabs",
            "columns", "stop", "multiselect", "select_slider",
        ):
            setattr(st, attr, MagicMock())
        sys.modules["streamlit"] = st

    with patch("httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.get.side_effect = httpx.ConnectError("offline")
        mock_client.post.side_effect = httpx.ConnectError("offline")
        from nexustrade.web.dashboard import _format_backtest_summary_cards
    return _format_backtest_summary_cards


class TestConsumerParity:
    async def test_all_consumers_report_identical_canonical_metrics(self) -> None:
        # 55 1h bars: steady rise then dip then recovery so SMA(20/50) triggers
        closes = (
            [100.0] * 30
            + [90.0 + i * 1.5 for i in range(15)]
            + [112.0 - i * 2.0 for i in range(10)]
        )
        bars = _make_bars(closes, symbol="RELIANCE.NS", timeframe="1h", step=timedelta(hours=1))
        provider = _StubDataProvider(bars)
        state = RuntimeState()

        start = bars[0].timestamp
        end = bars[-1].timestamp
        runner_result = await run_backtest(
            symbol="RELIANCE.NS",
            timeframe="1h",
            start=start,
            end=end,
            data_provider=provider,
            initial_capital=100_000.0,
            commission_pct=0.001,
            slippage_pct=0.001,
            state=state,
            market="india_equity",
        )
        m = runner_result["metrics"]

        # Verify runner used timeframe-aware annualization (1575 for NSE 1h)
        assert m["periods_per_year"] == pytest.approx(1575.0)
        assert m["total_trades"] == m["num_trades"]
        assert m["total_return_pct"] == pytest.approx(m["total_return"] * 100.0)
        assert m["max_drawdown_pct"] == pytest.approx(m["max_drawdown"] * 100.0)
        assert m["win_rate_pct"] == pytest.approx(m["win_rate"] * 100.0)
        assert m["benchmark_return"] is not None
        assert m["excess_return"] == pytest.approx(m["total_return"] - m["benchmark_return"])

        # Reconstruct BacktestResult to verify report.py uses same numbers
        metrics_obj = BacktestMetrics(**{
            k: v for k, v in m.items() if k in BacktestMetrics.__dataclass_fields__
        })
        bt_result = BacktestResult(
            strategy_name=runner_result["strategy_name"],
            symbol="RELIANCE.NS",
            start_date=runner_result["start_date"],
            end_date=runner_result["end_date"],
            initial_capital=100_000.0,
            final_value=runner_result["final_value"],
            metrics=metrics_obj,
            equity_curve=runner_result["equity_curve"],
            trades=runner_result["trades"],
        )
        text_report = format_report(bt_result)
        assert f"{m['total_return_pct']:.2f}%" in text_report
        assert f"Total Trades:     {m['total_trades']}" in text_report
        assert "1575 periods/yr" in text_report

        # CLI Rich table renders exact same canonical metrics
        table = _format_backtest_table(runner_result, m)
        rendered_cli = "\n".join(str(cell) for col in table.columns for cell in col._cells)
        assert f"{m['total_return_pct']:.2f} %" in rendered_cli
        assert str(m["total_trades"]) in rendered_cli

        # Dashboard cards render exact same canonical metrics
        format_cards = _import_dashboard_helpers()
        cards = dict(format_cards(m))
        assert cards["Return"] == f"{m['total_return_pct']:.2f}%"
        assert cards["Max DD"] == f"{m['max_drawdown_pct']:.2f}%"
        assert cards["Trades"] == str(m["total_trades"])

    def test_api_backtest_endpoint_returns_canonical_metrics(self, monkeypatch) -> None:
        reset_runtime_state()
        bars = _make_bars([100.0, 102.0, 104.0, 103.0, 106.0], timeframe="1d")

        class _MockYahoo:
            name = "yahoo"

            def __init__(self, cfg):
                pass

            async def get_ohlcv(self, symbol, timeframe, start, end):
                return bars

        import nexustrade.data.adapters.yahoo as yahoo_mod
        monkeypatch.setattr(yahoo_mod, "YahooFinanceAdapter", _MockYahoo)

        client = TestClient(app)
        resp = client.post("/backtest/run", json={
            "symbol": "RELIANCE.NS",
            "timeframe": "1d",
            "days": 10,
            "market": "india_equity",
        })
        assert resp.status_code == 200
        metrics = resp.json()["metrics"]
        assert "total_return" in metrics
        assert "total_return_pct" in metrics
        assert "total_trades" in metrics
        assert metrics["total_trades"] == metrics["num_trades"]
        assert metrics["periods_per_year"] == 252.0
        assert "expectancy" in metrics
        assert "sortino_ratio" in metrics
        reset_runtime_state()

    async def test_empty_bars_runner_returns_full_canonical_schema(self) -> None:
        provider = _StubDataProvider([])
        state = RuntimeState()
        now = datetime.now(UTC)
        res = await run_backtest(
            symbol="RELIANCE.NS",
            timeframe="15m",
            start=now - timedelta(days=5),
            end=now,
            data_provider=provider,
            state=state,
            market="india_equity",
        )
        m = res["metrics"]
        assert m["total_trades"] == 0
        assert m["num_trades"] == 0
        assert m["total_return"] == 0.0
        assert m["total_return_pct"] == 0.0
        assert m["periods_per_year"] == 6300.0
        assert m["annualized_return"] is None

    def test_result_to_dict_delegates_to_canonical_serializer(self) -> None:
        m = compute_metrics(
            [100_000.0, 105_000.0, 102_000.0, 108_000.0],
            [{"pnl": 8000.0}],
            risk_free_rate=0.0,
            timeframe="1h",
            market="us_equity",
        )
        bt = BacktestResult(
            strategy_name="demo",
            symbol="AAPL",
            start_date="2025-01-01T00:00:00+00:00",
            end_date="2025-01-02T00:00:00+00:00",
            initial_capital=100_000.0,
            final_value=108_000.0,
            metrics=m,
            equity_curve=[100_000.0, 105_000.0, 102_000.0, 108_000.0],
            trades=[{"pnl": 8000.0}],
        )
        assert _result_to_dict(bt)["metrics"] == m.to_dict()
