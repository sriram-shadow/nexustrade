"""Tests for backtest engine and metrics."""

import json
import pytest
from datetime import datetime, timezone, timedelta
from pathlib import Path

from nexustrade.backtest.engine import BacktestEngine
from nexustrade.backtest.metrics import compute_metrics, BacktestMetrics
from nexustrade.backtest.report import format_report
from nexustrade.core.models import OHLCV


FIXTURES_DIR = Path(__file__).parent.parent.parent / "fixtures"


def load_aapl_data() -> list[OHLCV]:
    data = json.loads((FIXTURES_DIR / "ohlcv_aapl.json").read_text())
    return [OHLCV.from_dict(d) for d in data]


class TestBacktestMetrics:
    def test_compute_from_equity_curve(self):
        # Simple upward curve
        equity = [100000, 101000, 102000, 101500, 103000, 104000]
        trades = [{"pnl": 1000}, {"pnl": -500}, {"pnl": 1500}]
        metrics = compute_metrics(equity, trades, initial_capital=100000)

        assert metrics.total_return == pytest.approx(0.04, abs=0.001)
        assert metrics.total_trades == 3
        assert metrics.winning_trades == 2
        assert metrics.losing_trades == 1
        assert metrics.win_rate == pytest.approx(2 / 3, abs=0.01)
        assert metrics.profit_factor > 0

    def test_sharpe_ratio_positive(self):
        # Steadily increasing equity
        equity = [100000 + i * 100 for i in range(252)]
        metrics = compute_metrics(equity, [], initial_capital=100000)
        assert metrics.sharpe_ratio > 0

    def test_max_drawdown(self):
        equity = [100000, 105000, 95000, 98000, 102000]
        metrics = compute_metrics(equity, [], initial_capital=100000)
        # Max drawdown: (105000 - 95000) / 105000 ≈ 9.5%
        assert metrics.max_drawdown == pytest.approx(0.0952, abs=0.01)

    def test_empty_curve(self):
        metrics = compute_metrics([], [])
        assert metrics.total_return == 0.0
        assert metrics.total_trades == 0

    def test_profit_factor(self):
        trades = [
            {"pnl": 1000}, {"pnl": 2000}, {"pnl": -500},
        ]
        metrics = compute_metrics([100000, 103000, 102500], trades, initial_capital=100000)
        assert metrics.profit_factor == pytest.approx(6.0, abs=0.1)


class TestBacktestEngine:
    def test_buy_and_hold(self):
        data = load_aapl_data()
        engine = BacktestEngine(initial_capital=100000)
        result = engine.run_buy_and_hold(data)

        assert result.strategy_name == "buy_and_hold"
        assert result.symbol == "AAPL"
        assert result.initial_capital == 100000
        assert result.final_value > 0
        assert len(result.equity_curve) > 0
        assert result.metrics.total_trades >= 1

    def test_custom_strategy(self):
        data = load_aapl_data()
        call_count = 0

        def simple_strategy(bar, position, portfolio):
            nonlocal call_count
            call_count += 1
            if position is None and call_count == 5:
                return "buy"
            if position is not None and call_count == 20:
                return "sell"
            return None

        engine = BacktestEngine(initial_capital=100000)
        result = engine.run(data, strategy_fn=simple_strategy, strategy_name="test")

        assert result.strategy_name == "test"
        assert len(result.trades) >= 1

    def test_slippage_applied(self):
        data = load_aapl_data()[:5]

        engine_no_slip = BacktestEngine(slippage_pct=0.0, commission_pct=0.0)
        engine_with_slip = BacktestEngine(slippage_pct=0.01, commission_pct=0.0)

        def always_buy(bar, pos, port):
            return "buy" if pos is None else None

        r1 = engine_no_slip.run(data, strategy_fn=always_buy)
        r2 = engine_with_slip.run(data, strategy_fn=always_buy)

        # With slippage, should buy at higher price → lower final value
        assert r1.final_value >= r2.final_value

    def test_signal_fills_at_next_bar_open_not_signal_bar_close(self):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        data = [
            OHLCV(start + timedelta(days=i), o, h, l, c, 1000, "TEST", "1d", "test")
            for i, (o, h, l, c) in enumerate([
                (100, 102, 99, 101),
                (110, 112, 109, 111),
                (120, 122, 119, 121),
            ])
        ]
        result = BacktestEngine(
            initial_capital=10_000, commission_pct=0, slippage_pct=0
        ).run(data, strategy_fn=lambda bar, pos, portfolio: "buy" if bar.timestamp == start else None)

        trade = result.trades[0]
        assert trade["signal_date"] == start.isoformat()
        assert trade["entry_date"] == data[1].timestamp.isoformat()
        assert trade["price"] == pytest.approx(110)
        assert trade["entry_reference"] == "next_bar_open"

    def test_last_bar_signal_is_not_filled_without_a_future_bar(self):
        data = load_aapl_data()[:1]
        result = BacktestEngine().run(data, strategy_fn=lambda *_: "buy")
        assert result.trades == []
        assert result.final_value == pytest.approx(100_000)

    def test_spread_is_applied_on_both_entry_and_exit(self):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        data = [
            OHLCV(start + timedelta(days=i), o, h, l, c, 1000, "TEST", "1d", "test")
            for i, (o, h, l, c) in enumerate([
                (100, 102, 99, 101), (100, 102, 99, 101), (100, 102, 99, 101)
            ])
        ]
        result = BacktestEngine(
            initial_capital=10_000, commission_pct=0, slippage_pct=0, spread_pct=0.02
        ).run(data, strategy_fn=lambda bar, pos, portfolio: "buy" if bar.timestamp == start else ("sell" if pos is not None and bar.timestamp == data[1].timestamp else None))
        trade = result.trades[0]
        assert trade["price"] == pytest.approx(101)
        assert trade["exit_price"] == pytest.approx(99)
        assert result.final_value < 10_000

    def test_rejects_mixed_timeframe_bars(self):
        from dataclasses import replace
        data = load_aapl_data()[:2]
        data[1] = replace(data[1], timeframe="5m")
        with pytest.raises(ValueError, match="exactly one timeframe"):
            BacktestEngine().run(data)

    def test_rejects_mixed_naive_and_aware_timestamps(self):
        from dataclasses import replace
        data = load_aapl_data()[:2]
        data[1] = replace(data[1], timestamp=data[1].timestamp.replace(tzinfo=None))
        with pytest.raises(ValueError, match="cannot mix timezone-aware and naive"):
            BacktestEngine().run(data)

    def test_duplicate_timestamps_are_rejected(self):
        from dataclasses import replace

        data = load_aapl_data()[:2]
        data[1] = replace(data[1], timestamp=data[0].timestamp)
        with pytest.raises(ValueError, match="strictly increasing and unique"):
            BacktestEngine().run(data)

    def test_stop_loss_triggers_at_level_and_records_reason(self):
        from nexustrade.backtest.engine import BacktestSignal
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        data = [OHLCV(start + timedelta(days=i), o, h, l, c, 1000, "TEST", "1d", "test") for i,(o,h,l,c) in enumerate([(100,103,99,102),(102,104,94,100),(100,102,98,101)])]
        result = BacktestEngine(initial_capital=10000, commission_pct=0, slippage_pct=0).run(data, strategy_fn=lambda bar,pos,port: BacktestSignal("buy", stop_loss_price=95) if pos is None and bar.timestamp == start else None)
        assert result.trades[0]["exit_price"] == pytest.approx(95)
        assert result.trades[0]["exit_reason"] == "stop_loss"

    def test_take_profit_gap_fills_at_open(self):
        from nexustrade.backtest.engine import BacktestSignal
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        data = [OHLCV(start + timedelta(days=i), o, h, l, c, 1000, "TEST", "1d", "test") for i,(o,h,l,c) in enumerate([(100,103,99,102),(110,115,109,114),(114,116,113,115)])]
        result = BacktestEngine(initial_capital=10000, commission_pct=0, slippage_pct=0).run(data, strategy_fn=lambda bar,pos,port: BacktestSignal("buy", take_profit_price=108) if pos is None and bar.timestamp == start else None)
        assert result.trades[0]["exit_price"] == pytest.approx(110)
        assert result.trades[0]["exit_reason"] == "take_profit_gap"

    def test_stop_loss_gap_fills_at_bar_open(self):
        from nexustrade.backtest.engine import BacktestSignal
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        data = [OHLCV(start + timedelta(days=i), o, h, l, c, 1000, "TEST", "1d", "test") for i,(o,h,l,c) in enumerate([(100,103,99,102),(90,94,88,92),(92,95,91,94)])]
        result = BacktestEngine(initial_capital=10000, commission_pct=0, slippage_pct=0).run(data, strategy_fn=lambda bar,pos,port: BacktestSignal("buy", stop_loss_price=95) if pos is None and bar.timestamp == start else None)
        trade = result.trades[0]
        assert trade["exit_price"] == pytest.approx(90)
        assert trade["exit_reason"] == "stop_loss_gap"
        assert trade["exit_reference"] == "bar_open_gap"

    def test_intrabar_take_profit_fills_at_target_level(self):
        from nexustrade.backtest.engine import BacktestSignal
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        data = [OHLCV(start + timedelta(days=i), o, h, l, c, 1000, "TEST", "1d", "test") for i,(o,h,l,c) in enumerate([(100,103,99,102),(102,112,101,109),(109,111,108,110)])]
        result = BacktestEngine(initial_capital=10000, commission_pct=0, slippage_pct=0).run(data, strategy_fn=lambda bar,pos,port: BacktestSignal("buy", take_profit_price=110) if pos is None and bar.timestamp == start else None)
        trade = result.trades[0]
        assert trade["exit_price"] == pytest.approx(110)
        assert trade["exit_reason"] == "take_profit"
        assert trade["exit_reference"] == "intrabar"

    def test_stop_wins_when_stop_and_target_both_hit_same_bar(self):
        from nexustrade.backtest.engine import BacktestSignal
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        data = [OHLCV(start + timedelta(days=i), o, h, l, c, 1000, "TEST", "1d", "test") for i,(o,h,l,c) in enumerate([(100,103,99,102),(102,112,94,105),(105,108,104,107)])]
        result = BacktestEngine(initial_capital=10000, commission_pct=0, slippage_pct=0).run(data, strategy_fn=lambda bar,pos,port: BacktestSignal("buy", stop_loss_price=95, take_profit_price=110) if pos is None and bar.timestamp == start else None)
        assert result.trades[0]["exit_price"] == pytest.approx(95)
        assert result.trades[0]["exit_reason"] == "stop_loss_ambiguous_bar"

    def test_rejects_stop_loss_not_below_signal_close(self):
        from nexustrade.backtest.engine import BacktestSignal
        data = load_aapl_data()[:3]
        bad = BacktestSignal("buy", stop_loss_price=data[0].close + 1)
        with pytest.raises(ValueError, match="stop-loss must be below"):
            BacktestEngine().run(data, strategy_fn=lambda *_: bad)

    def test_rejects_take_profit_not_above_signal_close(self):
        from nexustrade.backtest.engine import BacktestSignal
        data = load_aapl_data()[:3]
        bad = BacktestSignal("buy", take_profit_price=data[0].close - 1)
        with pytest.raises(ValueError, match="take-profit must be above"):
            BacktestEngine().run(data, strategy_fn=lambda *_: bad)

    def test_empty_data(self):
        engine = BacktestEngine()
        result = engine.run([])
        assert result.final_value == 100000
        assert result.metrics.total_trades == 0


class TestBacktestReport:
    def test_report_generation(self):
        data = load_aapl_data()
        engine = BacktestEngine()
        result = engine.run_buy_and_hold(data)
        report = format_report(result)

        assert "Backtest Report" in report
        assert "AAPL" in report
        assert "Total Return" in report
        assert "Sharpe Ratio" in report


class TestBacktestAccountingHardening:
    def test_final_liquidation_updates_final_equity(self):
        data = load_aapl_data()[:5]
        result = BacktestEngine().run_buy_and_hold(data)

        assert result.final_value == pytest.approx(result.equity_curve[-1])
        assert result.metrics.total_return == pytest.approx(
            (result.final_value - result.initial_capital) / result.initial_capital
        )

    def test_trade_pnl_includes_entry_and_exit_commissions(self):
        data = load_aapl_data()[:5]
        result = BacktestEngine(
            initial_capital=100000, commission_pct=0.01, slippage_pct=0
        ).run_buy_and_hold(data)

        trade = result.trades[0]
        expected = (
            trade["qty"] * trade["exit_price"]
            - trade["exit_commission"]
            - trade["qty"] * trade["price"]
            - trade["commission"]
        )
        assert trade["pnl"] == pytest.approx(expected)
        assert result.final_value - result.initial_capital == pytest.approx(trade["pnl"])

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"initial_capital": 0},
            {"initial_capital": float("nan")},
            {"commission_pct": -0.01},
            {"commission_pct": float("inf")},
            {"slippage_pct": 1.0},
            {"slippage_pct": -0.01},
            {"spread_pct": -0.01},
            {"spread_pct": 1.0},
            {"spread_pct": 0.5, "slippage_pct": 0.75},
        ],
    )
    def test_rejects_invalid_engine_configuration(self, kwargs):
        with pytest.raises(ValueError):
            BacktestEngine(**kwargs)

    def test_rejects_invalid_strategy_action(self):
        data = load_aapl_data()[:2]
        with pytest.raises(ValueError, match="strategy_fn"):
            BacktestEngine().run(data, strategy_fn=lambda *_: "short")

    def test_rejects_non_finite_market_bar(self):
        from dataclasses import replace

        data = load_aapl_data()[:2]
        data[0] = replace(data[0], close=float("nan"))
        with pytest.raises(ValueError, match="non-finite"):
            BacktestEngine().run(data)

    def test_rejects_inconsistent_ohlc_bar(self):
        from dataclasses import replace

        data = load_aapl_data()[:2]
        data[0] = replace(data[0], high=data[0].low - 1)
        with pytest.raises(ValueError, match="invalid high"):
            BacktestEngine().run(data)

    def test_rejects_mixed_symbols(self):
        from dataclasses import replace

        data = load_aapl_data()[:2]
        data[1] = replace(data[1], symbol="MSFT")
        with pytest.raises(ValueError, match="exactly one symbol"):
            BacktestEngine().run(data)
