"""Regression tests for persistent state in StrategyEngine."""

from datetime import UTC, datetime, timedelta

from nexustrade.core.models import MarketContext, PortfolioState, OHLCV
from nexustrade.strategy import (
    EMACrossoverStrategy,
    StrategyAction,
    StrategyConfig,
    StrategyEngine,
)


def test_strategy_engine_suppresses_repeated_entry_for_same_active_setup() -> None:
    closes = [120.0 - i for i in range(15)] + [106.0 + i * 2.5 for i in range(1, 18)]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    bars = [
        OHLCV(
            symbol="AAPL",
            timestamp=start + timedelta(days=i),
            open=close,
            high=close + 0.5,
            low=close - 0.5,
            close=close,
            volume=10_000.0,
            timeframe="1d",
            source="test",
        )
        for i, close in enumerate(closes)
    ]
    strategy = EMACrossoverStrategy(
        StrategyConfig(
            name="ema_state_test",
            primary_timeframe="1d",
            params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
        )
    )
    signals = strategy.generate_signals(bars)
    entry_index = next(
        i for i, signal in enumerate(signals)
        if signal.action == StrategyAction.ENTRY_LONG
    )
    decision_bars = bars[: entry_index + 1]

    engine = StrategyEngine()
    engine.register_strategy(strategy)
    portfolio = PortfolioState(
        cash=100_000.0,
        positions=[],
        total_value=100_000.0,
        daily_pnl=0.0,
        total_pnl=0.0,
        open_orders=[],
    )
    context = MarketContext(
        symbol="AAPL",
        current_price=decision_bars[-1].close,
        ohlcv={"1d": decision_bars},
        technicals={},
        news=[],
        fundamentals={},
        sentiment_scores=[],
        factor_signals={},
        recent_signals=[],
        memory=[],
        portfolio=portfolio,
        config={},
    )

    first = engine.evaluate_all(context, signals=[])
    second = engine.evaluate_all(context, signals=[])

    assert first["ema_state_test"] is True
    assert second["ema_state_test"] is False

    engine.reset_state("ema_state_test")
    after_reset = engine.evaluate_all(context, signals=[])
    assert after_reset["ema_state_test"] is True
