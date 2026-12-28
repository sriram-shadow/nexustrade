# Live Gold Opportunity Finder

The Streamlit dashboard includes a Gold Opportunity Finder page. It scans
international spot gold (XAUUSD) on independent 15-minute, 1-hour, and
4-hour charts. The default run fetches each timeframe through the configured
data router (Deriv primary, Biquote OHLC fallback) and excludes the currently
forming candle.

The latest closed candle on each timeframe is screened with EMA20/EMA50,
RSI14, ATR14, trend pullback, and prior-20-candle breakout conditions. One
combined prompt is sent to the configured fast LLM channel for a structured
second opinion. The request is primary-model-only: it does not cascade to
fallback models. Invalid JSON or unsupported output values are rejected.

## Run

1. Start the FastAPI backend and Streamlit dashboard as usual.
2. Open Gold Opportunity Finder from Streamlit's multipage navigation.
3. Initialize the paper runtime if it has not already been initialized.
4. Select 15m, 1h, and/or 4h and click Scan live gold market.

The endpoint is POST /opportunities/scan. It only fetches OHLCV and calls the
LLM. It does not run a trading tick, create strategy signals, create orders,
or execute anything.

## Important limitations

- This first integration supports XAUUSD spot only. MCX Gold requires the
  exact active MCX contract symbol to be configured and validated; the demo
  config currently has no MCX symbol.
- Multi-timeframe charts are different views of the same XAUUSD spot market,
  not separate gold instruments.
- Screening scores are heuristic, not calibrated probabilities.
- The LLM review is a second opinion, not a trade signal or approval.
- Live data analysis does not imply live trading. The runtime remains paper
  broker only and manual approval remains required.
- Provider maintenance gaps and missing candles are not filled or fabricated.
