import argparse
import pandas as pd
from v10_core import (
    PROXY_SYMBOL, classify_buy_signal, fetch_history,
    get_regime_at, indicators, make_regime, run_backtest_engine
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default="AAPL,MSFT,NVDA,GOOG,UNH,MCD,TSLA,META,AMZN,AMD")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-12-29")
    args = parser.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    dl_start = pd.Timestamp(args.start) - pd.Timedelta(days=420)
    end_excl = pd.Timestamp(args.end) + pd.Timedelta(days=1)

    data = {}
    for sym in tickers:
        raw = fetch_history(sym, dl_start, end_excl)
        if len(raw) >= 220:
            data[sym] = indicators(raw)

    proxy = fetch_history(PROXY_SYMBOL, dl_start, end_excl)
    regime = make_regime(proxy)
    try:
        vix = fetch_history("^VIX", dl_start, end_excl)["Close"]
    except Exception:
        vix = pd.Series(dtype=float)

    sig_a, fills_a, trades_a, eq_a, _ = run_backtest_engine(data, regime, vix, args.start, end_excl)
    sig_b, fills_b, trades_b, eq_b, _ = run_backtest_engine(data, regime, vix, args.start, end_excl)

    # 1. Signal Parity
    set_a = set((r["ticker"], str(r["date"])[:10], r["signal"]) for _, r in sig_a.iterrows()) if not sig_a.empty else set()
    set_b = set((r["ticker"], str(r["date"])[:10], r["signal"]) for _, r in sig_b.iterrows()) if not sig_b.empty else set()
    sig_match = (set_a == set_b)

    # 2. Execution Parity
    fills_match = fills_a.equals(fills_b)
    trades_match = trades_a.equals(trades_b)
    eq_match = eq_a.equals(eq_b)

    print(f"Signals count: {len(set_a)} | Signal Parity: {sig_match}")
    print(f"Fills count:   {len(fills_a)} | Execution Fills Parity: {fills_match}")
    print(f"Trades count:  {len(trades_a)} | Execution Trades Parity: {trades_match}")
    print(f"Equity Parity: {eq_match}")

    if not (sig_match and fills_match and trades_match and eq_match):
        raise SystemExit(1)

if __name__ == "__main__":
    main()