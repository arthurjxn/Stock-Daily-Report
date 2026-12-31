import argparse
import os
import pandas as pd


def build_buy_recommendations(
    candidates_df: pd.DataFrame,
    available_cash: float,
    holdings_market_value: float = 0.0,
    current_open_positions: int = 0,
    max_open_positions: int = 35,
    budget_pct: float = 0.10,
    fee_per_side: float = 1.0,
    slippage_bps: float = 5.0,
    stop_atr_mult: float = 2.5,
) -> pd.DataFrame:
    """根据手动输入的可用现金，为买点候选计算建议股数与预算占用。"""
    cols = [
        "ticker",
        "signal",
        "ref_close",
        "exec_price",
        "shares",
        "notional_usd",
        "fee_usd",
        "total_cost_usd",
        "ref_stop",
        "remaining_cash_after",
    ]
    cash_left = float(available_cash)
    if cash_left <= fee_per_side or candidates_df is None or candidates_df.empty:
        return pd.DataFrame(columns=cols)

    slots_left = max(0, int(max_open_positions) - int(current_open_positions))
    if slots_left == 0:
        return pd.DataFrame(columns=cols)

    total_equity = max(0.0, float(holdings_market_value)) + cash_left
    slip_mult = 1.0 + float(slippage_bps) / 10000.0

    df = candidates_df.copy()
    if "adv_usd" in df.columns:
        df = df.sort_values(["signal", "adv_usd"], ascending=[True, False])

    recs = []
    for _, row in df.iterrows():
        if len(recs) >= slots_left or cash_left <= fee_per_side:
            break

        ticker = str(row["ticker"]).strip().upper()
        ref_close = float(row["close"])
        if ref_close <= 0:
            continue

        exec_price = ref_close * slip_mult
        target_budget = min(total_equity * float(budget_pct), cash_left - fee_per_side)
        shares = int(target_budget // exec_price)
        if shares <= 0:
            continue

        notional = shares * exec_price
        total_cost = notional + fee_per_side
        if total_cost > cash_left:
            continue

        cash_left -= total_cost
        atr = row.get("atr")
        ref_stop = round(ref_close - float(stop_atr_mult) * float(atr), 2) if pd.notna(atr) else None

        recs.append({
            "ticker": ticker,
            "signal": row.get("signal", "BUY"),
            "ref_close": round(ref_close, 2),
            "exec_price": round(exec_price, 2),
            "shares": shares,
            "notional_usd": round(notional, 2),
            "fee_usd": round(fee_per_side, 2),
            "total_cost_usd": round(total_cost, 2),
            "ref_stop": ref_stop,
            "remaining_cash_after": round(cash_left, 2),
        })

    return pd.DataFrame(recs, columns=cols)


def parse_cash_arg() -> float:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cash", type=float, default=None)
    args, _ = parser.parse_known_args()
    if args.cash is not None:
        return float(args.cash)
    env_cash = os.getenv("V10_CASH_USD", "").strip()
    if env_cash:
        return float(env_cash)
    return 0.0