from collections import Counter
from datetime import timedelta
import pandas as pd


def yfinance_end_exclusive(asof_date_str: str) -> str:
    """yfinance history(end=...) 为开区间，传入次日日期才包含 asof_date_str 当天。"""
    dt = pd.Timestamp(asof_date_str).normalize() + timedelta(days=1)
    return dt.strftime("%Y-%m-%d")


def diagnose_zero_candidates(data: dict, regime_state: str, vix_val: float, asof_date, core_mod, active_syms=None):
    """在 buy_candidates 为空时，统计全池各自卡在哪一项门禁。"""
    asof_ts = pd.Timestamp(asof_date).normalize()
    reasons = Counter()
    near_misses = []
    excluded = getattr(core_mod, "SIGNAL_EXCLUDED_FROM_POOL", set())
    defensive = getattr(core_mod, "DEFENSIVE", set())

    for sym, df in data.items():
        if sym in excluded:
            continue
        if active_syms is not None and sym not in active_syms:
            reasons["EXCLUDED_BY_YEARLY_UNIVERSE"] += 1
            continue

        if df is None or df.empty:
            reasons["EMPTY_DF"] += 1
            continue

        hist = df.loc[df.index <= asof_ts]
        if hist.empty or hist.index[-1] != asof_ts:
            reasons["STALE_OR_MISSING_ASOF_BAR"] += 1
            continue

        row = hist.iloc[-1]
        if not core_mod.is_row_valid_for_signal(row):
            missing = [k for k in getattr(core_mod, "REQUIRED_INDICATOR_COLS", []) if pd.isna(row.get(k))]
            reasons[f"INVALID_ROW:{','.join(missing[:3]) or 'ADV_LOW'}"] += 1
            continue

        if regime_state == "RISK_OFF" or (pd.notna(vix_val) and float(vix_val) >= 30):
            reasons["REGIME_OR_VIX_BLOCK"] += 1
            continue

        if getattr(core_mod, "ENABLE_GAP_UP_PULLBACK", False) and bool(row.get("gap_up_pullback", False)):
            reasons["PASSED_GAP_UP_PULLBACK"] += 1
            continue

        price = float(row["close"])
        adv_usd = float(row["adv20"])
        failed = []
        if float(row["atr_pct"]) > core_mod.MAX_ATR_PCT_NON_DEFENSIVE and sym not in defensive:
            failed.append("atr_pct")
        if adv_usd < core_mod.BREAKOUT_MIN_ADV_USD:
            failed.append("adv20")
        if not (price > float(row["ma50"]) and bool(row["ma50_up"]) and price >= float(row["ma200"])):
            failed.append("trend_ma")
        if not (price > float(row["high20"])):
            failed.append("high20")
        if not (float(row["pdi"]) > float(row["mdi"])):
            failed.append("di")
        if not (float(row["rvol"]) >= core_mod.BREAKOUT_MIN_RVOL):
            failed.append("rvol")
        if not (core_mod.BREAKOUT_MIN_ADX <= float(row["adx"]) <= 45.0 and bool(row["adx_up"])):
            failed.append("adx")
        if not (float(row["rsi"]) <= 68.0):
            failed.append("rsi<=68")
        if not (float(row["close_pos"]) >= core_mod.BREAKOUT_MIN_CLOSE_POS):
            failed.append("close_pos")

        if not failed:
            reasons["UNEXPECTED_PASS_CHECK_CLASSIFY"] += 1
        else:
            for gate in failed:
                reasons[f"FAIL_{gate}"] += 1
            if len(failed) <= 2:
                near_misses.append((
                    sym,
                    ",".join(failed),
                    round(float(row["adx"]), 1),
                    round(float(row["rsi"]), 1),
                    round(float(row["rvol"]), 2),
                ))

    print("=== 0 买点卡点统计 ===")
    for k, v in reasons.most_common():
        print(f"  {k}: {v}")
    if near_misses:
        print("=== 仅差 1-2 项的候补（最多 15 条）===")
        for item in sorted(near_misses, key=lambda x: x[1])[:15]:
            print(" ", item)
    return reasons, near_misses