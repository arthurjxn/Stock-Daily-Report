import json
import random
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ============================================================
# 1. SINGLE SOURCE OF TRUTH PARAMETERS
# ============================================================
INITIAL_CAPITAL = 50000.0
STRONG_INITIAL_BUDGET_PCT = 0.60
MAX_SYMBOL_BUDGET_PCT = 1.00
DISABLE_POSITION_CAPS = True

FEE_PER_SIDE_USD = 1.5
SLIPPAGE_BPS = 10.0

STOP_ATR = 2.5
RECALC_STOP_ON_PYRAMID = True
ENABLE_TRAILING_STOP = False
ENABLE_SCALE_OUT = False

ENABLE_GAP_UP_PULLBACK = True
GAP_UP_MIN_PCT = 10.0
GAP_UP_MIN_RVOL = 2.0

ENABLE_PYRAMIDING = True
PYRAMID_MIN_PROFIT_ATR = 1.5
PYRAMID_STEP_BUDGET_PCT = 0.40
PYRAMID_MIN_DAYS_GAP = 1
PYRAMID_MAX_ADDS = 2

STRICT_UPTREND_ONLY = False
MAX_ATR_PCT_NON_DEFENSIVE = 6.5
MIN_ADV_USD = 5_000_000
BREAKOUT_MIN_ADV_USD = 10_000_000
BREAKOUT_MIN_RVOL = 1.5
BREAKOUT_MIN_ADX = 25.0
BREAKOUT_MIN_CLOSE_POS = 0.70
MAX_OPEN_POSITIONS = 10

PROXY_SYMBOL = "SPY"
EXCLUDED_FROM_POOL = {"SPY", "QQQ", "VOO", "DIA"}
DEFENSIVE = {"JNJ", "UNH", "CVS", "HRL", "MCD", "WMT", "MO", "VPU", "XOM"}

REQUIRED_INDICATOR_COLS = [
    "close", "open", "high", "low", "rsi", "atr", "atr_pct", "adx", "adx_up",
    "pdi", "mdi", "ma20", "ma50", "ma200", "ma20_gt_50", "ma50_up",
    "rvol", "high20", "close_pos", "bull", "adv20"
]

CUSTOM_TICKERS = """
UNH,GOOG,MCD,COHR,ASTH,HRL,MIRM,NVO,POET,CVS,VSH,IREN,FN,AAPL,AEHR,
RKLB,MSTR,BAC,EVAX,OMDA,NOK,ONDS,CRDO,RMBS,CMPX,ACMR,GRCE,SOUN,XE,OKLO,
VPU,RKLX,POEL,AGLT,STX,TER,TEVA,WDNA,ANT,BE,MRNA,MO,MU,SNOW,CRM,
META,AVGO,MSFT,LLY,TSLA,WMT,V,JPM,XOM,JNJ,CSCO
"""

NDX100_STATIC_FALLBACK = """
AAPL,ABNB,ADBE,ADI,ADP,ADSK,AEP,AMAT,AMD,AMGN,AMZN,ANSS,APP,ARM,ASML,
AVGO,AXON,AZN,BIIB,BKNG,BKR,CCEP,CDNS,CDW,CEG,CHTR,CMCSA,COST,CPRX,CRWD,
CSCO,CSGP,CSX,CTAS,CTSH,DASH,DDOG,DXCM,EA,EBAY,EXC,FANG,FAST,FTNT,GEHC,
GFS,GILD,GOOG,GOOGL,HON,IDXX,ILMN,INTC,INTU,ISRG,KDP,KHC,KLAC,LIN,LRCX,
LULU,MAR,MCHP,MDB,MDLZ,MELI,META,MNST,MRNA,MRVL,MSFT,MSTR,MU,NFLX,NVDA,
NXPI,ODFL,ON,ORLY,PANW,PAYX,PCAR,PDD,PEP,PLTR,PYPL,QCOM,REGN,ROP,ROST,
SBUX,SMCI,SNPS,TEAM,TMUS,TSLA,TTD,TTWO,TXN,VRSK,VRTX,WBD,WDAY,XEL,ZS
"""

# ============================================================
# 2. UNIVERSE FETCHERS
# ============================================================
def normalize_symbol(sym):
    return str(sym).strip().upper().replace(".", "-")

def _http_get_text(url, timeout=25):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text

def _extract_constituent_table_tickers(html_text, candidate_cols):
    tables = pd.read_html(StringIO(html_text))
    best, best_score = [], -1
    for t in tables:
        cols_lower = {str(c).strip().lower(): c for c in t.columns}
        has_company = any(k in cols_lower for k in ("company", "security", "name", "constituent"))
        for cand in candidate_cols:
            if cand in cols_lower:
                syms = [normalize_symbol(x) for x in t[cols_lower[cand]].dropna().tolist()]
                syms = [s for s in syms if s and len(s) <= 6 and s.replace("-", "").isalnum()]
                uniq = sorted(set(syms))
                score = len(uniq) + (1000 if has_company else 0)
                if score > best_score:
                    best_score = score
                    best = uniq
    return best

def fetch_sp500_tickers():
    try:
        html = _http_get_text("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        syms = _extract_constituent_table_tickers(html, ["symbol"])
        if 450 <= len(syms) <= 550:
            return syms, "wikipedia"
    except Exception:
        pass
    for url in [
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
        "https://datahub.io/core/s-and-p-500-companies/r/constituents.csv",
    ]:
        try:
            df = pd.read_csv(StringIO(_http_get_text(url)))
            col = "Symbol" if "Symbol" in df.columns else df.columns[0]
            syms = [normalize_symbol(x) for x in df[col].dropna().tolist()]
            syms = [s for s in syms if s and len(s) <= 6 and s.replace("-", "").isalnum()]
            if 450 <= len(syms) <= 550:
                return sorted(set(syms)), f"fallback:{url}"
        except Exception:
            pass
    return [], "failed"

def fetch_dow_tickers():
    try:
        html = _http_get_text("https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average")
        syms = _extract_constituent_table_tickers(html, ["symbol", "ticker"])
        if 28 <= len(syms) <= 32:
            return syms, "wikipedia"
    except Exception:
        pass
    fallback = sorted(set([
        "MMM", "AXP", "AMGN", "AAPL", "AMZN", "BA", "CAT", "CVX", "CSCO", "KO",
        "DIS", "GS", "HD", "HON", "IBM", "JNJ", "JPM", "MCD", "MRK", "MSFT",
        "NVDA", "PG", "CRM", "SHW", "TRV", "UNH", "VZ", "V", "WMT"
    ]))
    return fallback, "fallback"

def fetch_nasdaq100_tickers():
    try:
        html = _http_get_text("https://en.wikipedia.org/wiki/Nasdaq-100")
        syms = _extract_constituent_table_tickers(html, ["ticker", "symbol"])
        if 90 <= len(syms) <= 115:
            return syms, "wikipedia"
    except Exception:
        pass
    for url in [
        "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main/nasdaq/nasdaq100_tickers.txt",
        "https://datahub.io/core/nasdaq-listings/r/nasdaq-listed-symbols.csv",
    ]:
        try:
            text = _http_get_text(url)
            if url.endswith(".txt"):
                syms = [normalize_symbol(line) for line in text.splitlines() if line.strip()]
            else:
                df = pd.read_csv(StringIO(text))
                col = "Symbol" if "Symbol" in df.columns else df.columns[0]
                syms = [normalize_symbol(x) for x in df[col].dropna().tolist()]
            syms = [s for s in syms if s and len(s) <= 6 and s.replace("-", "").isalnum()]
            if 90 <= len(syms) <= 115:
                return sorted(set(syms)), f"fallback:{url}"
        except Exception:
            pass
    static_syms = sorted(set(
        normalize_symbol(x) for x in NDX100_STATIC_FALLBACK.replace("\n", ",").split(",") if x.strip()
    ))
    return static_syms, "fallback:static"

def build_universe(out_dir=None, extra_tickers=None, require_dow=True, require_ndx=True):
    custom = [normalize_symbol(x) for x in CUSTOM_TICKERS.replace("\n", ",").split(",") if x.strip()]
    sp500, sp_src = fetch_sp500_tickers()
    dow30, dow_src = fetch_dow_tickers()
    ndx100, ndx_src = fetch_nasdaq100_tickers()

    if require_dow and len(dow30) < 25:
        raise RuntimeError(f"Dow 30 fetch failed ({len(dow30)}, {dow_src})")
    if require_ndx and len(ndx100) < 80:
        raise RuntimeError(f"Nasdaq-100 fetch failed ({len(ndx100)}, {ndx_src})")

    extra = [normalize_symbol(x) for x in (extra_tickers or []) if x]
    merged = list(dict.fromkeys(custom + sp500 + dow30 + ndx100 + extra))
    merged = [s for s in merged if s not in EXCLUDED_FROM_POOL]

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        sp_set, dow_set, ndx_set, custom_set = set(sp500), set(dow30), set(ndx100), set(custom)
        pd.DataFrame({
            "ticker": merged,
            "in_custom_pool": [s in custom_set for s in merged],
            "in_sp500": [s in sp_set for s in merged],
            "in_dow30": [s in dow_set for s in merged],
            "in_nasdaq100": [s in ndx_set for s in merged],
        }).to_csv(out_path / "universe_tickers.csv", index=False)
        pd.DataFrame([{
            "custom_count": len(custom_set),
            "sp500_count": len(sp_set), "sp500_source": sp_src,
            "dow30_count": len(dow_set), "dow30_source": dow_src,
            "ndx100_count": len(ndx_set), "ndx100_source": ndx_src,
            "merged_total": len(merged),
        }]).to_csv(out_path / "universe_sources.csv", index=False)

    return merged, {
        "sp500_source": sp_src, "dow30_source": dow_src, "ndx100_source": ndx_src
    }

# ============================================================
# 3. DATA & INDICATORS
# ============================================================
def normalize_history(df):
    if df is None or df.empty:
        raise ValueError("empty history")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.columns = [str(c).title() for c in df.columns]
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(df.columns):
        raise ValueError(f"missing OHLCV columns: {list(df.columns)}")
    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        raise ValueError("no valid OHLC rows")
    return df

def fetch_history(symbol, start, end, retries=2):
    last_error = None
    for attempt in range(retries):
        try:
            df = yf.Ticker(symbol).history(
                start=pd.Timestamp(start).strftime("%Y-%m-%d"),
                end=pd.Timestamp(end).strftime("%Y-%m-%d"),
                interval="1d", auto_adjust=True, actions=False, raise_errors=True
            )
            if df is not None and not df.empty:
                return normalize_history(df)
        except Exception as exc:
            last_error = exc
            time.sleep(1.0 * (attempt + 1) + random.random())
    for attempt in range(retries):
        try:
            df = yf.download(
                symbol,
                start=pd.Timestamp(start).strftime("%Y-%m-%d"),
                end=pd.Timestamp(end).strftime("%Y-%m-%d"),
                interval="1d", auto_adjust=True, actions=False,
                progress=False, threads=False, timeout=25
            )
            if df is not None and not df.empty:
                return normalize_history(df)
        except Exception as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1) + random.random())
    raise RuntimeError(f"Failed {symbol}; last error={last_error}")

def wilder(series, n=14):
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

def indicators(df):
    c, h, l, o, v = (df[x].astype(float) for x in ["Close", "High", "Low", "Open", "Volume"])
    delta = c.diff()
    gain = wilder(delta.clip(lower=0))
    loss = wilder((-delta).clip(lower=0))
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50)

    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = wilder(tr)

    up, down = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    pdi = 100 * wilder(plus) / atr.replace(0, np.nan)
    mdi = 100 * wilder(minus) / atr.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = wilder(dx)

    ma20 = c.rolling(20).mean()
    ma50 = c.rolling(50).mean()
    ma200 = c.rolling(200).mean()

    rvol = v / v.rolling(20).mean().shift(1).replace(0, np.nan)
    high20 = h.shift(1).rolling(20).max()
    gap_pct = (o / prev.replace(0, np.nan) - 1.0) * 100.0
    day_ret_pct = (c / prev.replace(0, np.nan) - 1.0) * 100.0
    close_pos = (c - l) / (h - l).replace(0, np.nan)
    atr_pct = (atr / c.replace(0, np.nan)) * 100.0

    gap_up_event = (
        ((gap_pct >= GAP_UP_MIN_PCT) | ((day_ret_pct >= GAP_UP_MIN_PCT) & (gap_pct >= 8.0)))
        & (rvol >= GAP_UP_MIN_RVOL)
        & (c >= o)
    )
    gap_pb_1 = gap_up_event.shift(1, fill_value=False) & (l <= c.shift(1)) & (c >= o.shift(1))
    gap_pb_2 = gap_up_event.shift(2, fill_value=False) & (l <= c.shift(2)) & (c >= o.shift(2))

    out = pd.DataFrame(index=df.index)
    out["close"], out["open"], out["high"], out["low"] = c, o, h, l
    out["prev_close"] = prev
    out["gap_pct"] = gap_pct
    out["rsi"], out["atr"], out["atr_pct"] = rsi, atr, atr_pct
    out["adx"], out["adx_up"] = adx, adx > adx.shift(3)
    out["pdi"], out["mdi"] = pdi, mdi
    out["ma20"], out["ma50"], out["ma200"] = ma20, ma50, ma200
    out["ma20_gt_50"] = ma20 > ma50
    out["ma50_up"] = ma50 > ma50.shift(5)
    out["rvol"], out["high20"], out["close_pos"] = rvol, high20, close_pos
    out["bull"] = (c > o) & (c >= c.shift(1))
    out["adv20"] = (c * v).rolling(20).mean()
    out["gap_up_pullback"] = gap_pb_1 | gap_pb_2
    return out

# ============================================================
# 4. REGIME, SIGNALS, STOP & PYRAMIDING RULES
# ============================================================
def make_regime(proxy_df):
    x = indicators(proxy_df)
    ma50 = x["ma50"]
    up = (x["close"] > ma50) & (ma50 > ma50.shift(5))
    down = (x["close"] < ma50) & (ma50 < ma50.shift(5))
    state = pd.Series("MIXED", index=x.index)
    state.loc[up] = "UPTREND"
    state.loc[down] = "RISK_OFF"
    return state

def get_regime_at(regime, date):
    prior = regime.loc[regime.index <= date]
    return prior.iloc[-1] if not prior.empty else "UNKNOWN"

def is_row_valid_for_signal(row):
    if any(pd.isna(row[k]) for k in REQUIRED_INDICATOR_COLS):
        return False
    adv_usd = float(row["adv20"])
    return np.isfinite(adv_usd) and adv_usd >= MIN_ADV_USD

def classify_buy_signal(symbol, z, regime_state, vix):
    if not is_row_valid_for_signal(z):
        return None
    price = float(z["close"])
    adv_usd = float(z["adv20"])
    panic = pd.notna(vix) and float(vix) >= 30
    if regime_state == "RISK_OFF" or panic:
        return None
    if STRICT_UPTREND_ONLY and regime_state != "UPTREND":
        return None
    if ENABLE_GAP_UP_PULLBACK and bool(z["gap_up_pullback"]):
        return ("GAP_UP_PULLBACK", STOP_ATR, 1.0, True)
    if float(z["atr_pct"]) > MAX_ATR_PCT_NON_DEFENSIVE and symbol not in DEFENSIVE:
        return None
    trend_ok = bool(z["ma50_up"]) and price >= float(z["ma200"])
    di_up = float(z["pdi"]) > float(z["mdi"])
    if (
        adv_usd >= BREAKOUT_MIN_ADV_USD
        and price > float(z["ma50"])
        and price > float(z["high20"])
        and trend_ok
        and di_up
        and float(z["rvol"]) >= BREAKOUT_MIN_RVOL
        and BREAKOUT_MIN_ADX <= float(z["adx"]) <= 45.0
        and bool(z["adx_up"])
        and float(z["rsi"]) <= 68.0
        and float(z["close_pos"]) >= BREAKOUT_MIN_CLOSE_POS
    ):
        return ("BREAKOUT WATCH", STOP_ATR, 1.0, True)
    return None

def is_sell_signal(z):
    return pd.notna(z["ma50"]) and (float(z["close"]) < float(z["ma50"])) and (not bool(z["ma50_up"]))

def calculate_initial_stop(entry_price, atr):
    return float(entry_price) - STOP_ATR * float(atr)

def recalc_stop_on_pyramid(current_stop, avg_cost, atr):
    if not RECALC_STOP_ON_PYRAMID:
        return float(current_stop)
    cand = float(avg_cost) - STOP_ATR * float(atr)
    return max(float(current_stop), cand)

def calculate_position_size(equity, cash, entry_price):
    exec_price = float(entry_price) * (1 + SLIPPAGE_BPS / 10000.0)
    target_budget = min(equity * STRONG_INITIAL_BUDGET_PCT, max(0.0, cash - FEE_PER_SIDE_USD))
    shares = int(target_budget // exec_price)
    return shares, exec_price

def calculate_pyramid_add(pos, sig, bar_open, equity, cash, day_regime):
    if not ENABLE_PYRAMIDING or day_regime == "RISK_OFF":
        return 0, 0.0
    if pos["tranches_bought"] >= (1 + PYRAMID_MAX_ADDS):
        return 0, 0.0
    if (pos["days"] - pos["last_add_day"]) < PYRAMID_MIN_DAYS_GAP:
        return 0, 0.0
    avg_entry = pos["cost_basis_usd"] / max(pos["shares"], 1)
    if sig["signal"] != "GAP_UP_PULLBACK":
        if float(bar_open) < avg_entry + PYRAMID_MIN_PROFIT_ATR * float(pos["atr_signal"]):
            return 0, 0.0
    remaining_budget = (equity * MAX_SYMBOL_BUDGET_PCT) - pos["budget_used_usd"]
    if remaining_budget <= 0:
        return 0, 0.0
    add_budget = min(remaining_budget, equity * PYRAMID_STEP_BUDGET_PCT, max(0.0, cash - FEE_PER_SIDE_USD))
    entry_raw = float(bar_open)
    atr = float(sig["atr"])
    if not np.isfinite(entry_raw) or entry_raw <= 0 or not np.isfinite(atr) or atr <= 0:
        return 0, 0.0
    exec_price = entry_raw * (1 + SLIPPAGE_BPS / 10000.0)
    shares_add = int(add_budget // exec_price)
    return shares_add, exec_price

# ============================================================
# 5. BACKTEST ENGINE (USED BY BACKTEST & PARITY TEST)
# ============================================================
def run_backtest_engine(data, regime, vix, start, end, initial_capital=INITIAL_CAPITAL, initial_positions=None):
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    signal_rows = []
    for symbol, x in data.items():
        dates = x.index[(x.index >= start_ts) & (x.index < end_ts)]
        for date in dates:
            state = get_regime_at(regime, date)
            if state == "UNKNOWN":
                continue
            prior_vix = vix.loc[vix.index <= date] if (vix is not None and not vix.empty) else pd.Series(dtype=float)
            vix_value = prior_vix.iloc[-1] if not prior_vix.empty else np.nan
            row = x.loc[date]
            sig = classify_buy_signal(symbol, row, state, vix_value)
            if sig:
                signal_rows.append({
                    "ticker": symbol, "date": date, "signal": sig[0],
                    "strong_signal": bool(sig[3]), "close": float(row["close"]),
                    "atr": float(row["atr"]), "regime": state, "adv_usd": float(row["adv20"])
                })
    signals = pd.DataFrame(signal_rows)
    if not signals.empty:
        signals["date"] = pd.to_datetime(signals["date"])
    signal_map = {(r["ticker"], r["date"]): r for _, r in signals.sort_values(["date", "ticker"]).iterrows()} if not signals.empty else {}

    cash = float(initial_capital)
    open_positions = list(initial_positions) if initial_positions else []
    fills, cycle_trades, equity_rows = [], [], []
    pos_seq = len(open_positions)
    all_dates = sorted(set().union(*(set(x.index[(x.index >= start_ts) & (x.index < end_ts)]) for x in data.values()))) if data else []

    def close_tranche(pos, sell_shares, raw_price, date, day_regime, gap_pct, reason, label):
        nonlocal cash
        sell_shares = min(sell_shares, pos["shares"])
        if sell_shares <= 0:
            return
        exec_price = raw_price * (1 - SLIPPAGE_BPS / 10000.0)
        avg_entry = pos["cost_basis_usd"] / pos["shares"]
        alloc_fee = pos["entry_fees_usd"] * (sell_shares / pos["shares"])
        alloc_cost = avg_entry * sell_shares
        gross_pnl = (exec_price - avg_entry) * sell_shares
        fees_usd = alloc_fee + FEE_PER_SIDE_USD
        net_pnl = gross_pnl - fees_usd
        cash += (exec_price * sell_shares) - FEE_PER_SIDE_USD
        pos["realized_gross_pnl"] += gross_pnl
        pos["realized_fees_usd"] += fees_usd
        pos["realized_net_pnl"] += net_pnl
        pos["exit_reasons"].append(reason)
        fills.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"], "action": label,
            "exit_reason": reason, "date": date, "shares": sell_shares, "price": exec_price, "net_pnl": net_pnl
        })
        pos["shares"] -= sell_shares
        pos["cost_basis_usd"] -= alloc_cost
        pos["entry_fees_usd"] -= alloc_fee
        pos["budget_used_usd"] = max(0.0, pos["budget_used_usd"] - alloc_cost)

    def finalize_cycle(pos, exit_date, exit_regime, exit_gap_pct):
        primary = "STOP" if "STOP" in pos["exit_reasons"] else ("SELL_SIGNAL" if "SELL_SIGNAL" in pos["exit_reasons"] else "END_OF_TEST")
        notional = pos["total_bought_usd"]
        cycle_trades.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"], "signal": pos["signal"],
            "entry_date": pos["entry_date"], "exit_date": exit_date, "exit_reason": primary,
            "tranches_bought": pos["tranches_bought"], "stop": pos["stop"],
            "total_bought_usd": notional, "net_pnl": pos["realized_net_pnl"],
            "return_pct": (pos["realized_net_pnl"] / notional * 100.0) if notional > 0 else 0.0,
            "days": pos["days"]
        })

    for date in all_dates:
        day_regime = get_regime_at(regime, date)
        still_open = []
        for pos in open_positions:
            x = data[pos["ticker"]]
            if date not in x.index:
                still_open.append(pos)
                continue
            bar = x.loc[date]
            pos["days"] += 1
            gap_pct = float(bar["gap_pct"]) if pd.notna(bar["gap_pct"]) else 0.0
            if float(bar["low"]) <= pos["stop"]:
                close_tranche(pos, pos["shares"], pos["stop"], date, day_regime, gap_pct, "STOP", "EXIT")
                finalize_cycle(pos, date, day_regime, gap_pct)
                continue
            if is_sell_signal(bar):
                close_tranche(pos, pos["shares"], float(bar["close"]), date, day_regime, gap_pct, "SELL_SIGNAL", "EXIT")
                finalize_cycle(pos, date, day_regime, gap_pct)
                continue
            still_open.append(pos)
        open_positions = still_open

        mtm = cash + sum(
            float(data[p["ticker"]].loc[data[p["ticker"]].index <= date].iloc[-1]["close"]) * p["shares"]
            for p in open_positions if not data[p["ticker"]].loc[data[p["ticker"]].index <= date].empty
        )
        equity_rows.append({"date": date, "equity": mtm, "cash": cash, "open_positions": len(open_positions)})

        for pos in open_positions:
            x = data[pos["ticker"]]
            if date not in x.index:
                continue
            prev_dates = x.index[x.index < date]
            if len(prev_dates) == 0:
                continue
            sig = signal_map.get((pos["ticker"], prev_dates[-1]))
            if sig is None or not bool(sig["strong_signal"]):
                continue
            bar = x.loc[date]
            shares_add, exec_price = calculate_pyramid_add(pos, sig, bar["open"], mtm, cash, day_regime)
            if shares_add <= 0:
                continue
            notional_add = shares_add * exec_price
            if notional_add + FEE_PER_SIDE_USD > cash:
                continue
            cash -= (notional_add + FEE_PER_SIDE_USD)
            pos["shares"] += shares_add
            pos["cost_basis_usd"] += notional_add
            pos["total_bought_usd"] += notional_add
            pos["budget_used_usd"] += notional_add
            pos["entry_fees_usd"] += FEE_PER_SIDE_USD
            pos["tranches_bought"] += 1
            pos["last_add_day"] = pos["days"]
            pos["atr_signal"] = float(sig["atr"])
            pos["stop"] = recalc_stop_on_pyramid(pos["stop"], pos["cost_basis_usd"] / pos["shares"], sig["atr"])
            fills.append({
                "position_id": pos["position_id"], "ticker": pos["ticker"], "action": "PYRAMID",
                "exit_reason": "", "date": date, "shares": shares_add, "price": exec_price, "net_pnl": -FEE_PER_SIDE_USD
            })

        candidates = []
        for symbol, x in data.items():
            if date not in x.index:
                continue
            prev_dates = x.index[x.index < date]
            if len(prev_dates) == 0:
                continue
            key = (symbol, prev_dates[-1])
            if key not in signal_map or any(p["ticker"] == symbol for p in open_positions):
                continue
            sig = signal_map[key]
            prio = 0 if sig["signal"] == "GAP_UP_PULLBACK" else 1
            candidates.append((prio, -float(sig["adv_usd"]), symbol, x, sig))
        candidates.sort(key=lambda z: (z[0], z[1], z[2]))

        for _, _, symbol, x, sig in candidates:
            if len(open_positions) >= MAX_OPEN_POSITIONS or cash <= FEE_PER_SIDE_USD:
                break
            bar = x.loc[date]
            shares, exec_price = calculate_position_size(mtm, cash, bar["open"])
            if shares <= 0:
                continue
            notional = shares * exec_price
            if notional + FEE_PER_SIDE_USD > cash:
                continue
            cash -= (notional + FEE_PER_SIDE_USD)
            pos_seq += 1
            atr = float(sig["atr"])
            open_positions.append({
                "position_id": f"POS-{pos_seq:05d}", "ticker": symbol, "signal": sig["signal"],
                "entry_date": date, "entry_regime": day_regime, "shares": shares,
                "cost_basis_usd": notional, "total_bought_usd": notional, "budget_used_usd": notional,
                "entry_fees_usd": FEE_PER_SIDE_USD, "realized_gross_pnl": 0.0,
                "realized_fees_usd": 0.0, "realized_net_pnl": 0.0, "exit_reasons": [],
                "stop": calculate_initial_stop(exec_price, atr), "atr_signal": atr,
                "days": 0, "last_add_day": 0, "tranches_bought": 1
            })
            fills.append({
                "position_id": f"POS-{pos_seq:05d}", "ticker": symbol, "action": "ENTRY",
                "exit_reason": "", "date": date, "shares": shares, "price": exec_price, "net_pnl": -FEE_PER_SIDE_USD
            })

    return signals, pd.DataFrame(fills), pd.DataFrame(cycle_trades), pd.DataFrame(equity_rows), open_positions

def load_holdings_state(path="holdings_state.json"):
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))