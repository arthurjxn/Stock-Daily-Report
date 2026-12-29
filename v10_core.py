import datetime as dt
import json
import random
import re
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ============================================================
# 1. SINGLE SOURCE OF TRUTH PARAMETERS (V1.1.3 + V10-SP500 ALIGNED)
# ============================================================
EXPECTED_HOLDINGS_COUNT = 35
INITIAL_CAPITAL = 50000.0
STRONG_INITIAL_BUDGET_PCT = 0.60
MAX_SYMBOL_BUDGET_PCT = 1.00
DISABLE_POSITION_CAPS = True
MIN_ENTRY_NOTIONAL_USD = 500.0  # 防止现金被低价碎股/尾差占满槽位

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
PYRAMID_MIN_TRADING_DAYS_GAP = 1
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
SIGNAL_EXCLUDED_FROM_POOL = {"SPY", "QQQ", "VOO", "DIA"}
DEFENSIVE = {"JNJ", "UNH", "CVS", "HRL", "MCD", "WMT", "MO", "VPU", "XOM"}

REQUIRED_INDICATOR_COLS = [
    "close", "open", "high", "low", "rsi", "atr", "atr_pct", "adx", "adx_up",
    "pdi", "mdi", "ma20", "ma50", "ma200", "ma20_gt_50", "ma50_up",
    "rvol", "high20", "close_pos", "bull", "adv20"
]

SUMMARY_STATS_COLS = [
    "trades", "win_rate_pct", "avg_return_pct", "median_return_pct",
    "avg_win_pct", "avg_loss_pct", "avg_days", "profit_factor", "net_pnl_usd"
]

HOLDINGS_REQUIRED_KEYS = {
    "qty", "cost", "entry_date", "entry_atr", "stop", "tranches_bought", "last_add_date"
}
ISO_DATE_FULL_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RECON_TOL = 1e-4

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
# 2. STRICT NYSE TRADING CALENDAR (NO FEDERAL HOLIDAY FALLBACK)
# ============================================================
def get_nyse_trading_calendar(start, end):
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if end_ts < start_ts:
        return pd.DatetimeIndex([])
    start_s = start_ts.strftime("%Y-%m-%d")
    end_s = end_ts.strftime("%Y-%m-%d")

    try:
        import pandas_market_calendars as mcal
        cal = mcal.get_calendar("XNYS")
        sched = cal.schedule(start_date=start_s, end_date=end_s)
        return pd.DatetimeIndex(sched.index).tz_localize(None).normalize().unique().sort_values()
    except Exception as exc_pmc:
        try:
            import exchange_calendars as xcals
            cal = xcals.get_calendar("XNYS")
            sessions = cal.sessions_in_range(start_s, end_s)
            return pd.DatetimeIndex(sessions).tz_localize(None).normalize().unique().sort_values()
        except Exception as exc_xcals:
            raise RuntimeError(
                f"NYSE calendar unavailable (pandas_market_calendars={exc_pmc}; exchange_calendars={exc_xcals})"
            ) from exc_xcals

def parse_strict_iso_date(val, field_name):
    if not isinstance(val, str) or not ISO_DATE_FULL_RE.fullmatch(val):
        raise ValueError(f"Invalid {field_name} format (expected YYYY-MM-DD): {val!r}")
    try:
        parsed = dt.date.fromisoformat(val)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date for {field_name}: {val!r}") from exc
    return pd.Timestamp(parsed).normalize()

def trading_days_between(trading_calendar, prev_date_str, curr_date):
    if prev_date_str is None or curr_date is None or trading_calendar is None or len(trading_calendar) == 0:
        return None
    try:
        prev_ts = parse_strict_iso_date(prev_date_str, "last_add_date") if isinstance(prev_date_str, str) else pd.Timestamp(prev_date_str).normalize()
        curr_ts = parse_strict_iso_date(curr_date, "current_date") if isinstance(curr_date, str) else pd.Timestamp(curr_date).normalize()
    except ValueError:
        return None
    cal = pd.DatetimeIndex(trading_calendar).tz_localize(None).normalize().unique().sort_values()
    if prev_ts not in cal or curr_ts not in cal or curr_ts < prev_ts:
        return None
    return int(len(cal[(cal > prev_ts) & (cal <= curr_ts)]))

# ============================================================
# 3. UNIVERSE FETCHERS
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

def build_universe(out_dir=None, extra_holdings=None, require_dow=True, require_ndx=True):
    custom = [normalize_symbol(x) for x in CUSTOM_TICKERS.replace("\n", ",").split(",") if x.strip()]
    sp500, sp_src = fetch_sp500_tickers()
    dow30, dow_src = fetch_dow_tickers()
    ndx100, ndx_src = fetch_nasdaq100_tickers()

    if require_dow and len(dow30) < 25:
        raise RuntimeError(f"Dow 30 fetch failed ({len(dow30)}, {dow_src})")
    if require_ndx and len(ndx100) < 80:
        raise RuntimeError(f"Nasdaq-100 fetch failed ({len(ndx100)}, {ndx_src})")

    signal_universe = list(dict.fromkeys(custom + sp500 + dow30 + ndx100))
    signal_universe = [s for s in signal_universe if s not in SIGNAL_EXCLUDED_FROM_POOL]

    holdings_syms = [normalize_symbol(x) for x in (extra_holdings or []) if x]
    monitor_universe = list(dict.fromkeys(signal_universe + holdings_syms))

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        sp_set, dow_set, ndx_set, custom_set = set(sp500), set(dow30), set(ndx100), set(custom)
        sig_set, hold_set = set(signal_universe), set(holdings_syms)
        pd.DataFrame({
            "ticker": monitor_universe,
            "in_signal_universe": [s in sig_set for s in monitor_universe],
            "in_holdings": [s in hold_set for s in monitor_universe],
            "in_custom_pool": [s in custom_set for s in monitor_universe],
            "in_sp500": [s in sp_set for s in monitor_universe],
            "in_dow30": [s in dow_set for s in monitor_universe],
            "in_nasdaq100": [s in ndx_set for s in monitor_universe],
        }).to_csv(out_path / "universe_tickers.csv", index=False)
        pd.DataFrame([{
            "custom_count": len(custom_set),
            "sp500_count": len(sp_set), "sp500_source": sp_src,
            "dow30_count": len(dow_set), "dow30_source": dow_src,
            "ndx100_count": len(ndx_set), "ndx100_source": ndx_src,
            "signal_universe_total": len(signal_universe),
            "monitor_universe_total": len(monitor_universe),
        }]).to_csv(out_path / "universe_sources.csv", index=False)

    return signal_universe, monitor_universe, {
        "sp500_source": sp_src, "dow30_source": dow_src, "ndx100_source": ndx_src
    }

# ============================================================
# 4. DATA & INDICATORS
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
# 5. REGIME, SIGNALS, STOP & UNIFIED DECISION API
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

def get_regime_at_close(regime, date):
    if regime is None or regime.empty:
        return "UNKNOWN"
    prior = regime.loc[regime.index <= pd.Timestamp(date).normalize()]
    return prior.iloc[-1] if not prior.empty else "UNKNOWN"

def get_regime_before_open(regime, date):
    if regime is None or regime.empty:
        return "UNKNOWN"
    prior = regime.loc[regime.index < pd.Timestamp(date).normalize()]
    return prior.iloc[-1] if not prior.empty else "UNKNOWN"

def get_regime_at(regime, date):
    return get_regime_at_close(regime, date)

def is_row_valid_for_signal(row):
    if any(pd.isna(row[k]) for k in REQUIRED_INDICATOR_COLS):
        return False
    adv_usd = float(row["adv20"])
    return np.isfinite(adv_usd) and adv_usd >= MIN_ADV_USD

def classify_buy_signal(symbol, z, regime_state, vix):
    if symbol in SIGNAL_EXCLUDED_FROM_POOL:
        return None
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
    target_budget = min(float(equity) * STRONG_INITIAL_BUDGET_PCT, max(0.0, float(cash) - FEE_PER_SIDE_USD))
    shares = int(target_budget // exec_price)
    return shares, exec_price

def compute_gap_stop_raw_price(bar_open, stop_price):
    return min(float(bar_open), float(stop_price))

def evaluate_pyramid_add(
    pos, sig, bar_open, equity, cash, day_regime,
    current_date=None, trading_calendar=None
):
    if not ENABLE_PYRAMIDING:
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "PYRAMIDING_DISABLED"}
    if day_regime == "RISK_OFF":
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "REGIME_RISK_OFF"}
    if pos["tranches_bought"] >= (1 + PYRAMID_MAX_ADDS):
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "MAX_ADDS_REACHED"}

    if equity is None or cash is None or bar_open is None:
        return {"status": "CONDITIONAL_DATA_MISSING", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "MISSING_ACCOUNT_EQUITY_OR_CASH"}

    last_add_date = pos.get("last_add_date")
    if current_date is None or trading_calendar is None or last_add_date is None:
        return {"status": "CONDITIONAL_DATA_MISSING", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "POSITION_HISTORY_INCOMPLETE"}

    td_gap = trading_days_between(trading_calendar, last_add_date, current_date)
    if td_gap is None:
        return {"status": "CONDITIONAL_DATA_MISSING", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "INVALID_OR_NON_TRADING_DATE"}
    if td_gap < PYRAMID_MIN_TRADING_DAYS_GAP:
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "MIN_TRADING_DAYS_GAP_NOT_MET"}

    avg_entry = pos["cost_basis_usd"] / max(pos["shares"], 1)
    atr_sig = pos.get("atr_signal")
    if sig["signal"] != "GAP_UP_PULLBACK":
        if atr_sig is None or not np.isfinite(float(atr_sig)):
            return {"status": "CONDITIONAL_DATA_MISSING", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "MISSING_ENTRY_ATR"}
        if float(bar_open) < avg_entry + PYRAMID_MIN_PROFIT_ATR * float(atr_sig):
            return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "PROFIT_ATR_THRESHOLD_NOT_MET"}

    remaining_budget = (float(equity) * MAX_SYMBOL_BUDGET_PCT) - float(pos["budget_used_usd"])
    if remaining_budget <= 0:
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "MAX_SYMBOL_BUDGET_REACHED"}

    add_budget = min(remaining_budget, float(equity) * PYRAMID_STEP_BUDGET_PCT, max(0.0, float(cash) - FEE_PER_SIDE_USD))
    entry_raw = float(bar_open)
    atr_new = float(sig["atr"])
    if not np.isfinite(entry_raw) or entry_raw <= 0 or not np.isfinite(atr_new) or atr_new <= 0:
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "INVALID_PRICE_OR_ATR"}

    exec_price = entry_raw * (1 + SLIPPAGE_BPS / 10000.0)
    shares_add = int(add_budget // exec_price)
    if shares_add <= 0 or (shares_add * exec_price + FEE_PER_SIDE_USD) > float(cash):
        return {"status": "BLOCKED", "shares": 0, "exec_price": exec_price, "new_stop": None, "reason": "INSUFFICIENT_CASH"}

    new_shares = pos["shares"] + shares_add
    new_cost_basis = pos["cost_basis_usd"] + shares_add * exec_price
    cur_stop = pos.get("stop")
    new_stop = recalc_stop_on_pyramid(cur_stop, new_cost_basis / new_shares, atr_new) if cur_stop is not None else None
    return {"status": "ELIGIBLE", "shares": shares_add, "exec_price": exec_price, "new_stop": new_stop, "reason": "OK"}

def evaluate_daily_decision(
    symbol, row, regime_state, vix_val,
    holding_state=None, account_state=None,
    current_date=None, trading_calendar=None, can_signal=True
):
    buy_sig = classify_buy_signal(symbol, row, regime_state, vix_val) if can_signal else None
    sell_sig = is_sell_signal(row)
    c = float(row["close"])
    low = float(row["low"])
    atr = float(row["atr"]) if pd.notna(row["atr"]) else np.nan
    close_ref_stop = calculate_initial_stop(c, atr) if np.isfinite(atr) else np.nan

    if holding_state is None:
        if buy_sig:
            return {
                "ticker": symbol, "action": "NEW_BUY_CANDIDATE", "signal": buy_sig[0],
                "strong_signal": bool(buy_sig[3]), "stop_status": "NOT_OPEN",
                "close_based_ref_stop": close_ref_stop, "reason": f"触发 {buy_sig[0]}"
            }
        return {
            "ticker": symbol, "action": "NONE", "signal": None, "strong_signal": False,
            "stop_status": "NOT_OPEN", "close_based_ref_stop": close_ref_stop, "reason": ""
        }

    stop_confirmed = holding_state.get("stop")
    stop_status = f"{stop_confirmed:.2f}" if stop_confirmed is not None else "STOP_DATA_MISSING"
    if stop_confirmed is not None and low <= float(stop_confirmed):
        return {
            "ticker": symbol, "action": "EXIT_STOP", "signal": None, "strong_signal": False,
            "stop_status": stop_status, "close_based_ref_stop": close_ref_stop,
            "reason": f"盘中低点 {low:.2f} <= 已确认止损 {float(stop_confirmed):.2f}"
        }
    if sell_sig:
        return {
            "ticker": symbol, "action": "EXIT_SELL_SIGNAL", "signal": None, "strong_signal": False,
            "stop_status": stop_status, "close_based_ref_stop": close_ref_stop,
            "reason": "收盘 < MA50 且 MA50 拐头向下（优先于加仓）"
        }

    if buy_sig:
        acct = account_state or {}
        pos_view = {
            "shares": holding_state["qty"],
            "cost_basis_usd": holding_state["qty"] * holding_state["cost"],
            "budget_used_usd": holding_state["qty"] * holding_state["cost"],
            "tranches_bought": holding_state["tranches_bought"],
            "atr_signal": holding_state.get("entry_atr"),
            "stop": stop_confirmed,
            "last_add_date": holding_state.get("last_add_date"),
        }
        pyr = evaluate_pyramid_add(
            pos_view, {"signal": buy_sig[0], "atr": atr},
            bar_open=acct.get("bar_open"), equity=acct.get("equity"),
            cash=acct.get("cash"), day_regime=regime_state,
            current_date=current_date, trading_calendar=trading_calendar
        )
        return {
            "ticker": symbol, "action": f"PYRAMID_{pyr['status']}", "signal": buy_sig[0],
            "strong_signal": bool(buy_sig[3]), "stop_status": stop_status,
            "close_based_ref_stop": close_ref_stop, "reason": pyr["reason"]
        }

    return {
        "ticker": symbol, "action": "HOLD", "signal": None, "strong_signal": False,
        "stop_status": stop_status, "close_based_ref_stop": close_ref_stop,
        "reason": "未触发止损/MA50卖出或加仓条件"
    }

# ============================================================
# 6. BACKTEST ENGINE (V10-SP500 ALIGNED + STRICT TIMELINE & LEDGER)
# ============================================================
def _latest_close_at_or_before(df, date):
    sub = df.loc[df.index <= date]
    return float(sub.iloc[-1]["close"]) if not sub.empty else None

def scan_signals_frame(data, regime, vix, start, end):
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    for symbol, x in data.items():
        if symbol in SIGNAL_EXCLUDED_FROM_POOL:
            continue
        dates = x.index[(x.index >= start_ts) & (x.index < end_ts)]
        for date in dates:
            state = get_regime_at_close(regime, date)
            if state == "UNKNOWN":
                continue
            prior_vix = vix.loc[vix.index <= date] if (vix is not None and not vix.empty) else pd.Series(dtype=float)
            vix_value = prior_vix.iloc[-1] if not prior_vix.empty else np.nan
            row = x.loc[date]
            dec = evaluate_daily_decision(symbol, row, state, vix_value, holding_state=None, can_signal=True)
            if dec["action"] == "NEW_BUY_CANDIDATE":
                rows.append({
                    "ticker": symbol, "date": date, "signal": dec["signal"],
                    "strong_signal": bool(dec["strong_signal"]), "close": float(row["close"]),
                    "atr": float(row["atr"]), "atr_pct": float(row["atr_pct"]),
                    "rsi": float(row["rsi"]), "adx": float(row["adx"]),
                    "rvol": float(row["rvol"]), "close_pos": float(row["close_pos"]),
                    "regime": state, "adv_usd": float(row["adv20"])
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

def run_backtest_engine(data, regime, vix, start, end, initial_capital=INITIAL_CAPITAL, trading_calendar=None):
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    signals = scan_signals_frame(data, regime, vix, start_ts, end_ts)

    signal_map = {}
    if not signals.empty:
        sig_sorted = signals.sort_values(["date", "strong_signal", "adv_usd"], ascending=[True, False, False])
        for _, r in sig_sorted.iterrows():
            key = (r["ticker"], pd.Timestamp(r["date"]))
            if key not in signal_map:
                signal_map[key] = r

    cal = (
        pd.DatetimeIndex(trading_calendar).tz_localize(None).normalize().unique().sort_values()
        if trading_calendar is not None and len(trading_calendar) > 0
        else get_nyse_trading_calendar(start_ts, end_ts - pd.Timedelta(days=1))
    )
    all_dates = [d for d in cal if start_ts <= d < end_ts]
    if not all_dates and data:
        all_dates = sorted(set().union(*(
            set(x.index[(x.index >= start_ts) & (x.index < end_ts)]) for x in data.values()
        )))

    last_bar_date_by_ticker = {
        sym: x.index[(x.index >= start_ts) & (x.index < end_ts)][-1]
        for sym, x in data.items() if len(x.index[(x.index >= start_ts) & (x.index < end_ts)]) > 0
    }

    cash = float(initial_capital)
    open_positions, fills, cycle_trades, equity_rows, eot_rows = [], [], [], [], []
    stopped_same_day = set()
    pos_seq = 0
    prev_eod_equity = float(initial_capital)

    def record_fill(pos, action, reason, date, day_regime, gap_pct, shares, price, avg_entry, gross_pnl, fees_usd, net_pnl, cash_delta):
        fills.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"], "signal": pos["signal"],
            "action": action, "exit_reason": reason, "date": date, "regime": day_regime,
            "gap_pct": gap_pct, "shares": int(shares), "price": float(price), "avg_entry": float(avg_entry),
            "gross_pnl_usd": float(gross_pnl), "fees_usd": float(fees_usd), "net_pnl": float(net_pnl),
            "cash_delta_usd": float(cash_delta),
            "return_pct": (net_pnl / max(avg_entry * shares, 1e-9) * 100.0) if action == "EXIT" else 0.0,
        })

    def close_tranche(pos, sell_shares, raw_price, date, day_regime, gap_pct, reason):
        nonlocal cash
        sell_shares = min(sell_shares, pos["shares"])
        if sell_shares <= 0:
            return
        exec_price = float(raw_price) * (1 - SLIPPAGE_BPS / 10000.0)
        avg_entry = pos["cost_basis_usd"] / pos["shares"]
        alloc_cost = avg_entry * sell_shares
        gross_pnl = (exec_price - avg_entry) * sell_shares
        exit_fee = FEE_PER_SIDE_USD
        net_pnl = gross_pnl - exit_fee
        cash_delta = (exec_price * sell_shares) - exit_fee
        cash += cash_delta

        pos["realized_gross_pnl"] += gross_pnl
        pos["realized_exit_fees_usd"] += exit_fee
        pos["realized_net_pnl"] += net_pnl
        pos["exit_reasons"].append(reason)

        record_fill(pos, "EXIT", reason, date, day_regime, gap_pct, sell_shares, exec_price, avg_entry, gross_pnl, exit_fee, net_pnl, cash_delta)
        pos["shares"] -= sell_shares
        pos["cost_basis_usd"] -= alloc_cost
        pos["budget_used_usd"] = max(0.0, pos["budget_used_usd"] - alloc_cost)

    def finalize_cycle(pos, exit_date, exit_regime, exit_gap_pct):
        primary = (
            "STOP" if "STOP" in pos["exit_reasons"]
            else "SELL_SIGNAL" if "SELL_SIGNAL" in pos["exit_reasons"]
            else pos["exit_reasons"][-1] if pos["exit_reasons"] else "END_OF_TEST"
        )
        notional = pos["total_bought_usd"]
        total_fees = pos["entry_fees_usd"] + pos["realized_exit_fees_usd"]
        net_pnl = pos["realized_gross_pnl"] - total_fees
        cycle_trades.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"], "signal": pos["signal"],
            "entry_date": pos["entry_date"], "exit_date": exit_date,
            "entry_regime": pos["entry_regime"], "exit_regime": exit_regime,
            "exit_gap_pct": exit_gap_pct, "exit_is_gap_5pct": abs(exit_gap_pct) >= 5.0,
            "exit_reason": primary, "tranches_bought": pos["tranches_bought"],
            "pyramided": pos["tranches_bought"] > 1,
            "max_budget_pct_used": pos["max_budget_pct_used"],
            "total_bought_usd": notional, "gross_pnl_usd": pos["realized_gross_pnl"],
            "fees_usd": total_fees, "net_pnl": net_pnl,
            "return_pct": (net_pnl / notional * 100.0) if notional > 0 else 0.0,
            "days": pos["days"]
        })

    def compute_mtm(cur_cash, cur_date):
        total = cur_cash
        for p in open_positions:
            px = _latest_close_at_or_before(data[p["ticker"]], cur_date)
            if px is not None:
                total += px * p["shares"]
        return total

    for date in all_dates:
        open_regime = get_regime_before_open(regime, date)
        close_regime = get_regime_at_close(regime, date)
        budget_equity = max(prev_eod_equity, cash)

        # STAGE 1: OPEN — Gap Stops
        still_open = []
        for pos in open_positions:
            x = data.get(pos["ticker"])
            if x is None or date not in x.index:
                still_open.append(pos)
                continue
            bar = x.loc[date]
            gap_pct = float(bar["gap_pct"]) if pd.notna(bar["gap_pct"]) else 0.0
            if float(bar["open"]) <= pos["stop"]:
                stop_raw = compute_gap_stop_raw_price(bar["open"], pos["stop"])
                close_tranche(pos, pos["shares"], stop_raw, date, open_regime, gap_pct, "STOP")
                finalize_cycle(pos, date, open_regime, gap_pct)
                stopped_same_day.add((pos["ticker"], date))
                continue
            still_open.append(pos)
        open_positions = still_open

        # STAGE 2: OPEN — Pyramids
        for pos in open_positions:
            x = data.get(pos["ticker"])
            if x is None or date not in x.index:
                continue
            prev_dates = x.index[(x.index >= start_ts) & (x.index < date)]
            if len(prev_dates) == 0:
                continue
            prev_d = prev_dates[-1]
            sig = signal_map.get((pos["ticker"], prev_d))
            if sig is None or not bool(sig["strong_signal"]):
                continue
            prev_reg = get_regime_at_close(regime, prev_d)
            prev_vix = vix.loc[vix.index <= prev_d].iloc[-1] if (vix is not None and not vix.loc[vix.index <= prev_d].empty) else np.nan
            h_view = {
                "qty": pos["shares"], "cost": pos["cost_basis_usd"] / pos["shares"],
                "stop": pos["stop"], "entry_atr": pos["atr_signal"],
                "tranches_bought": pos["tranches_bought"], "last_add_date": pos["last_add_date"],
            }
            acct_view = {"bar_open": float(x.loc[date]["open"]), "equity": budget_equity, "cash": cash}
            dec = evaluate_daily_decision(
                pos["ticker"], x.loc[prev_d], prev_reg, prev_vix,
                holding_state=h_view, account_state=acct_view,
                current_date=date, trading_calendar=cal, can_signal=True
            )
            if dec["action"] != "PYRAMID_ELIGIBLE":
                continue
            pyr = evaluate_pyramid_add(
                {
                    "shares": pos["shares"], "cost_basis_usd": pos["cost_basis_usd"],
                    "budget_used_usd": pos["budget_used_usd"], "tranches_bought": pos["tranches_bought"],
                    "atr_signal": pos["atr_signal"], "stop": pos["stop"], "last_add_date": pos["last_add_date"],
                },
                {"signal": sig["signal"], "atr": float(sig["atr"])},
                bar_open=float(x.loc[date]["open"]), equity=budget_equity, cash=cash,
                day_regime=prev_reg, current_date=date, trading_calendar=cal
            )
            if pyr["status"] != "ELIGIBLE":
                continue
            shares_add, exec_price = pyr["shares"], pyr["exec_price"]
            notional_add = shares_add * exec_price
            if notional_add < MIN_ENTRY_NOTIONAL_USD:
                continue
            fee_add = FEE_PER_SIDE_USD
            cash_delta = -(notional_add + fee_add)
            cash += cash_delta

            pos["shares"] += shares_add
            pos["cost_basis_usd"] += notional_add
            pos["total_bought_usd"] += notional_add
            pos["budget_used_usd"] += notional_add
            pos["entry_fees_usd"] += fee_add
            pos["tranches_bought"] += 1
            pos["last_add_date"] = date.strftime("%Y-%m-%d")
            pos["atr_signal"] = float(sig["atr"])
            pos["max_budget_pct_used"] = max(pos["max_budget_pct_used"], pos["budget_used_usd"] / max(budget_equity, 1.0))
            pos["stop"] = pyr["new_stop"]
            record_fill(
                pos, "PYRAMID", "", date, open_regime,
                float(x.loc[date]["gap_pct"]) if pd.notna(x.loc[date]["gap_pct"]) else 0.0,
                shares_add, exec_price, pos["cost_basis_usd"] / pos["shares"],
                0.0, fee_add, -fee_add, cash_delta
            )

        # STAGE 3: OPEN — Entries
        candidates = []
        for symbol, x in data.items():
            if symbol in SIGNAL_EXCLUDED_FROM_POOL or date not in x.index:
                continue
            if (symbol, date) in stopped_same_day or any(p["ticker"] == symbol for p in open_positions):
                continue
            prev_dates = x.index[(x.index >= start_ts) & (x.index < date)]
            if len(prev_dates) == 0:
                continue
            sig = signal_map.get((symbol, prev_dates[-1]))
            if sig is None:
                continue
            prio = 0 if sig["signal"] == "GAP_UP_PULLBACK" else 1
            candidates.append((prio, -float(sig["adv_usd"]), symbol, x, sig))
        candidates.sort(key=lambda z: (z[0], z[1], z[2]))

        for _, _, symbol, x, sig in candidates:
            if len(open_positions) >= MAX_OPEN_POSITIONS or cash <= FEE_PER_SIDE_USD:
                break
            bar = x.loc[date]
            shares, exec_price = calculate_position_size(budget_equity, cash, bar["open"])
            if shares <= 0:
                continue
            notional = shares * exec_price
            if notional < MIN_ENTRY_NOTIONAL_USD:
                continue
            entry_fee = FEE_PER_SIDE_USD
            if notional + entry_fee > cash:
                continue
            cash_delta = -(notional + entry_fee)
            cash += cash_delta

            pos_seq += 1
            atr = float(sig["atr"])
            pos_id = f"POS-{pos_seq:05d}"
            pos_obj = {
                "position_id": pos_id, "ticker": symbol, "signal": sig["signal"],
                "entry_date": date, "entry_regime": open_regime, "shares": shares,
                "cost_basis_usd": notional, "total_bought_usd": notional, "budget_used_usd": notional,
                "max_budget_pct_used": notional / max(budget_equity, 1.0),
                "entry_fees_usd": entry_fee, "realized_gross_pnl": 0.0,
                "realized_exit_fees_usd": 0.0, "realized_net_pnl": 0.0, "exit_reasons": [],
                "stop": calculate_initial_stop(exec_price, atr), "atr_signal": atr,
                "days": 0, "last_add_date": date.strftime("%Y-%m-%d"), "tranches_bought": 1
            }
            open_positions.append(pos_obj)
            record_fill(
                pos_obj, "ENTRY", "", date, open_regime,
                float(bar["gap_pct"]) if pd.notna(bar["gap_pct"]) else 0.0,
                shares, exec_price, exec_price, 0.0, entry_fee, -entry_fee, cash_delta
            )

        # STAGE 4: INTRADAY — Stop touch
        still_open = []
        for pos in open_positions:
            x = data.get(pos["ticker"])
            if x is None or date not in x.index:
                still_open.append(pos)
                continue
            bar = x.loc[date]
            pos["days"] += 1
            gap_pct = float(bar["gap_pct"]) if pd.notna(bar["gap_pct"]) else 0.0
            if float(bar["low"]) <= pos["stop"]:
                stop_raw = compute_gap_stop_raw_price(bar["open"], pos["stop"])
                close_tranche(pos, pos["shares"], stop_raw, date, close_regime, gap_pct, "STOP")
                finalize_cycle(pos, date, close_regime, gap_pct)
                stopped_same_day.add((pos["ticker"], date))
                continue
            still_open.append(pos)
        open_positions = still_open

        # STAGE 5: CLOSE — MA50 exits & early-delist liquidation
        still_open = []
        for pos in open_positions:
            x = data.get(pos["ticker"])
            if x is None or date not in x.index:
                still_open.append(pos)
                continue
            bar = x.loc[date]
            gap_pct = float(bar["gap_pct"]) if pd.notna(bar["gap_pct"]) else 0.0
            if is_sell_signal(bar):
                close_tranche(pos, pos["shares"], float(bar["close"]), date, close_regime, gap_pct, "SELL_SIGNAL")
                finalize_cycle(pos, date, close_regime, gap_pct)
                continue
            if last_bar_date_by_ticker.get(pos["ticker"]) == date and date != all_dates[-1]:
                sh_liq = pos["shares"]
                close_tranche(pos, sh_liq, float(bar["close"]), date, close_regime, gap_pct, "END_OF_TEST")
                finalize_cycle(pos, date, close_regime, gap_pct)
                eot_rows.append({
                    "position_id": pos["position_id"], "ticker": pos["ticker"],
                    "liquidation_date": date, "shares": sh_liq,
                    "close_raw": float(bar["close"]),
                    "net_pnl": pos["realized_gross_pnl"] - (pos["entry_fees_usd"] + pos["realized_exit_fees_usd"])
                })
                continue
            still_open.append(pos)
        open_positions = still_open

        eod_mtm = compute_mtm(cash, date)
        prev_eod_equity = eod_mtm
        equity_rows.append({"date": date, "equity": eod_mtm, "cash": cash, "open_positions": len(open_positions)})

    # Final END_OF_TEST liquidation
    for pos in open_positions:
        x = data.get(pos["ticker"])
        if x is None:
            continue
        available = x.index[(x.index >= start_ts) & (x.index < end_ts)]
        if len(available) == 0:
            continue
        last_date = available[-1]
        last_bar = x.loc[last_date]
        gap_pct = float(last_bar["gap_pct"]) if pd.notna(last_bar["gap_pct"]) else 0.0
        sh_liq = pos["shares"]
        close_tranche(pos, sh_liq, float(last_bar["close"]), last_date, get_regime_at_close(regime, last_date), gap_pct, "END_OF_TEST")
        finalize_cycle(pos, last_date, get_regime_at_close(regime, last_date), gap_pct)
        eot_rows.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"],
            "liquidation_date": last_date, "shares": sh_liq,
            "close_raw": float(last_bar["close"]),
            "net_pnl": pos["realized_gross_pnl"] - (pos["entry_fees_usd"] + pos["realized_exit_fees_usd"])
        })

    fills_df = pd.DataFrame(fills)
    trades_df = pd.DataFrame(cycle_trades)
    equity_df = pd.DataFrame(equity_rows)
    if not equity_df.empty:
        equity_df.iloc[-1, equity_df.columns.get_loc("cash")] = cash
        equity_df.iloc[-1, equity_df.columns.get_loc("equity")] = cash
        equity_df.iloc[-1, equity_df.columns.get_loc("open_positions")] = 0

    event_cash_diff = 0.0
    event_pnl_diff = 0.0
    if not fills_df.empty:
        exp_cash_delta = np.where(
            fills_df["action"].isin(["ENTRY", "PYRAMID"]),
            -(fills_df["shares"] * fills_df["price"] + fills_df["fees_usd"]),
            fills_df["shares"] * fills_df["price"] - fills_df["fees_usd"],
        )
        event_cash_diff = float(np.abs(fills_df["cash_delta_usd"] - exp_cash_delta).max())
        exp_net_pnl = fills_df["gross_pnl_usd"] - fills_df["fees_usd"]
        event_pnl_diff = float(np.abs(fills_df["net_pnl"] - exp_net_pnl).max())

    pos_pnl_diff = 0.0
    if not fills_df.empty and not trades_df.empty:
        f_grp = fills_df.groupby("position_id")["net_pnl"].sum()
        t_grp = trades_df.groupby("position_id")["net_pnl"].sum()
        aligned = pd.concat([f_grp, t_grp], axis=1, keys=["fills", "trades"]).fillna(0.0)
        pos_pnl_diff = float((aligned["fills"] - aligned["trades"]).abs().max())

    total_net_pnl = float(trades_df["net_pnl"].sum()) if not trades_df.empty else 0.0
    cash_delta_sum = float(fills_df["cash_delta_usd"].sum()) if not fills_df.empty else 0.0
    portfolio_cash_diff = max(
        abs((initial_capital + cash_delta_sum) - cash),
        abs((initial_capital + total_net_pnl) - cash),
    )

    recon = {
        "initial_capital": float(initial_capital),
        "total_net_pnl": total_net_pnl,
        "cash_after_liquidation": float(cash),
        "final_equity": float(equity_df["equity"].iloc[-1]) if not equity_df.empty else float(cash),
        "event_cash_recon_diff": event_cash_diff,
        "event_pnl_recon_diff": event_pnl_diff,
        "position_pnl_recon_diff": pos_pnl_diff,
        "portfolio_cash_recon_diff": float(portfolio_cash_diff),
        "reconciled": bool(
            event_cash_diff < RECON_TOL
            and event_pnl_diff < RECON_TOL
            and pos_pnl_diff < RECON_TOL
            and portfolio_cash_diff < RECON_TOL
        ),
    }

    return signals, fills_df, trades_df, equity_df, pd.DataFrame(eot_rows), recon

def summarize_trades(group):
    r = group["return_pct"].dropna()
    wins, losses = r[r > 0], r[r <= 0]
    gp = group.loc[group["net_pnl"] > 0, "net_pnl"].sum()
    gl = abs(group.loc[group["net_pnl"] < 0, "net_pnl"].sum())
    return pd.Series({
        "trades": len(r),
        "win_rate_pct": (r > 0).mean() * 100 if len(r) else np.nan,
        "avg_return_pct": r.mean() if len(r) else np.nan,
        "median_return_pct": r.median() if len(r) else np.nan,
        "avg_win_pct": wins.mean() if len(wins) else np.nan,
        "avg_loss_pct": losses.mean() if len(losses) else np.nan,
        "avg_days": group["days"].mean() if len(r) else np.nan,
        "profit_factor": gp / gl if gl > 0 else np.nan,
        "net_pnl_usd": group["net_pnl"].sum()
    })

def _unique_object_pairs_hook(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result

def _is_strict_int(val):
    return isinstance(val, int) and not isinstance(val, bool)

def load_and_validate_holdings(path="holdings_state.json", expected_count=EXPECTED_HOLDINGS_COUNT, trading_calendar=None):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing {path}")
    raw = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_unique_object_pairs_hook)
    if not isinstance(raw, dict):
        raise ValueError("holdings_state.json root must be an object")
    if expected_count is not None and len(raw) != expected_count:
        raise ValueError(f"Holdings count mismatch: got {len(raw)}, expected {expected_count}")

    cal_set = set(pd.DatetimeIndex(trading_calendar).tz_localize(None).normalize()) if trading_calendar is not None else None
    cleaned = {}
    for raw_key, v in raw.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError("Empty ticker key in holdings_state.json")
        if not isinstance(v, dict):
            raise ValueError(f"Invalid entry schema for {raw_key}")
        missing = HOLDINGS_REQUIRED_KEYS - set(v.keys())
        unknown = set(v.keys()) - HOLDINGS_REQUIRED_KEYS
        if missing:
            raise ValueError(f"Missing keys for {raw_key}: {sorted(missing)}")
        if unknown:
            raise ValueError(f"Unknown keys for {raw_key}: {sorted(unknown)}")
        sym = normalize_symbol(raw_key)
        if sym in cleaned:
            raise ValueError(f"Duplicate normalized ticker: {sym}")

        qty = v["qty"]
        if not _is_strict_int(qty) or qty <= 0:
            raise ValueError(f"Invalid qty for {sym} (must be positive int): {qty!r}")

        cost_raw = v["cost"]
        if isinstance(cost_raw, bool) or not isinstance(cost_raw, (int, float)):
            raise ValueError(f"Invalid cost type for {sym}: {cost_raw!r}")
        cost = float(cost_raw)
        if not np.isfinite(cost) or cost <= 0:
            raise ValueError(f"Invalid cost for {sym}: {cost_raw!r}")

        tranches = v["tranches_bought"]
        if not _is_strict_int(tranches) or tranches < 1 or tranches > (1 + PYRAMID_MAX_ADDS):
            raise ValueError(f"Invalid tranches_bought for {sym}: {tranches!r}")

        entry_ts = parse_strict_iso_date(v["entry_date"], "entry_date") if v["entry_date"] is not None else None
        last_add_ts = parse_strict_iso_date(v["last_add_date"], "last_add_date") if v["last_add_date"] is not None else None
        if cal_set is not None:
            if entry_ts is not None and entry_ts not in cal_set:
                raise ValueError(f"entry_date is not an NYSE trading day for {sym}: {entry_ts.date()}")
            if last_add_ts is not None and last_add_ts not in cal_set:
                raise ValueError(f"last_add_date is not an NYSE trading day for {sym}: {last_add_ts.date()}")
        if entry_ts is not None and last_add_ts is not None and last_add_ts < entry_ts:
            raise ValueError(f"last_add_date < entry_date for {sym}")

        atr_val = v["entry_atr"]
        if atr_val is not None:
            if isinstance(atr_val, bool) or not isinstance(atr_val, (int, float)) or not np.isfinite(float(atr_val)) or float(atr_val) <= 0:
                raise ValueError(f"Invalid entry_atr for {sym}: {atr_val!r}")
            atr_val = float(atr_val)

        stop_val = v["stop"]
        if stop_val is not None:
            if isinstance(stop_val, bool) or not isinstance(stop_val, (int, float)) or not np.isfinite(float(stop_val)) or float(stop_val) <= 0:
                raise ValueError(f"Invalid stop for {sym}: {stop_val!r}")
            stop_val = float(stop_val)

        history_status = "COMPLETE" if (entry_ts is not None and last_add_ts is not None) else "POSITION_HISTORY_INCOMPLETE"
        cleaned[sym] = {
            "qty": int(qty), "cost": cost,
            "entry_date": entry_ts.strftime("%Y-%m-%d") if entry_ts is not None else None,
            "entry_atr": atr_val, "stop": stop_val,
            "tranches_bought": int(tranches),
            "last_add_date": last_add_ts.strftime("%Y-%m-%d") if last_add_ts is not None else None,
            "history_status": history_status,
        }
    return cleaned