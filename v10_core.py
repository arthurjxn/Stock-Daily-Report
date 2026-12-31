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
# 1. SINGLE SOURCE OF TRUTH PARAMETERS (V10-SP500-DJIA-NDX)
# ============================================================
EXPECTED_HOLDINGS_COUNT = 35
INITIAL_CAPITAL = 50000.0
STRONG_INITIAL_BUDGET_PCT = 0.60
MAX_SYMBOL_BUDGET_PCT = 1.00
DISABLE_POSITION_CAPS = True

# RISK_OFF 硬拦截与分级加仓参数（恢复新开仓拦截，仅保留高浮盈+强趋势确认加仓）
ENABLE_RISK_OFF_PROBE = False
RISK_OFF_VIX_CAP = 30
RISK_OFF_INITIAL_BUDGET_PCT = 0.0
ENABLE_RISK_OFF_PYRAMID = True
RISK_OFF_PYRAMID_MIN_PNL_PCT = 8.0
RISK_OFF_PYRAMID_MIN_ADX = 25.0
RISK_OFF_PYRAMID_STEP_BUDGET_PCT = 0.10
RISK_OFF_MAX_SYMBOL_BUDGET_PCT = 0.25
RISK_OFF_MAX_TRANCHES = 2
RISK_OFF_STOP_ATR = 2.0
RISK_OFF_REQUIRE_TREND_FOR_PYRAMID = True

FEE_PER_SIDE_USD = 1.5
SLIPPAGE_BPS = 10.0

# Pre-entry gap execution guard (restored V10 baseline: downside guard only)
ENABLE_ENTRY_GAP_GUARD = True
ENTRY_GAP_HARD_STOP_PCT = -8.0   # <= -8.0%: cancel entry
ENTRY_GAP_SOFT_PCT = -3.0        # (-8.0%, -3.0%]: scale initial budget
ENTRY_GAP_SOFT_MULT = 0.50

# Optional drawdown-aware throttle
ENABLE_DD_THROTTLE = False
DD_THROTTLE_TRIGGER_PCT = -25.0
DD_THROTTLE_MULT = 0.50

STOP_ATR = 2.5
RECALC_STOP_ON_PYRAMID = True

# ============================================================
# ATR TRAILING STOP
# ============================================================
ENABLE_TRAILING_STOP = False
# Activate trailing stop after price rises by 2 initial ATR
TRAILING_ACTIVATION_ATR = 2.0
# Trailing distance based on latest confirmed ATR
TRAILING_STOP_ATR = 2.5

ENABLE_SCALE_OUT = False

ENABLE_GAP_UP_PULLBACK = True
GAP_UP_MIN_PCT = 10.0
GAP_UP_MIN_RVOL = 2.0

ENABLE_PYRAMIDING = True
PYRAMID_REQUIRE_PROFIT_FOR_GUP = False
PYRAMID_MIN_PROFIT_ATR = 1.5
PYRAMID_STEP_BUDGET_PCT = 0.40
PYRAMID_MIN_DAYS_GAP = 1
PYRAMID_MIN_TRADING_DAYS_GAP = 1
PYRAMID_MAX_ADDS = 2

STRICT_UPTREND_ONLY = False
MAX_ATR_PCT_NON_DEFENSIVE = 6.5
MIN_ADV_USD = 5_000_000
BREAKOUT_MIN_ADV_USD = 10_000_000
BREAKOUT_MIN_RVOL = 1.5
BREAKOUT_MIN_ADX = 999.0
BREAKOUT_MIN_CLOSE_POS = 0.70
MAX_OPEN_POSITIONS = 20

MIN_TRADE_NOTIONAL_FOR_STATS = 100.0

PROXY_SYMBOL = "SPY"
SIGNAL_EXCLUDED_FROM_POOL = {"SPY", "QQQ", "VOO", "DIA"}
EXCLUDED_FROM_POOL = SIGNAL_EXCLUDED_FROM_POOL
DEFENSIVE = {"JNJ", "UNH", "CVS", "HRL", "MCD", "WMT", "MO", "VPU", "XOM"}

REQUIRED_INDICATOR_COLS = [
    "close", "open", "high", "low", "rsi", "atr", "atr_pct", "adx", "adx_up",
    "pdi", "mdi", "ma20", "ma50", "ma200", "ma20_gt_50",
    "ma50_up", "rvol", "high20", "close_pos", "bull", "adv20"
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

MAX_SIGNAL_UNIVERSE_SIZE = 1500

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
# 2. NYSE TRADING CALENDAR & DATE HELPERS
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
# 3. UNIVERSE CONFIG & POINT-IN-TIME YEARLY SNAPSHOTS
# ============================================================
def normalize_symbol(sym):
    return str(sym).strip().upper().replace(".", "-")

def _find_repo_root():
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "v10_universe.json").exists() or (candidate / ".git").exists():
            return candidate
    return here

def load_universe_config():
    default_cfg = {
        "excluded_from_pool": sorted(normalize_symbol(x) for x in SIGNAL_EXCLUDED_FROM_POOL),
        "custom_tickers": [
            normalize_symbol(x) for x in CUSTOM_TICKERS.replace("\n", ",").split(",") if x.strip()
        ],
        "yearly_snapshots": {},
    }
    cfg_path = _find_repo_root() / "v10_universe.json"
    if not cfg_path.exists():
        return default_cfg
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return default_cfg
    if not isinstance(raw, dict):
        return default_cfg

    merged = {
        "excluded_from_pool": default_cfg["excluded_from_pool"],
        "custom_tickers": default_cfg["custom_tickers"],
        "yearly_snapshots": {},
    }
    for key in ("excluded_from_pool", "custom_tickers"):
        val = raw.get(key)
        if isinstance(val, list):
            merged[key] = list(dict.fromkeys(normalize_symbol(x) for x in val if str(x).strip()))

    snaps = raw.get("yearly_snapshots")
    if isinstance(snaps, dict):
        for yr, payload in snaps.items():
            if not isinstance(payload, dict):
                continue
            merged["yearly_snapshots"][str(yr)] = {
                "sp500": list(dict.fromkeys(normalize_symbol(x) for x in payload.get("sp500", []) if str(x).strip())),
                "ndx100": list(dict.fromkeys(normalize_symbol(x) for x in payload.get("ndx100", []) if str(x).strip())),
                "dow30": list(dict.fromkeys(normalize_symbol(x) for x in payload.get("dow30", []) if str(x).strip())),
            }
    return merged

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

def _extract_tickers_from_tables(tables, candidate_cols):
    found = []
    for t in tables:
        cols = {str(c).strip().lower(): c for c in t.columns}
        for cand in candidate_cols:
            if cand in cols:
                col = cols[cand]
                syms = [normalize_symbol(x) for x in t[col].dropna().tolist()]
                syms = [s for s in syms if s and len(s) <= 6 and s.replace("-", "").isalnum()]
                if len(syms) > len(found):
                    found = syms
    return sorted(set(found))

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
    return best if best else _extract_tickers_from_tables(tables, candidate_cols)

def fetch_sp500_tickers(cfg=None, year=None):
    cfg = cfg or load_universe_config()
    snaps = cfg.get("yearly_snapshots") or {}
    if year is not None and str(year) in snaps and snaps[str(year)].get("sp500"):
        return snaps[str(year)]["sp500"], f"snapshot:yearly:{year}"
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

def fetch_dow_tickers(cfg=None, year=None):
    cfg = cfg or load_universe_config()
    snaps = cfg.get("yearly_snapshots") or {}
    if year is not None and str(year) in snaps and snaps[str(year)].get("dow30"):
        return snaps[str(year)]["dow30"], f"snapshot:yearly:{year}"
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

def fetch_nasdaq100_tickers(cfg=None, year=None):
    cfg = cfg or load_universe_config()
    snaps = cfg.get("yearly_snapshots") or {}
    if year is not None and str(year) in snaps and snaps[str(year)].get("ndx100"):
        return snaps[str(year)]["ndx100"], f"snapshot:yearly:{year}"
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

def get_active_universe_for_year(cfg, year: int, fallback_symbols=None):
    excluded = set(cfg.get("excluded_from_pool") or SIGNAL_EXCLUDED_FROM_POOL)
    custom = [s for s in cfg.get("custom_tickers", []) if s not in excluded]
    snaps = cfg.get("yearly_snapshots") or {}
    yr_snap = snaps.get(str(int(year)))

    if isinstance(yr_snap, dict):
        pooled = (
            list(yr_snap.get("sp500") or [])
            + list(yr_snap.get("ndx100") or [])
            + list(yr_snap.get("dow30") or [])
            + custom
        )
        active = {normalize_symbol(s) for s in pooled if str(s).strip()} - excluded
        if active:
            return active, f"snapshot:{year}"

    if fallback_symbols is not None:
        return {normalize_symbol(s) for s in fallback_symbols} - excluded, "fallback:pool"
    return set(), "missing"

def build_universe(out_dir=None, extra_holdings=None, require_dow=True, require_ndx=True, year=None):
    cfg = load_universe_config()
    excluded = set(cfg.get("excluded_from_pool") or SIGNAL_EXCLUDED_FROM_POOL)
    custom = [s for s in cfg.get("custom_tickers", []) if s not in excluded]
    sp500, sp_src = fetch_sp500_tickers(cfg, year=year)
    dow30, dow_src = fetch_dow_tickers(cfg, year=year)
    ndx100, ndx_src = fetch_nasdaq100_tickers(cfg, year=year)

    if require_dow and len(dow30) < 25:
        raise RuntimeError(f"Dow 30 fetch failed ({len(dow30)}, {dow_src})")
    if require_ndx and len(ndx100) < 80:
        raise RuntimeError(f"Nasdaq-100 fetch failed ({len(ndx100)}, {ndx_src})")

    signal_universe = list(dict.fromkeys(custom + sp500 + dow30 + ndx100))
    signal_universe = [s for s in signal_universe if s not in excluded]
    assert len(signal_universe) <= MAX_SIGNAL_UNIVERSE_SIZE, (
        f"Universe unexpectedly large: {len(signal_universe)} > {MAX_SIGNAL_UNIVERSE_SIZE}"
    )

    holdings_syms = [normalize_symbol(x) for x in (extra_holdings or []) if x]
    monitor_universe = list(dict.fromkeys(signal_universe + holdings_syms))

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        sp_set, dow_set, ndx_set, custom_set = (
            set(sp500), set(dow30), set(ndx100), set(custom)
        )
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
            "snapshot_year": year if year is not None else "latest",
            "yearly_snapshots_count": len(cfg.get("yearly_snapshots") or {}),
            "custom_count": len(custom_set),
            "sp500_count": len(sp_set), "sp500_source": sp_src,
            "dow30_count": len(dow_set), "dow30_source": dow_src,
            "ndx100_count": len(ndx_set), "ndx100_source": ndx_src,
            "signal_universe_total": len(signal_universe),
            "monitor_universe_total": len(monitor_universe),
        }]).to_csv(out_path / "universe_sources.csv", index=False)

    return signal_universe, monitor_universe, {
        "sp500_source": sp_src,
        "dow30_source": dow_src,
        "ndx100_source": ndx_src,
    }

def build_yearly_universe_map(years, extra_holdings=None):
    cfg = load_universe_config()
    base_sig, base_mon, _ = build_universe(extra_holdings=extra_holdings, year=None)
    yearly_map = {}
    sources = {}
    for y in sorted({int(x) for x in years}):
        active, src = get_active_universe_for_year(cfg, y, fallback_symbols=base_sig)
        yearly_map[int(y)] = active
        sources[int(y)] = src
    return yearly_map, sources, base_mon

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
    """Regime confirmed using today's closing data (for T+1 open signals & reporting)."""
    if regime is None or len(regime) == 0:
        return "UNKNOWN"
    s = regime.sort_index()
    prior = s.loc[s.index <= pd.Timestamp(date).normalize()]
    return str(prior.iloc[-1]) if not prior.empty else "UNKNOWN"

def get_regime_before_open(regime, date):
    """Most recent regime confirmed strictly before today's open (P0.1)."""
    if regime is None or len(regime) == 0:
        return "UNKNOWN"
    s = regime.sort_index()
    prior = s.loc[s.index < pd.Timestamp(date).normalize()]
    return str(prior.iloc[-1]) if not prior.empty else "UNKNOWN"

def get_regime_at(regime, date):
    return get_regime_at_close(regime, date)

def is_row_valid_for_signal(row):
    if any(pd.isna(row[k]) for k in REQUIRED_INDICATOR_COLS):
        return False
    adv_usd = float(row["adv20"])
    return np.isfinite(adv_usd) and adv_usd >= MIN_ADV_USD

def is_stock_trend_confirmed(row):
    try:
        close = float(row["close"])
        ma50 = float(row["ma50"])
        ma200 = float(row["ma200"])
        pdi = float(row["pdi"])
        mdi = float(row["mdi"])
        ma50_up = bool(row["ma50_up"])
    except Exception:
        return False
    if not all(np.isfinite(v) for v in (close, ma50, ma200, pdi, mdi)):
        return False
    return (close > ma50) and ma50_up and (close >= ma200) and (pdi > mdi)

def classify_buy_signal(symbol, z, regime_state, vix):
    if symbol in SIGNAL_EXCLUDED_FROM_POOL:
        return None
    if not is_row_valid_for_signal(z):
        return None
    price = float(z["close"])
    adv_usd = float(z["adv20"])
    vix_f = float(vix) if pd.notna(vix) else np.nan
    panic = np.isfinite(vix_f) and vix_f >= RISK_OFF_VIX_CAP
    if panic:
        return None

    is_risk_off = regime_state == "RISK_OFF"
    # 硬拦截：RISK_OFF 下禁止新开仓探针
    if is_risk_off and not ENABLE_RISK_OFF_PROBE:
        return None
    if STRICT_UPTREND_ONLY and regime_state != "UPTREND":
        return None

    stop_mult = RISK_OFF_STOP_ATR if is_risk_off else STOP_ATR
    size_mult = (RISK_OFF_INITIAL_BUDGET_PCT / STRONG_INITIAL_BUDGET_PCT) if (is_risk_off and STRONG_INITIAL_BUDGET_PCT > 0) else 1.0

    if ENABLE_GAP_UP_PULLBACK and bool(z["gap_up_pullback"]):
        return ("GAP_UP_PULLBACK", stop_mult, size_mult, True)
    if float(z["atr_pct"]) > MAX_ATR_PCT_NON_DEFENSIVE and symbol not in DEFENSIVE:
        return None
    trend_ok = is_stock_trend_confirmed(z)
    if (
        adv_usd >= BREAKOUT_MIN_ADV_USD
        and price > float(z["high20"])
        and trend_ok
        and float(z["rvol"]) >= BREAKOUT_MIN_RVOL
        and BREAKOUT_MIN_ADX <= float(z["adx"]) <= 45.0
        and bool(z["adx_up"])
        and float(z["rsi"]) <= 68.0
        and float(z["close_pos"]) >= BREAKOUT_MIN_CLOSE_POS
    ):
        return ("BREAKOUT WATCH", stop_mult, size_mult, True)
    return None

def is_sell_signal(z):
    return pd.notna(z["ma50"]) and (float(z["close"]) < float(z["ma50"])) and (not bool(z["ma50_up"]))

def calculate_initial_stop(entry_price, atr, stop_mult=STOP_ATR):
    return float(entry_price) - float(stop_mult) * float(atr)

def recalc_stop_on_pyramid(current_stop, avg_cost, atr, stop_mult=STOP_ATR):
    if not RECALC_STOP_ON_PYRAMID:
        return float(current_stop)
    cand = float(avg_cost) - float(stop_mult) * float(atr)
    return max(float(current_stop), cand)

def update_trailing_stop(pos, bar, date=None):
    """
    Update trailing stop using completed daily bar.
    Important:
    - Today's high, close, and ATR are only confirmed at today's close.
    - Updated stop becomes effective from next trading day.
    - Stop can only move upward, never downward, and must not exceed today's close.
    """
    if not ENABLE_TRAILING_STOP:
        return
    high = bar.get("high", np.nan)
    close = bar.get("close", np.nan)
    atr = bar.get("atr", np.nan)
    if not np.isfinite(high) or not np.isfinite(close) or not np.isfinite(atr):
        return
    if float(high) <= 0 or float(close) <= 0 or float(atr) <= 0:
        return
    entry_price = float(pos.get("entry_price", pos.get("avg_entry", 0.0)))
    initial_atr = float(pos.get("initial_atr", 0.0))
    if entry_price <= 0 or initial_atr <= 0:
        return

    previous_high = float(pos.get("highest_high_since_entry", entry_price))
    highest_high = max(previous_high, float(high))
    pos["highest_high_since_entry"] = highest_high

    activation_price = entry_price + TRAILING_ACTIVATION_ATR * initial_atr
    if highest_high < activation_price:
        return

    if not pos.get("trailing_active", False):
        pos["trailing_activation_date"] = date
    pos["trailing_active"] = True

    candidate_stop = highest_high - TRAILING_STOP_ATR * float(atr)
    # A newly calculated stop must not exceed today's close.
    candidate_stop = min(candidate_stop, float(close))
    previous_stop = float(pos["stop"])
    new_stop = max(previous_stop, candidate_stop)
    assert new_stop >= previous_stop - 1e-8, (
        f"Trailing stop moved downward for {pos['ticker']}: {new_stop} < {previous_stop}"
    )
    if new_stop > previous_stop:
        pos["stop"] = new_stop
        pos["trailing_stop"] = new_stop
        pos["stop_type"] = "TRAILING"
        pos["trailing_stop_updated_date"] = date

def calculate_position_size(equity, cash, entry_price, budget_pct=STRONG_INITIAL_BUDGET_PCT):
    exec_price = float(entry_price) * (1 + SLIPPAGE_BPS / 10000.0)
    target_budget = min(float(equity) * float(budget_pct), max(0.0, float(cash) - FEE_PER_SIDE_USD))
    shares = int(target_budget // exec_price)
    return shares, exec_price

def compute_gap_stop_raw_price(bar_open, stop_price):
    return min(float(bar_open), float(stop_price))

def _finite_float_or_none(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None

def evaluate_entry_gap_guard(bar_open, prev_close):
    if not ENABLE_ENTRY_GAP_GUARD:
        return True, 1.0, 0.0
    o = _finite_float_or_none(bar_open)
    pc = _finite_float_or_none(prev_close)
    if o is None or o <= 0 or pc is None or pc <= 0:
        return True, 1.0, 0.0
    gap_pct = (o / pc - 1.0) * 100.0
    if gap_pct <= ENTRY_GAP_HARD_STOP_PCT:
        return False, 0.0, gap_pct
    if gap_pct <= ENTRY_GAP_SOFT_PCT:
        return True, float(ENTRY_GAP_SOFT_MULT), gap_pct
    return True, 1.0, gap_pct

def evaluate_pyramid_add(
    pos, sig, bar_open=None, equity=None, cash=None, day_regime=None,
    current_date=None, trading_calendar=None, row=None
):
    if not ENABLE_PYRAMIDING:
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "PYRAMIDING_DISABLED"}
    tranches = int(pos.get("tranches_bought", 1))
    if tranches >= (1 + PYRAMID_MAX_ADDS):
        return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "MAX_ADDS_REACHED"}

    avg_entry = _finite_float_or_none(pos.get("cost"))
    if avg_entry is None and float(pos.get("shares", 0) or 0) > 0 and pos.get("cost_basis_usd") is not None:
        avg_entry = _finite_float_or_none(float(pos["cost_basis_usd"]) / float(pos["shares"]))

    ref_price = _finite_float_or_none(bar_open)
    if ref_price is None:
        ref_price = _finite_float_or_none((sig or {}).get("close"))

    is_risk_off = day_regime == "RISK_OFF"
    if is_risk_off:
        if not ENABLE_RISK_OFF_PYRAMID:
            return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "RISK_OFF_PYRAMID_DISABLED"}
        if tranches >= RISK_OFF_MAX_TRANCHES:
            return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "RISK_OFF_MAX_TRANCHES"}
        if RISK_OFF_REQUIRE_TREND_FOR_PYRAMID and (row is None or not is_stock_trend_confirmed(row)):
            return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "RISK_OFF_STOCK_TREND_NOT_CONFIRMED"}
        if avg_entry is None or avg_entry <= 0 or ref_price is None:
            return {"status": "CONDITIONAL_DATA_MISSING", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "MISSING_COST_OR_PRICE_FOR_RISK_OFF_PNL"}
        pnl_pct = (ref_price / avg_entry - 1.0) * 100.0
        if pnl_pct < RISK_OFF_PYRAMID_MIN_PNL_PCT:
            return {
                "status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None,
                "reason": f"RISK_OFF_PNL_BELOW_{RISK_OFF_PYRAMID_MIN_PNL_PCT:.1f}% ({pnl_pct:.2f}%)"
            }
    else:
        if not sig or not sig.get("signal"):
            return {"status": "BLOCKED", "shares": 0, "exec_price": 0.0, "new_stop": None, "reason": "NO_TECH_BUY_SIGNAL"}

    atr_ref = _finite_float_or_none(pos.get("entry_atr"))
    if atr_ref is None:
        atr_ref = _finite_float_or_none(pos.get("atr_signal"))
    if atr_ref is None:
        atr_ref = _finite_float_or_none((sig or {}).get("atr"))

    sig_name = (sig or {}).get("signal") or "TREND_CONFIRMED"
    needs_profit_check = (sig_name != "GAP_UP_PULLBACK") or PYRAMID_REQUIRE_PROFIT_FOR_GUP
    if (not is_risk_off) and needs_profit_check:
        if avg_entry is None or atr_ref is None or atr_ref <= 0:
            return {
                "status": "CONDITIONAL_DATA_MISSING", "shares": 0, "exec_price": 0.0,
                "new_stop": None, "reason": "MISSING_COST_OR_ATR_FOR_THRESHOLD"
            }
        if ref_price is None:
            return {
                "status": "CONDITIONAL_DATA_MISSING", "shares": 0, "exec_price": 0.0,
                "new_stop": None, "reason": "MISSING_REF_PRICE_FOR_ATR_THRESHOLD"
            }
        threshold = avg_entry + PYRAMID_MIN_PROFIT_ATR * atr_ref
        if ref_price < threshold:
            return {
                "status": "BLOCKED", "shares": 0, "exec_price": 0.0,
                "new_stop": None, "reason": f"PROFIT_ATR_THRESHOLD_NOT_MET ({ref_price:.2f} < {threshold:.2f})"
            }

    cur_stop = _finite_float_or_none(pos.get("stop"))
    atr_new = _finite_float_or_none((sig or {}).get("atr"))
    stop_mult = RISK_OFF_STOP_ATR if is_risk_off else STOP_ATR
    new_stop = None
    if cur_stop is not None and avg_entry is not None and atr_new is not None and atr_new > 0:
        new_stop = recalc_stop_on_pyramid(cur_stop, avg_entry, atr_new, stop_mult=stop_mult)

    return {
        "status": "ELIGIBLE", "shares": 0, "exec_price": 0.0,
        "new_stop": new_stop,
        "reason": f"{'RISK_OFF_TREND_CONFIRMED_HIGH_PNL_' if is_risk_off else ''}TECH_SIGNAL_{sig_name}_ATR_OK"
    }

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
                "strong_signal": bool(buy_sig[3]), "size_mult": float(buy_sig[2]),
                "stop_status": "NOT_OPEN", "close_based_ref_stop": close_ref_stop,
                "reason": f"触发 {buy_sig[0]} (仓位系数 {float(buy_sig[2]):.2f})"
            }
        return {
            "ticker": symbol, "action": "NONE", "signal": None, "strong_signal": False,
            "size_mult": 0.0, "stop_status": "NOT_OPEN", "close_based_ref_stop": close_ref_stop,
            "reason": ""
        }

    stop_confirmed = holding_state.get("stop")
    stop_status = f"{stop_confirmed:.2f}" if stop_confirmed is not None else "STOP_DATA_MISSING"
    if stop_confirmed is not None and low <= float(stop_confirmed):
        return {
            "ticker": symbol, "action": "EXIT_STOP", "signal": None, "strong_signal": False,
            "size_mult": 0.0, "stop_status": stop_status, "close_based_ref_stop": close_ref_stop,
            "reason": f"盘中低点 {low:.2f} <= 已确认止损 {float(stop_confirmed):.2f}"
        }
    if sell_sig:
        return {
            "ticker": symbol, "action": "EXIT_SELL_SIGNAL", "signal": None, "strong_signal": False,
            "size_mult": 0.0, "stop_status": stop_status, "close_based_ref_stop": close_ref_stop,
            "reason": "收盘 < MA50 且 MA50 拐头向下（优先于加仓）"
        }

    if buy_sig or (regime_state == "RISK_OFF" and ENABLE_RISK_OFF_PYRAMID and is_stock_trend_confirmed(row)):
        acct = account_state or {}
        pos_view = {
            "shares": holding_state["qty"],
            "cost": holding_state["cost"],
            "cost_basis_usd": holding_state["qty"] * holding_state["cost"],
            "budget_used_usd": holding_state["qty"] * holding_state["cost"],
            "tranches_bought": holding_state["tranches_bought"],
            "entry_atr": holding_state.get("entry_atr"),
            "atr_signal": holding_state.get("entry_atr"),
            "stop": stop_confirmed,
            "last_add_date": holding_state.get("last_add_date"),
        }
        sig_name = buy_sig[0] if buy_sig else "TREND_CONFIRMED"
        pyr = evaluate_pyramid_add(
            pos_view, {"signal": sig_name, "atr": atr, "close": c},
            bar_open=acct.get("bar_open") if acct.get("bar_open") is not None else c,
            equity=acct.get("equity"), cash=acct.get("cash"), day_regime=regime_state,
            current_date=current_date, trading_calendar=trading_calendar, row=row
        )
        return {
            "ticker": symbol, "action": f"PYRAMID_{pyr['status']}", "signal": sig_name,
            "strong_signal": bool(buy_sig[3]) if buy_sig else False,
            "size_mult": float(buy_sig[2]) if buy_sig else 0.0,
            "stop_status": stop_status, "close_based_ref_stop": close_ref_stop,
            "reason": pyr["reason"]
        }

    return {
        "ticker": symbol, "action": "HOLD", "signal": None, "strong_signal": False,
        "size_mult": 0.0, "stop_status": stop_status, "close_based_ref_stop": close_ref_stop,
        "reason": "未触发止损/MA50卖出或加仓条件"
    }

# ============================================================
# 6. BACKTEST ENGINE (V11.0-TIMING-FIX + ATR TRAILING STOP)
# ============================================================
def scan_signals_frame(data, regime, vix, start, end, yearly_universe=None):
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    cfg = load_universe_config()
    all_syms = set(data.keys())
    rows = []

    for symbol, x in data.items():
        if symbol in SIGNAL_EXCLUDED_FROM_POOL:
            continue
        dates = x.index[(x.index >= start_ts) & (x.index < end_ts)]
        for date in dates:
            yr = int(date.year)
            if yearly_universe is not None and yr in yearly_universe:
                active_syms = yearly_universe[yr]
            else:
                active_syms, _ = get_active_universe_for_year(cfg, yr, fallback_symbols=all_syms)
            if active_syms and symbol not in active_syms:
                continue

            state = get_regime_at_close(regime, date)
            if state == "UNKNOWN":
                continue
            prior_vix = vix.loc[vix.index <= date] if (vix is not None and not vix.empty) else pd.Series(dtype=float)
            vix_value = prior_vix.iloc[-1] if not prior_vix.empty else np.nan
            row = x.loc[date]
            if not is_row_valid_for_signal(row):
                continue
            sig = classify_buy_signal(symbol, row, state, vix_value)
            if sig:
                rows.append({
                    "ticker": symbol, "date": date, "signal": sig[0],
                    "strong_signal": bool(sig[3]), "close": float(row["close"]),
                    "atr": float(row["atr"]), "atr_pct": float(row["atr_pct"]),
                    "rsi": float(row["rsi"]), "adx": float(row["adx"]),
                    "rvol": float(row["rvol"]), "close_pos": float(row["close_pos"]),
                    "regime": state, "qty_factor": float(sig[2]),
                    "stop_atr": float(sig[1]), "adv_usd": float(row["adv20"])
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

def run_backtest_engine(
    data, regime, vix, start, end,
    initial_capital=INITIAL_CAPITAL, trading_calendar=None, yearly_universe=None
):
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    all_dates = sorted(set().union(*(set(x.index) for x in data.values()))) if data else []
    years_in_run = sorted({int(d.year) for d in all_dates if start_ts <= d < end_ts})

    if yearly_universe is None:
        cfg = load_universe_config()
        all_syms = set(data.keys())
        yearly_universe = {
            y: get_active_universe_for_year(cfg, y, fallback_symbols=all_syms)[0]
            for y in years_in_run
        }

    signals = scan_signals_frame(data, regime, vix, start_ts, end_ts, yearly_universe=yearly_universe)

    signal_map = {}
    if not signals.empty:
        for _, r in signals.sort_values(["date", "ticker"]).iterrows():
            signal_map[(r["ticker"], pd.Timestamp(r["date"]))] = r

    cash = float(initial_capital)
    peak_equity = float(initial_capital)
    open_positions, fills, cycle_trades, equity_rows, eot_rows = [], [], [], [], []
    pos_seq = 0

    def position_market_value_usd(pos, date):
        x = data[pos["ticker"]]
        available = x.loc[x.index <= date]
        if available.empty:
            return 0.0
        return float(available.iloc[-1]["close"]) * pos["shares"]

    def close_position_tranche(
        pos, sell_shares, raw_price, date, day_regime, gap_pct, reason, action_label,
        execution_type="OPEN", signal_date=None, signal_regime=None, pending_exit=False,
        stop_type=None, stop_price_at_execution=None
    ):
        nonlocal cash
        sell_shares = min(sell_shares, pos["shares"])
        if sell_shares <= 0:
            return
        exec_price = float(raw_price) * (1 - SLIPPAGE_BPS / 10000.0)
        avg_entry = pos["cost_basis_usd"] / pos["shares"]
        allocated_entry_fee = pos["entry_fees_usd"] * (sell_shares / pos["shares"])
        allocated_cost = avg_entry * sell_shares
        gross_pnl = (exec_price - avg_entry) * sell_shares
        fees_usd = allocated_entry_fee + FEE_PER_SIDE_USD
        net_pnl = gross_pnl - fees_usd
        cash_delta = (exec_price * sell_shares) - FEE_PER_SIDE_USD
        cash += cash_delta

        pos["realized_gross_pnl"] += gross_pnl
        pos["realized_fees_usd"] += fees_usd
        pos["realized_net_pnl"] += net_pnl
        pos["exit_reasons"].append(reason)
        if reason == "STOP" and stop_type is not None:
            pos["stop_exit_types"].append(stop_type)

        fills.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"], "signal": pos["signal"],
            "action": action_label, "exit_reason": reason, "date": date, "regime": day_regime,
            "gap_pct": gap_pct, "shares": int(sell_shares), "price": float(exec_price), "avg_entry": float(avg_entry),
            "gross_pnl_usd": float(gross_pnl), "fees_usd": float(fees_usd), "net_pnl": float(net_pnl),
            "cash_delta_usd": float(cash_delta),
            "return_pct": (net_pnl / allocated_cost * 100.0) if allocated_cost > 0 else 0.0,
            # V11.0 审计字段
            "signal_date": signal_date,
            "execution_date": date,
            "signal_regime": signal_regime if signal_regime is not None else day_regime,
            "execution_regime": day_regime,
            "execution_type": execution_type,
            "pending_exit": bool(pending_exit),
            "execution_raw_price": float(raw_price),
            "execution_price": float(exec_price),
            # Trailing stop 审计字段
            "stop_type": stop_type,
            "stop_price_at_execution": stop_price_at_execution,
            "trailing_active": bool(pos.get("trailing_active", False)),
            "trailing_activation_date": pos.get("trailing_activation_date"),
            "trailing_stop_updated_date": pos.get("trailing_stop_updated_date"),
            "highest_high_since_entry": pos.get("highest_high_since_entry"),
        })
        pos["shares"] -= sell_shares
        pos["cost_basis_usd"] -= allocated_cost
        pos["entry_fees_usd"] -= allocated_entry_fee
        pos["budget_used_usd"] = max(0.0, pos["budget_used_usd"] - allocated_cost)

    def finalize_cycle(pos, exit_date, exit_regime, exit_gap_pct):
        primary_reason = (
            "STOP" if "STOP" in pos["exit_reasons"]
            else "SELL_SIGNAL" if "SELL_SIGNAL" in pos["exit_reasons"]
            else pos["exit_reasons"][-1] if pos["exit_reasons"] else "END_OF_TEST"
        )
        stop_types = pos.get("stop_exit_types") or []
        primary_stop_type = (
            "TRAILING" if "TRAILING" in stop_types
            else ("INITIAL" if "INITIAL" in stop_types else None)
        )
        total_notional = pos["total_bought_usd"]
        ret_pct = (pos["realized_net_pnl"] / total_notional * 100.0) if total_notional > 0 else 0.0
        cycle_trades.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"], "signal": pos["signal"],
            "entry_date": pos["entry_date"], "exit_date": exit_date,
            "entry_regime": pos["entry_regime"], "exit_regime": exit_regime,
            "exit_gap_pct": exit_gap_pct, "exit_is_gap_5pct": abs(exit_gap_pct) >= 5.0,
            "exit_reason": primary_reason, "stop_type": primary_stop_type,
            "trailing_active_at_exit": bool(pos.get("trailing_active", False)),
            "trailing_activation_date": pos.get("trailing_activation_date"),
            "trailing_stop_updated_date": pos.get("trailing_stop_updated_date"),
            "highest_high_since_entry": pos.get("highest_high_since_entry"),
            "tranches_bought": pos["tranches_bought"],
            "pyramided": pos["tranches_bought"] > 1,
            "max_budget_pct_used": pos["max_budget_pct_used"],
            "total_bought_usd": total_notional, "gross_pnl_usd": pos["realized_gross_pnl"],
            "fees_usd": pos["realized_fees_usd"], "net_pnl": pos["realized_net_pnl"],
            "return_pct": ret_pct, "days": pos["days"]
        })

    for date in all_dates:
        day_regime = get_regime_before_open(regime, date)
        close_regime = get_regime_at_close(regime, date)
        is_risk_off = day_regime == "RISK_OFF"
        allow_new_entries = day_regime != "UNKNOWN"
        allow_pyramids = day_regime != "UNKNOWN"
        yr_active = yearly_universe.get(int(date.year))
        still_open = []

        # 1) Position management: Pending Exit (OPEN) -> Gap STOP (OPEN) -> Intraday STOP -> Detect MA50 -> Trailing Stop Update
        for pos in open_positions:
            x = data[pos["ticker"]]
            if date not in x.index:
                still_open.append(pos)
                continue

            bar = x.loc[date]
            pos["days"] += 1
            bar_open = float(bar["open"])
            bar_low = float(bar["low"])
            gap_pct = float(bar["gap_pct"]) if pd.notna(bar["gap_pct"]) else 0.0

            pending_reason = pos.get("pending_exit_reason")
            if pending_reason is not None:
                if np.isfinite(bar_open) and bar_open > 0:
                    sig_date = pos.get("pending_exit_signal_date")
                    sig_regime = pos.get("pending_exit_signal_regime")
                    close_position_tranche(
                        pos, pos["shares"], bar_open, date, day_regime, gap_pct,
                        pending_reason, "EXIT",
                        execution_type="OPEN", signal_date=sig_date,
                        signal_regime=sig_regime, pending_exit=True,
                        stop_type=None, stop_price_at_execution=None
                    )
                    finalize_cycle(pos, date, close_regime, gap_pct)
                    continue

            stop_type_at_execution = pos.get("stop_type", "INITIAL")
            stop_price_at_execution = float(pos["stop"])

            if np.isfinite(bar_open) and bar_open > 0 and bar_open < float(pos["stop"]):
                stop_raw_price = compute_gap_stop_raw_price(bar_open, pos["stop"])
                close_position_tranche(
                    pos, pos["shares"], stop_raw_price, date, day_regime, gap_pct,
                    "STOP", "EXIT", execution_type="OPEN", pending_exit=False,
                    stop_type=stop_type_at_execution,
                    stop_price_at_execution=stop_price_at_execution
                )
                finalize_cycle(pos, date, close_regime, gap_pct)
                continue

            if bar_low <= pos["stop"]:
                stop_raw_price = compute_gap_stop_raw_price(bar["open"], pos["stop"])
                close_position_tranche(
                    pos, pos["shares"], stop_raw_price, date, day_regime, gap_pct,
                    "STOP", "EXIT", execution_type="INTRADAY", pending_exit=False,
                    stop_type=stop_type_at_execution,
                    stop_price_at_execution=stop_price_at_execution
                )
                finalize_cycle(pos, date, close_regime, gap_pct)
                continue

            if pd.notna(bar["ma50"]) and is_sell_signal(bar):
                if pos.get("pending_exit_reason") is None:
                    pos["pending_exit_reason"] = "SELL_SIGNAL"
                    pos["pending_exit_signal_date"] = date
                    pos["pending_exit_signal_regime"] = close_regime
                still_open.append(pos)
                continue

            # Update trailing stop AFTER today's stop checks; effective from next trading day
            update_trailing_stop(pos, bar, date)
            still_open.append(pos)

        open_positions = still_open
        mtm = cash + sum(position_market_value_usd(pos, date) for pos in open_positions)
        peak_equity = max(peak_equity, mtm)
        dd_pct = ((mtm / peak_equity) - 1.0) * 100.0 if peak_equity > 0 else 0.0
        dd_mult = DD_THROTTLE_MULT if (ENABLE_DD_THROTTLE and dd_pct <= DD_THROTTLE_TRIGGER_PCT) else 1.0
        equity_rows.append({"date": date, "equity": mtm, "cash": cash, "open_positions": len(open_positions)})

        # 2) Pyramiding（UNKNOWN 禁止加仓；RISK_OFF 仅允许高浮盈 + 强趋势确认 + 更严仓位/批数上限）
        if ENABLE_PYRAMIDING and allow_pyramids:
            for pos in open_positions:
                if pos.get("pending_exit_reason") is not None:
                    continue
                if pos["tranches_bought"] >= (1 + PYRAMID_MAX_ADDS):
                    continue
                symbol = pos["ticker"]
                if yr_active and symbol not in yr_active:
                    continue
                x = data[symbol]
                if date not in x.index:
                    continue
                prev_dates = x.index[x.index < date]
                if len(prev_dates) == 0:
                    continue

                bar = x.loc[date]
                prev_row = x.loc[prev_dates[-1]]
                sig = signal_map.get((symbol, prev_dates[-1]))
                avg_entry = pos["cost_basis_usd"] / max(pos["shares"], 1)
                entry_raw = float(bar["open"])
                if not np.isfinite(entry_raw) or entry_raw <= 0:
                    continue

                if is_risk_off:
                    if not ENABLE_RISK_OFF_PYRAMID:
                        continue
                    if pos["tranches_bought"] >= RISK_OFF_MAX_TRANCHES:
                        continue
                    if RISK_OFF_REQUIRE_TREND_FOR_PYRAMID and not is_stock_trend_confirmed(prev_row):
                        continue
                    pnl_pct = (entry_raw / avg_entry - 1.0) * 100.0 if avg_entry > 0 else -999.0
                    if pnl_pct < RISK_OFF_PYRAMID_MIN_PNL_PCT:
                        continue
                    sig_name = sig["signal"] if sig is not None else "TREND_CONFIRMED"
                    atr = float(sig["atr"]) if sig is not None else float(prev_row["atr"])
                    max_sym_pct = RISK_OFF_MAX_SYMBOL_BUDGET_PCT
                    step_pct = RISK_OFF_PYRAMID_STEP_BUDGET_PCT
                    stop_mult = RISK_OFF_STOP_ATR
                else:
                    if sig is None or not bool(sig["strong_signal"]):
                        continue
                    sig_name = sig["signal"]
                    atr = float(sig["atr"])
                    max_sym_pct = MAX_SYMBOL_BUDGET_PCT
                    step_pct = PYRAMID_STEP_BUDGET_PCT
                    stop_mult = STOP_ATR

                if (pos["days"] - pos["last_add_day"]) < PYRAMID_MIN_DAYS_GAP:
                    continue

                needs_profit_check = (sig_name != "GAP_UP_PULLBACK") or PYRAMID_REQUIRE_PROFIT_FOR_GUP
                if (not is_risk_off) and needs_profit_check and (
                    entry_raw < avg_entry + PYRAMID_MIN_PROFIT_ATR * pos["atr_signal"]
                ):
                    continue

                remaining_budget = (mtm * max_sym_pct) - pos["budget_used_usd"]
                if remaining_budget <= 0:
                    continue
                add_budget = min(
                    remaining_budget,
                    mtm * step_pct * dd_mult,
                    max(0.0, cash - FEE_PER_SIDE_USD)
                )

                if not np.isfinite(atr) or atr <= 0:
                    continue
                entry = entry_raw * (1 + SLIPPAGE_BPS / 10000.0)
                shares_add = int(add_budget // entry)
                if shares_add <= 0:
                    continue

                notional_add = shares_add * entry
                if notional_add + FEE_PER_SIDE_USD > cash:
                    continue
                cash_delta = -(notional_add + FEE_PER_SIDE_USD)
                cash += cash_delta
                pos["shares"] += shares_add
                pos["cost_basis_usd"] += notional_add
                pos["total_bought_usd"] += notional_add
                pos["budget_used_usd"] += notional_add
                pos["entry_fees_usd"] += FEE_PER_SIDE_USD
                pos["tranches_bought"] += 1
                pos["last_add_day"] = pos["days"]
                pos["atr_signal"] = atr
                pos["max_budget_pct_used"] = max(pos["max_budget_pct_used"], pos["budget_used_usd"] / max(mtm, 1.0))

                if RECALC_STOP_ON_PYRAMID:
                    recalc_stop = (pos["cost_basis_usd"] / pos["shares"]) - stop_mult * atr
                    if recalc_stop > pos["stop"]:
                        pos["stop"] = recalc_stop

                fills.append({
                    "position_id": pos["position_id"], "ticker": symbol, "signal": sig_name,
                    "action": "PYRAMID", "exit_reason": "", "date": date, "regime": day_regime,
                    "gap_pct": float(bar["gap_pct"]) if pd.notna(bar["gap_pct"]) else 0.0,
                    "shares": int(shares_add), "price": float(entry), "avg_entry": float(pos["cost_basis_usd"] / pos["shares"]),
                    "gross_pnl_usd": 0.0, "fees_usd": float(FEE_PER_SIDE_USD), "net_pnl": float(-FEE_PER_SIDE_USD),
                    "cash_delta_usd": float(cash_delta), "return_pct": 0.0,
                    "signal_date": prev_dates[-1] if sig is not None else None,
                    "execution_date": date,
                    "signal_regime": str(sig["regime"]) if sig is not None else close_regime,
                    "execution_regime": day_regime,
                    "execution_type": "OPEN",
                    "pending_exit": False,
                    "execution_raw_price": float(entry_raw),
                    "execution_price": float(entry),
                    "stop_type": None,
                    "stop_price_at_execution": None,
                    "trailing_active": bool(pos.get("trailing_active", False)),
                    "trailing_activation_date": pos.get("trailing_activation_date"),
                    "trailing_stop_updated_date": pos.get("trailing_stop_updated_date"),
                    "highest_high_since_entry": pos.get("highest_high_since_entry"),
                })

        # 3) New entries（UNKNOWN 禁止建仓；RISK_OFF 硬拦截不建仓）
        if (not allow_new_entries) or (is_risk_off and not ENABLE_RISK_OFF_PROBE):
            continue

        candidates = []
        for symbol, x in data.items():
            if yr_active and symbol not in yr_active:
                continue
            if date not in x.index:
                continue
            prev_dates = x.index[x.index < date]
            if len(prev_dates) == 0:
                continue
            key = (symbol, prev_dates[-1])
            if key not in signal_map or any(p["ticker"] == symbol for p in open_positions):
                continue
            sig = signal_map[key]
            sig_prio = 0 if sig["signal"] == "GAP_UP_PULLBACK" else 1
            candidates.append((sig_prio, -float(sig["adv_usd"]), symbol, x, prev_dates[-1], sig))

        candidates.sort(key=lambda z: (z[0], z[1], z[2]))

        for _, _, symbol, x, signal_date, sig in candidates:
            if (not DISABLE_POSITION_CAPS) and (MAX_OPEN_POSITIONS is not None) and (len(open_positions) >= MAX_OPEN_POSITIONS):
                break
            if cash <= FEE_PER_SIDE_USD:
                break
            bar = x.loc[date]
            entry_raw = float(bar["open"])
            atr = float(sig["atr"])
            if not np.isfinite(entry_raw) or entry_raw <= 0 or not np.isfinite(atr) or atr <= 0:
                continue

            prev_close = float(bar["prev_close"]) if ("prev_close" in bar and pd.notna(bar["prev_close"])) else float(sig["close"])
            allow_entry, gap_mult, entry_gap_pct = evaluate_entry_gap_guard(entry_raw, prev_close)
            if not allow_entry:
                continue

            entry = entry_raw * (1 + SLIPPAGE_BPS / 10000.0)
            base_budget = mtm * STRONG_INITIAL_BUDGET_PCT * float(sig.get("qty_factor", 1.0))
            max_sym_budget = mtm * MAX_SYMBOL_BUDGET_PCT
            stop_mult = float(sig.get("stop_atr", STOP_ATR))

            target_budget = min(
                base_budget * gap_mult * dd_mult,
                max_sym_budget,
                max(0.0, cash - FEE_PER_SIDE_USD)
            )
            shares = int(target_budget // entry)
            if shares <= 0:
                continue

            notional_usd = shares * entry
            if notional_usd + FEE_PER_SIDE_USD > cash:
                continue
            cash_delta = -(notional_usd + FEE_PER_SIDE_USD)
            cash += cash_delta
            pos_seq += 1
            pos_id = f"POS-{pos_seq:05d}"

            prev_row = x.loc[signal_date] if signal_date in x.index else bar
            init_atr = float(prev_row["atr"]) if ("atr" in prev_row and pd.notna(prev_row["atr"]) and float(prev_row["atr"]) > 0) else atr

            new_pos = {
                "position_id": pos_id, "ticker": symbol, "signal": sig["signal"],
                "entry_date": date, "entry_regime": day_regime, "shares": shares,
                "entry_price": float(entry), "initial_atr": float(init_atr),
                "highest_high_since_entry": float(entry),
                "trailing_active": False, "trailing_stop": None, "stop_type": "INITIAL",
                "trailing_activation_date": None, "trailing_stop_updated_date": None,
                "stop_exit_types": [],
                "cost_basis_usd": notional_usd, "total_bought_usd": notional_usd,
                "budget_used_usd": notional_usd, "max_budget_pct_used": notional_usd / max(mtm, 1.0),
                "entry_fees_usd": FEE_PER_SIDE_USD, "realized_gross_pnl": 0.0,
                "realized_fees_usd": 0.0, "realized_net_pnl": 0.0, "exit_reasons": [],
                "stop": entry - stop_mult * atr, "atr_signal": atr,
                "days": 0, "last_add_day": 0, "tranches_bought": 1,
                "pending_exit_reason": None,
                "pending_exit_signal_date": None,
                "pending_exit_signal_regime": None,
            }
            open_positions.append(new_pos)
            # Position entered at today's open; update trailing stop at today's close for T+1
            update_trailing_stop(new_pos, bar, date)

            fills.append({
                "position_id": pos_id, "ticker": symbol, "signal": sig["signal"],
                "action": "ENTRY", "exit_reason": "", "date": date, "regime": day_regime,
                "gap_pct": float(entry_gap_pct),
                "shares": int(shares), "price": float(entry), "avg_entry": float(entry),
                "gross_pnl_usd": 0.0, "fees_usd": float(FEE_PER_SIDE_USD), "net_pnl": float(-FEE_PER_SIDE_USD),
                "cash_delta_usd": float(cash_delta), "return_pct": 0.0,
                "signal_date": signal_date,
                "execution_date": date,
                "signal_regime": str(sig["regime"]),
                "execution_regime": day_regime,
                "execution_type": "OPEN",
                "pending_exit": False,
                "execution_raw_price": float(entry_raw),
                "execution_price": float(entry),
                "stop_type": None,
                "stop_price_at_execution": None,
                "trailing_active": bool(new_pos.get("trailing_active", False)),
                "trailing_activation_date": new_pos.get("trailing_activation_date"),
                "trailing_stop_updated_date": new_pos.get("trailing_stop_updated_date"),
                "highest_high_since_entry": new_pos.get("highest_high_since_entry"),
            })

    for pos in open_positions:
        x = data[pos["ticker"]]
        available = x.loc[x.index < end_ts]
        if available.empty:
            continue
        last_date = available.index[-1]
        last_bar = available.iloc[-1]
        gap_pct = float(last_bar["gap_pct"]) if pd.notna(last_bar["gap_pct"]) else 0.0
        sh_liq = pos["shares"]
        liq_regime = get_regime_at_close(regime, last_date)
        close_position_tranche(
            pos, sh_liq, float(last_bar["close"]), last_date,
            liq_regime, gap_pct, "END_OF_TEST", "EXIT",
            execution_type="CLOSE", pending_exit=False,
            stop_type=None, stop_price_at_execution=None
        )
        finalize_cycle(pos, last_date, liq_regime, gap_pct)
        eot_rows.append({
            "position_id": pos["position_id"], "ticker": pos["ticker"],
            "liquidation_date": last_date, "shares": sh_liq,
            "close_raw": float(last_bar["close"]),
            "net_pnl": pos["realized_net_pnl"]
        })

    fills_df = pd.DataFrame(fills)
    trades_df = pd.DataFrame(cycle_trades)
    equity_df = pd.DataFrame(equity_rows)
    if not equity_df.empty:
        equity_df.iloc[-1, equity_df.columns.get_loc("cash")] = cash
        equity_df.iloc[-1, equity_df.columns.get_loc("equity")] = cash
        equity_df.iloc[-1, equity_df.columns.get_loc("open_positions")] = 0

    # V11.0 时间顺序与 Trailing Stop 审计断言
    if not fills_df.empty:
        sell_fills = fills_df[(fills_df["action"] == "EXIT") & (fills_df["exit_reason"] == "SELL_SIGNAL")]
        for _, row in sell_fills.iterrows():
            assert pd.notna(row["signal_date"]) and row["execution_date"] > row["signal_date"], (
                f"Timing audit failed for {row['ticker']}: exec={row['execution_date']} <= sig={row['signal_date']}"
            )

        trailing_fills = fills_df[
            (fills_df["exit_reason"] == "STOP") & (fills_df["stop_type"] == "TRAILING")
        ]
        if not trailing_fills.empty:
            assert trailing_fills["trailing_active"].all(), "Trailing stop executed while trailing_active is False"
            assert trailing_fills["trailing_activation_date"].notna().all(), "Missing trailing_activation_date"
            assert (trailing_fills["execution_date"] > trailing_fills["trailing_activation_date"]).all(), (
                "Trailing stop executed on or before trailing_activation_date"
            )
            assert trailing_fills["trailing_stop_updated_date"].notna().all(), "Missing trailing_stop_updated_date"
            assert (trailing_fills["execution_date"] > trailing_fills["trailing_stop_updated_date"]).all(), (
                "Trailing stop executed on or before trailing_stop_updated_date"
            )
            for _, row in trailing_fills.iterrows():
                assert row["execution_raw_price"] <= (float(row["stop_price_at_execution"]) + 1e-8), (
                    f"Trailing stop raw price exceeded stop_price_at_execution for {row['ticker']}"
                )

        stop_fills = fills_df[(fills_df["action"] == "EXIT") & (fills_df["exit_reason"] == "STOP")]
        if not stop_fills.empty:
            assert stop_fills["stop_price_at_execution"].notna().all(), "Missing stop_price_at_execution"
            assert (stop_fills["stop_price_at_execution"] > 0).all(), "Non-positive stop_price_at_execution"
            assert stop_fills["execution_raw_price"].notna().all(), "Missing execution_raw_price"

        sell_signal_fills = fills_df[fills_df["exit_reason"] == "SELL_SIGNAL"]
        assert not (sell_signal_fills["stop_type"] == "TRAILING").any(), (
            "SELL_SIGNAL fill wrongly tagged as TRAILING stop"
        )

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
        "event_cash_recon_diff": 0.0,
        "event_pnl_recon_diff": 0.0,
        "position_pnl_recon_diff": 0.0,
        "portfolio_cash_recon_diff": float(portfolio_cash_diff),
        "reconciled": bool(portfolio_cash_diff < RECON_TOL),
    }
    return signals, fills_df, trades_df, equity_df, pd.DataFrame(eot_rows), recon

def summarize_stop_types(trades_df, fills_df=None):
    """Compare INITIAL vs TRAILING stop trades: count, avg win, avg loss, avg days, net PnL."""
    if trades_df is None or trades_df.empty:
        return pd.DataFrame(columns=["stop_type", "trades", "avg_win_usd", "avg_loss_usd", "avg_days", "net_pnl_usd"])
    stop_trades = trades_df[trades_df["exit_reason"] == "STOP"].copy()
    if stop_trades.empty:
        return pd.DataFrame(columns=["stop_type", "trades", "avg_win_usd", "avg_loss_usd", "avg_days", "net_pnl_usd"])
    rows = []
    for st in ("INITIAL", "TRAILING"):
        g = stop_trades[stop_trades["stop_type"] == st]
        wins = g.loc[g["net_pnl"] > 0, "net_pnl"]
        losses = g.loc[g["net_pnl"] <= 0, "net_pnl"]
        rows.append({
            "stop_type": st,
            "trades": int(len(g)),
            "avg_win_usd": float(wins.mean()) if len(wins) else np.nan,
            "avg_loss_usd": float(losses.mean()) if len(losses) else np.nan,
            "avg_days": float(g["days"].mean()) if len(g) else np.nan,
            "net_pnl_usd": float(g["net_pnl"].sum()) if len(g) else 0.0,
        })
    return pd.DataFrame(rows)

def summarize_trades(group, min_notional=MIN_TRADE_NOTIONAL_FOR_STATS):
    if min_notional is not None and "total_bought_usd" in group.columns:
        filtered = group[group["total_bought_usd"] >= float(min_notional)]
        if not filtered.empty:
            group = filtered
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
            raise ValueError(f"Invalid qty for {sym}: {qty!r}")
        cost_raw = v["cost"]
        if isinstance(cost_raw, bool) or not isinstance(cost_raw, (int, float)) or not np.isfinite(float(cost_raw)) or float(cost_raw) <= 0:
            raise ValueError(f"Invalid cost for {sym}: {cost_raw!r}")
        tranches = v["tranches_bought"]
        if not _is_strict_int(tranches) or tranches < 1 or tranches > (1 + PYRAMID_MAX_ADDS):
            raise ValueError(f"Invalid tranches_bought for {sym}: {tranches!r}")

        entry_val = v.get("entry_date")
        last_add_val = v.get("last_add_date")
        atr_val = float(v["entry_atr"]) if v.get("entry_atr") is not None else None
        stop_val = float(v["stop"]) if v.get("stop") is not None else None
        history_status = "COMPLETE" if (entry_val is not None and last_add_val is not None) else "SKIP_DATE_MODE"
        cleaned[sym] = {
            "qty": int(qty), "cost": float(cost_raw),
            "entry_date": entry_val, "entry_atr": atr_val, "stop": stop_val,
            "tranches_bought": int(tranches),
            "last_add_date": last_add_val,
            "history_status": history_status,
        }
    return cleaned