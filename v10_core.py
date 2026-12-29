from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# ==============================================================================
# 1. 策略与门禁常量（保持回测/日报口径一致，不改动技术指标阈值）
# ==============================================================================
ENABLE_GAP_UP_PULLBACK = True
STRICT_UPTREND_ONLY = False
ENABLE_PYRAMIDING = True

PYRAMID_MAX_ADDS = 2          # 加上首仓共最多 3 批 (tranches_bought < 1 + PYRAMID_MAX_ADDS)
PYRAMID_MIN_DAYS_GAP = 5       # 仅回测引擎保留兼容
PYRAMID_STEP_BUDGET_PCT = 0.05 # 仅回测引擎保留兼容
MAX_SYMBOL_BUDGET_PCT = 0.25   # 仅回测引擎保留兼容
MAX_OPEN_POSITIONS = 10

MIN_ADV_USD = 5_000_000.0
BREAKOUT_MIN_ADV_USD = 10_000_000.0
MAX_ATR_PCT_NON_DEFENSIVE = 6.5

SLIPPAGE_BPS = 10.0
FEE_PER_SIDE_USD = 1.5

MAX_SIGNAL_UNIVERSE_SIZE = 1500
RUSSELL2000_TOP_N_LIQUID = 100

SIGNAL_EXCLUDED_FROM_POOL = {"SPY", "QQQ", "VOO", "DIA"}
DEFENSIVE = {"UNH", "HRL", "MCD", "PG", "JNJ", "KO", "PEP", "WMT"}

REQUIRED_INDICATOR_COLS = [
    "close",
    "high20",
    "ma50",
    "ma200",
    "atr",
    "atr_pct",
    "rsi",
    "adx",
    "pdi",
    "mdi",
    "rvol",
    "close_pos",
]

CUSTOM_TICKERS = """
UNH,GOOG,MCD,COHR,ASTH,POET,MIRM,HRL,NVO,IREN,FN,VSH,
RKLB,AEHR,MRNA,OKLO,CRDO
"""

SP400_STATIC_FALLBACK = """
AA,AAL,AAON,ACI,ACM,ADC,AEIS,AFG,AGCO,AHR,AIT,ALGM,ALK,ALLY,ALSN,
AM,AMG,AMH,AMKR,AN,ANF,APG,APPF,AR,ARMK,ARW,ARWR,ATI,ATR,AVAV,
AVNT,AVT,AVTR,AXTA,AYI,BAH,BBWI,BC,BCO,BDC,BURL,CACI,CASY,CDE,
CLH,CNH,COKE,CRBG,CRS,CSL,CW,DOCN,DOCU,DT,DY,EQH,EWBC,EXEL,FTI,
GKOS,H,HL,IESC,ITT,JAZZ,JHX,JLL,LAMR,LECO,LSCC,MANH,MEDP,MTSI,
MTZ,NBIX,NLY,NTNX,NVT,OHI,PAG,PATH,PFGC,PINS,PR,RBA,RBC,RGA,
RGLD,RNR,ROKU,RS,SANM,SIRI,SITM,SN,SNX,SPXC,SSNC,STRL,SUI,THC,
TLN,TOST,TRU,TTMI,ULS,USFD,UTHR,VIAV,WCC,WMG,WPC,WWD,XPO
"""


# ==============================================================================
# 2. 外部股票池配置加载（根目录 v10_universe.json）
# ==============================================================================
def normalize_symbol(sym: Any) -> str:
    s = str(sym or "").strip().upper()
    s = s.replace(".", "-") if s.endswith(".B") or s.endswith(".A") else s
    return s


def _find_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "v10_universe.json").exists() or (candidate / ".git").exists():
            return candidate
    return here


def load_universe_config() -> dict[str, list[str]]:
    default_cfg: dict[str, list[str]] = {
        "excluded_from_pool": sorted(normalize_symbol(x) for x in SIGNAL_EXCLUDED_FROM_POOL),
        "custom_tickers": [
            normalize_symbol(x)
            for x in CUSTOM_TICKERS.replace("\n", ",").split(",")
            if x.strip()
        ],
        "sp400_fallback": [
            normalize_symbol(x)
            for x in SP400_STATIC_FALLBACK.replace("\n", ",").split(",")
            if x.strip()
        ],
        "russell2000_candidates": [],
        "russell2000_top100_override": [],
    }

    cfg_path = _find_repo_root() / "v10_universe.json"
    if not cfg_path.exists():
        return default_cfg

    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return default_cfg

    merged = {k: list(v) for k, v in default_cfg.items()}
    for key in default_cfg:
        val = raw.get(key)
        if isinstance(val, list):
            merged[key] = list(
                dict.fromkeys(normalize_symbol(x) for x in val if str(x).strip())
            )
    return merged


# ==============================================================================
# 3. 网络抓取与指数成分股获取
# ==============================================================================
def _http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _extract_constituent_table_tickers(html: str, header_candidates: Iterable[str]) -> list[str]:
    try:
        tables = pd.read_html(html)
    except Exception:
        tables = []

    norm_headers = {h.lower() for h in header_candidates}
    for tbl in tables:
        cols = [str(c).strip().lower() for c in tbl.columns]
        matched_col = None
        for idx, c in enumerate(cols):
            if c in norm_headers or any(h in c for h in norm_headers):
                matched_col = tbl.columns[idx]
                break
        if matched_col is not None:
            syms = [
                normalize_symbol(re.sub(r"\[.*?\]", "", str(v)))
                for v in tbl[matched_col].dropna().tolist()
            ]
            syms = [s for s in syms if re.fullmatch(r"[A-Z0-9\-]{1,8}", s)]
            if syms:
                return list(dict.fromkeys(syms))
    return []


def fetch_sp500_tickers() -> tuple[list[str], str]:
    try:
        html = _http_get_text("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        syms = _extract_constituent_table_tickers(html, ["symbol", "ticker"])
        if len(syms) >= 450:
            return syms, "wikipedia"
    except Exception:
        pass
    return [], "unavailable"


def fetch_sp400_tickers(cfg: dict[str, list[str]] | None = None) -> tuple[list[str], str]:
    cfg = cfg or load_universe_config()
    try:
        html = _http_get_text("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies")
        syms = _extract_constituent_table_tickers(html, ["symbol", "ticker"])
        if 350 <= len(syms) <= 450:
            return syms, "wikipedia"
    except Exception:
        pass
    fallback = cfg.get("sp400_fallback") or []
    return fallback, "fallback:v10_universe.json"


def fetch_dow_tickers() -> tuple[list[str], str]:
    try:
        html = _http_get_text("https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average")
        syms = _extract_constituent_table_tickers(html, ["symbol", "ticker"])
        if 25 <= len(syms) <= 35:
            return syms, "wikipedia"
    except Exception:
        pass
    fallback = [
        "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
        "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK",
        "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V", "VZ", "WMT",
    ]
    return fallback, "fallback:static"


def fetch_nasdaq100_tickers() -> tuple[list[str], str]:
    try:
        html = _http_get_text("https://en.wikipedia.org/wiki/Nasdaq-100")
        syms = _extract_constituent_table_tickers(html, ["ticker", "symbol"])
        if len(syms) >= 90:
            return syms, "wikipedia"
    except Exception:
        pass
    return [], "unavailable"


def fetch_history(
    symbol: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    retries: int = 2,
    sleep_sec: float = 0.25,
) -> pd.DataFrame:
    import yfinance as yf

    sym = normalize_symbol(symbol)
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            df = yf.download(
                sym,
                start=pd.Timestamp(start_ts).strftime("%Y-%m-%d"),
                end=pd.Timestamp(end_ts).strftime("%Y-%m-%d"),
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.rename(columns=str.capitalize)
                req = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
                if len(req) == 5:
                    df = df[req].dropna(subset=["Close"]).copy()
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    return df.sort_index()
        except Exception as err:
            last_err = err
        if attempt < retries:
            time.sleep(sleep_sec * (attempt + 1))
    if last_err:
        raise last_err
    return pd.DataFrame()


def fetch_russell2000_top_liquid_tickers(
    out_dir: str | Path | None = None,
    top_n: int = RUSSELL2000_TOP_N_LIQUID,
    lookback_days: int = 45,
    cfg: dict[str, list[str]] | None = None,
    excluded: set[str] | None = None,
) -> tuple[list[str], str]:
    cfg = cfg or load_universe_config()
    excluded = excluded if excluded is not None else set(cfg["excluded_from_pool"])
    repo_root = _find_repo_root()

    # 1. 显式覆盖列表优先
    override = [s for s in cfg.get("russell2000_top100_override", []) if s not in excluded]
    if override:
        return override[:top_n], "override:v10_universe.json"

    # 2. 本地缓存 CSV 优先（输出目录或仓库根目录）
    cache_candidates = []
    if out_dir is not None:
        cache_candidates.append(Path(out_dir) / "russell2000_top100_liquid.csv")
    cache_candidates.append(repo_root / "russell2000_top100_liquid.csv")

    for cpath in cache_candidates:
        if cpath.exists():
            try:
                cdf = pd.read_csv(cpath)
                col = "ticker" if "ticker" in cdf.columns else cdf.columns[0]
                syms = [
                    normalize_symbol(x)
                    for x in cdf[col].dropna().tolist()
                    if str(x).strip()
                ]
                syms = [s for s in dict.fromkeys(syms) if s not in excluded]
                if syms:
                    return syms[:top_n], f"cache:{cpath.name}"
            except Exception:
                pass

    # 3. 候选池按近 20 日 ADV20 排序取前 N
    candidates = [
        s for s in cfg.get("russell2000_candidates", []) if s not in excluded
    ]
    if not candidates:
        cand_file = repo_root / "russell2000_candidates.txt"
        if cand_file.exists():
            candidates = [
                normalize_symbol(x)
                for x in cand_file.read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            candidates = [s for s in dict.fromkeys(candidates) if s not in excluded]

    if not candidates:
        return [], "missing_source"

    end_ts = pd.Timestamp.utcnow().tz_localize(None).normalize() + pd.Timedelta(days=1)
    start_ts = end_ts - pd.Timedelta(days=lookback_days)
    scored: list[tuple[str, float]] = []

    for sym in candidates:
        try:
            hist = fetch_history(sym, start_ts, end_ts, retries=1, sleep_sec=0.1)
            if len(hist) >= 20:
                adv20 = float((hist["Close"] * hist["Volume"]).tail(20).mean())
                if math.isfinite(adv20) and adv20 > 0:
                    scored.append((sym, adv20))
        except Exception:
            continue

    scored.sort(key=lambda item: item[1], reverse=True)
    top_rows = scored[:top_n]
    top_syms = [sym for sym, _ in top_rows]

    if out_dir is not None and top_rows:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(top_rows, columns=["ticker", "adv20_usd"]).to_csv(
            out_path / "russell2000_top100_liquid.csv", index=False
        )

    return top_syms, f"adv20_ranked:{len(top_syms)}"


def build_universe(
    out_dir: str | Path | None = None,
    extra_holdings: Iterable[str] | None = None,
    require_dow: bool = True,
    require_ndx: bool = True,
) -> tuple[list[str], list[str], dict[str, str]]:
    cfg = load_universe_config()
    excluded = set(cfg.get("excluded_from_pool") or SIGNAL_EXCLUDED_FROM_POOL)
    custom = [s for s in cfg.get("custom_tickers", []) if s not in excluded]

    sp500, sp_src = fetch_sp500_tickers()
    sp400, sp400_src = fetch_sp400_tickers(cfg)
    dow30, dow_src = fetch_dow_tickers()
    ndx100, ndx_src = fetch_nasdaq100_tickers()
    r2k_top100, r2k_src = fetch_russell2000_top_liquid_tickers(
        out_dir=out_dir,
        top_n=RUSSELL2000_TOP_N_LIQUID,
        cfg=cfg,
        excluded=excluded,
    )

    if require_dow and len(dow30) < 25:
        raise RuntimeError(f"Dow 30 fetch failed ({len(dow30)}, {dow_src})")
    if require_ndx and len(ndx100) < 80:
        raise RuntimeError(f"Nasdaq-100 fetch failed ({len(ndx100)}, {ndx_src})")

    signal_universe = list(
        dict.fromkeys(custom + sp500 + sp400 + dow30 + ndx100 + r2k_top100)
    )
    signal_universe = [s for s in signal_universe if s not in excluded]

    if len(signal_universe) > MAX_SIGNAL_UNIVERSE_SIZE:
        raise AssertionError(
            f"Universe unexpectedly large: {len(signal_universe)} > {MAX_SIGNAL_UNIVERSE_SIZE}"
        )

    holdings_syms = [normalize_symbol(x) for x in (extra_holdings or []) if str(x).strip()]
    monitor_universe = list(dict.fromkeys(signal_universe + holdings_syms))

    sources = {
        "sp500_source": sp_src,
        "sp400_source": sp400_src,
        "dow30_source": dow_src,
        "ndx100_source": ndx_src,
        "r2k_top100_source": r2k_src,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        sp_set = set(sp500)
        sp400_set = set(sp400)
        dow_set = set(dow30)
        ndx_set = set(ndx100)
        r2k_set = set(r2k_top100)
        custom_set = set(custom)
        sig_set = set(signal_universe)
        hold_set = set(holdings_syms)

        pd.DataFrame(
            {
                "ticker": monitor_universe,
                "in_signal_universe": [s in sig_set for s in monitor_universe],
                "in_holdings": [s in hold_set for s in monitor_universe],
                "in_custom_pool": [s in custom_set for s in monitor_universe],
                "in_sp500": [s in sp_set for s in monitor_universe],
                "in_sp400": [s in sp400_set for s in monitor_universe],
                "in_dow30": [s in dow_set for s in monitor_universe],
                "in_nasdaq100": [s in ndx_set for s in monitor_universe],
                "in_russell2000_top100": [s in r2k_set for s in monitor_universe],
            }
        ).to_csv(out_path / "universe_tickers.csv", index=False)

        pd.DataFrame(
            [
                {
                    "custom_count": len(custom_set),
                    "sp500_count": len(sp_set),
                    "sp500_source": sp_src,
                    "sp400_count": len(sp400_set),
                    "sp400_source": sp400_src,
                    "dow30_count": len(dow_set),
                    "dow30_source": dow_src,
                    "ndx100_count": len(ndx_set),
                    "ndx100_source": ndx_src,
                    "r2k_top100_count": len(r2k_set),
                    "r2k_top100_source": r2k_src,
                    "signal_universe_total": len(signal_universe),
                    "monitor_universe_total": len(monitor_universe),
                }
            ]
        ).to_csv(out_path / "universe_sources.csv", index=False)

    return signal_universe, monitor_universe, sources


# ==============================================================================
# 4. 指标计算、市场状态与信号分类
# ==============================================================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    close = out["Close"].astype(float)
    open_px = out["Open"].astype(float)
    vol = out["Volume"].astype(float)

    out["ma50"] = close.rolling(50).mean()
    out["ma200"] = close.rolling(200).mean()
    out["ma50_up"] = out["ma50"] > out["ma50"].shift(5)
    out["high20"] = high.rolling(20).max().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["atr_pct"] = (out["atr"] / close.replace(0, np.nan)) * 100.0

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = out["atr"].replace(0, np.nan)
    pdi = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    mdi = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0)
    out["pdi"] = pdi
    out["mdi"] = mdi
    out["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    out["adx_up"] = out["adx"] > out["adx"].shift(3)

    vol20 = vol.rolling(20).mean().replace(0, np.nan)
    out["rvol"] = vol / vol20
    out["adv20"] = (close * vol).rolling(20).mean()

    rng = (high - low).replace(0, np.nan)
    out["close_pos"] = ((close - low) / rng).clip(0.0, 1.0)

    gap_pct = (open_px - prev_close) / prev_close.replace(0, np.nan)
    day_ret = (close - prev_close) / prev_close.replace(0, np.nan)
    gap_event = (
        (gap_pct >= 0.04) | (day_ret >= 0.06)
    ) & (out["rvol"] >= 2.0) & (close >= open_px)
    recent_gap_event = gap_event.rolling(2).max().fillna(0).astype(bool)
    out["gap_up_pullback"] = (
        recent_gap_event
        & (close >= out["ma50"])
        & (out["close_pos"] >= 0.50)
    )
    return out


def compute_regime_series(spy_df: pd.DataFrame, vix_df: pd.DataFrame | None = None) -> pd.DataFrame:
    close = spy_df["Close"].astype(float)
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    regime = pd.Series("MIXED", index=spy_df.index, dtype=object)
    regime[(close > ma50) & (ma50 > ma200)] = "UPTREND"
    regime[(close < ma200) | ((close < ma50) & (ma50 < ma200))] = "RISK_OFF"

    out = pd.DataFrame({"regime_state": regime, "spy_close": close, "spy_ma50": ma50, "spy_ma200": ma200})
    if vix_df is not None and not vix_df.empty:
        vix_close = vix_df["Close"].astype(float).reindex(out.index).ffill()
        out["vix"] = vix_close
        out.loc[out["vix"] >= 35.0, "regime_state"] = "RISK_OFF"
    else:
        out["vix"] = np.nan
    return out


def classify_buy_signal(
    symbol: str,
    row: pd.Series,
    regime_state: str,
    vix: float | None = None,
    excluded: set[str] | None = None,
) -> dict[str, Any] | None:
    sym = normalize_symbol(symbol)
    excl = excluded if excluded is not None else SIGNAL_EXCLUDED_FROM_POOL
    if sym in excl:
        return None
    if regime_state == "RISK_OFF":
        return None
    if STRICT_UPTREND_ONLY and regime_state != "UPTREND":
        return None
    if vix is not None and math.isfinite(vix) and vix >= 30.0:
        return None

    for col in REQUIRED_INDICATOR_COLS:
        val = row.get(col, np.nan)
        if val is None or pd.isna(val) or not math.isfinite(float(val)):
            return None

    adv20 = float(row.get("adv20", np.nan))
    if not math.isfinite(adv20) or adv20 < MIN_ADV_USD:
        return None

    close = float(row["close"])
    high20 = float(row["high20"])
    ma50 = float(row["ma50"])
    ma200 = float(row["ma200"])
    atr = float(row["atr"])
    atr_pct = float(row["atr_pct"])
    rsi = float(row["rsi"])
    adx = float(row["adx"])
    pdi = float(row["pdi"])
    mdi = float(row["mdi"])
    rvol = float(row["rvol"])
    close_pos = float(row["close_pos"])
    ma50_up = bool(row.get("ma50_up", False))
    adx_up = bool(row.get("adx_up", False))
    gap_up_pullback = bool(row.get("gap_up_pullback", False))

    # 路径 1: GAP_UP_PULLBACK
    if ENABLE_GAP_UP_PULLBACK and gap_up_pullback:
        return {
            "signal": "GAP_UP_PULLBACK",
            "strong_signal": bool(rvol >= 2.0 and close >= ma50),
            "close": close,
            "atr": atr,
            "atr_pct": atr_pct,
            "rsi": rsi,
            "adx": adx,
            "rvol": rvol,
            "close_pos": close_pos,
            "regime": regime_state,
            "adv_usd": adv20,
        }

    # 路径 2: BREAKOUT WATCH
    if sym not in DEFENSIVE and atr_pct > MAX_ATR_PCT_NON_DEFENSIVE:
        return None
    if adv20 < BREAKOUT_MIN_ADV_USD:
        return None
    if (
        close > ma50
        and close > high20
        and ma50_up
        and close >= ma200
        and pdi > mdi
        and rvol >= 1.5
        and 25.0 <= adx <= 45.0
        and adx_up
        and rsi <= 68.0
        and close_pos >= 0.70
    ):
        return {
            "signal": "BREAKOUT WATCH",
            "strong_signal": bool(rvol >= 2.0 and rsi <= 65.0),
            "close": close,
            "atr": atr,
            "atr_pct": atr_pct,
            "rsi": rsi,
            "adx": adx,
            "rvol": rvol,
            "close_pos": close_pos,
            "regime": regime_state,
            "adv_usd": adv20,
        }

    return None


# ==============================================================================
# 5. 加仓与日常决策（已按你此前要求移除资金/日期/间隔硬拦截）
# ==============================================================================
def evaluate_pyramid_add(
    pos: dict[str, Any],
    sig: dict[str, Any] | None,
    day_regime: str,
    bar_open: float | None = None,
) -> dict[str, Any]:
    if not ENABLE_PYRAMIDING:
        return {"status": "BLOCKED", "reason": "PYRAMIDING_DISABLED"}
    if day_regime == "RISK_OFF":
        return {"status": "BLOCKED", "reason": "REGIME_RISK_OFF"}

    tranches = int(pos.get("tranches_bought", 1))
    if tranches >= 1 + PYRAMID_MAX_ADDS:
        return {"status": "BLOCKED", "reason": "MAX_TRANCHES_REACHED"}

    if not sig or not sig.get("signal"):
        return {"status": "NONE", "reason": "NO_BUY_SIGNAL"}

    signal_name = str(sig["signal"])
    if signal_name == "GAP_UP_PULLBACK":
        return {"status": "ELIGIBLE", "reason": "GAP_UP_PULLBACK_SIGNAL"}

    avg_entry = pos.get("avg_entry")
    if avg_entry is None and pos.get("shares") and pos.get("cost_basis_usd"):
        avg_entry = float(pos["cost_basis_usd"]) / float(pos["shares"])

    atr_ref = pos.get("entry_atr") or pos.get("atr_signal") or sig.get("atr")
    ref_price = bar_open if (bar_open is not None and math.isfinite(float(bar_open))) else sig.get("close")

    if (
        avg_entry is None
        or atr_ref is None
        or ref_price is None
        or not math.isfinite(float(avg_entry))
        or not math.isfinite(float(atr_ref))
        or not math.isfinite(float(ref_price))
        or float(atr_ref) <= 0
    ):
        return {"status": "CONDITIONAL_DATA_MISSING", "reason": "MISSING_COST_OR_ATR"}

    threshold = float(avg_entry) + 1.5 * float(atr_ref)
    if float(ref_price) >= threshold:
        return {"status": "ELIGIBLE", "reason": "ATR_GAIN_THRESHOLD_MET", "threshold": threshold}
    return {"status": "BLOCKED", "reason": "BELOW_1_5_ATR_THRESHOLD", "threshold": threshold}


def evaluate_daily_decision(
    symbol: str,
    row: pd.Series,
    regime_state: str,
    vix: float | None = None,
    position: dict[str, Any] | None = None,
    can_signal: bool = True,
    bar_open: float | None = None,
) -> dict[str, Any]:
    close = float(row.get("close", np.nan))
    ma50 = float(row.get("ma50", np.nan))
    ma50_up = bool(row.get("ma50_up", False))

    if position:
        stop_px = position.get("stop")
        low_px = float(row.get("low", close))
        if stop_px is not None and math.isfinite(float(stop_px)) and low_px <= float(stop_px):
            return {"action": "EXIT_STOP", "symbol": normalize_symbol(symbol), "price": close}
        if math.isfinite(ma50) and close < ma50 and not ma50_up:
            return {"action": "EXIT_SELL_SIGNAL", "symbol": normalize_symbol(symbol), "price": close}

        sig = classify_buy_signal(symbol, row, regime_state, vix=vix) if can_signal else None
        pyr = evaluate_pyramid_add(position, sig, regime_state, bar_open=bar_open)
        return {
            "action": "HOLD_PYRAMID_CHECK",
            "symbol": normalize_symbol(symbol),
            "signal": sig,
            "pyramid": pyr,
        }

    sig = classify_buy_signal(symbol, row, regime_state, vix=vix) if can_signal else None
    if sig:
        return {"action": "NEW_BUY_CANDIDATE", "symbol": normalize_symbol(symbol), "signal": sig}
    return {"action": "NONE", "symbol": normalize_symbol(symbol)}


# ==============================================================================
# 6. 回测引擎（保留历史回测兼容）
# ==============================================================================
@dataclass
class BacktestConfig:
    initial_capital: float = 50_000.0
    stop_atr_mult: float = 2.0


def run_backtest_engine(
    price_data: dict[str, pd.DataFrame],
    regime_df: pd.DataFrame,
    signal_universe: list[str],
    cfg: BacktestConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or BacktestConfig()
    cash = float(cfg.initial_capital)
    positions: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []

    all_dates = sorted(regime_df.index)
    pos_seq = 0

    for dt in all_dates:
        reg_row = regime_df.loc[dt]
        day_regime = str(reg_row.get("regime_state", "MIXED"))
        vix_val = reg_row.get("vix", np.nan)
        vix = float(vix_val) if pd.notna(vix_val) else None

        # 1. 现有持仓退出与加仓检查
        for sym in list(positions.keys()):
            df = price_data.get(sym)
            if df is None or dt not in df.index:
                continue
            row = df.loc[dt]
            pos = positions[sym]
            close = float(row["close"])
            low = float(row["low"])
            ma50 = float(row["ma50"]) if pd.notna(row["ma50"]) else np.nan
            ma50_up = bool(row.get("ma50_up", False))

            exit_reason = None
            if low <= pos["stop"]:
                exit_reason = "STOP"
            elif np.isfinite(ma50) and close < ma50 and not ma50_up:
                exit_reason = "SELL_SIGNAL"

            if exit_reason:
                proceeds = pos["shares"] * close - FEE_PER_SIDE_USD
                gross_pnl = (close - pos["avg_entry"]) * pos["shares"]
                net_pnl = gross_pnl - pos["fees_usd"] - FEE_PER_SIDE_USD
                ret_pct = ((close / pos["avg_entry"]) - 1.0) * 100.0 if pos["avg_entry"] > 0 else 0.0
                cash += proceeds
                fills.append(
                    {
                        "position_id": pos["position_id"],
                        "ticker": sym,
                        "signal": pos["signal"],
                        "action": "EXIT",
                        "exit_reason": exit_reason,
                        "date": dt.strftime("%Y-%m-%d"),
                        "regime": day_regime,
                        "shares": pos["shares"],
                        "price": close,
                        "avg_entry": pos["avg_entry"],
                        "gross_pnl_usd": gross_pnl,
                        "fees_usd": FEE_PER_SIDE_USD,
                        "net_pnl": net_pnl,
                        "return_pct": ret_pct,
                    }
                )
                trades.append(
                    {
                        "position_id": pos["position_id"],
                        "ticker": sym,
                        "signal": pos["signal"],
                        "entry_date": pos["entry_date"],
                        "exit_date": dt.strftime("%Y-%m-%d"),
                        "entry_regime": pos["entry_regime"],
                        "exit_regime": day_regime,
                        "exit_reason": exit_reason,
                        "tranches_bought": pos["tranches_bought"],
                        "pyramided": pos["tranches_bought"] > 1,
                        "total_bought_usd": pos["total_bought_usd"],
                        "fees_usd": pos["fees_usd"] + FEE_PER_SIDE_USD,
                        "net_pnl": net_pnl,
                        "return_pct": ret_pct,
                        "days": max(1, (dt - pd.Timestamp(pos["entry_date"])).days),
                    }
                )
                del positions[sym]
                continue

            # 回测引擎保留间隔与预算兼容门禁
            days_since_last = (dt - pos["last_buy_date"]).days
            if days_since_last >= PYRAMID_MIN_DAYS_GAP:
                sig = classify_buy_signal(sym, row, day_regime, vix=vix)
                pyr = evaluate_pyramid_add(pos, sig, day_regime, bar_open=float(row["Open"]))
                if pyr.get("status") == "ELIGIBLE" and sig and sig.get("strong_signal"):
                    equity_est = cash + sum(p["shares"] * close for p in positions.values())
                    step_budget = min(cash, equity_est * PYRAMID_STEP_BUDGET_PCT)
                    sym_cap = equity_est * MAX_SYMBOL_BUDGET_PCT
                    remaining_cap = max(0.0, sym_cap - pos["shares"] * close)
                    alloc = min(step_budget, remaining_cap)
                    shares_add = int(alloc // close) if close > 0 else 0
                    if shares_add > 0:
                        cost_add = shares_add * close + FEE_PER_SIDE_USD
                        cash -= cost_add
                        new_shares = pos["shares"] + shares_add
                        pos["avg_entry"] = (
                            pos["avg_entry"] * pos["shares"] + shares_add * close
                        ) / new_shares
                        pos["shares"] = new_shares
                        pos["tranches_bought"] += 1
                        pos["total_bought_usd"] += shares_add * close
                        pos["fees_usd"] += FEE_PER_SIDE_USD
                        pos["last_buy_date"] = dt
                        fills.append(
                            {
                                "position_id": pos["position_id"],
                                "ticker": sym,
                                "signal": pos["signal"],
                                "action": "PYRAMID",
                                "exit_reason": "",
                                "date": dt.strftime("%Y-%m-%d"),
                                "regime": day_regime,
                                "shares": shares_add,
                                "price": close,
                                "avg_entry": pos["avg_entry"],
                                "gross_pnl_usd": 0.0,
                                "fees_usd": FEE_PER_SIDE_USD,
                                "net_pnl": -FEE_PER_SIDE_USD,
                                "return_pct": 0.0,
                            }
                        )

        # 2. 新开仓（按 adv_usd 降序）
        open_slots = MAX_OPEN_POSITIONS - len(positions)
        if open_slots > 0 and day_regime != "RISK_OFF":
            candidates: list[tuple[float, str, dict[str, Any], float]] = []
            for sym in signal_universe:
                if sym in positions:
                    continue
                df = price_data.get(sym)
                if df is None or dt not in df.index:
                    continue
                row = df.loc[dt]
                sig = classify_buy_signal(sym, row, day_regime, vix=vix)
                if sig:
                    candidates.append((float(sig.get("adv_usd", 0.0)), sym, sig, float(row["close"])))

            candidates.sort(key=lambda x: x[0], reverse=True)
            for _, sym, sig, close in candidates[:open_slots]:
                equity_est = cash + sum(p["shares"] * close for p in positions.values())
                alloc = min(cash, equity_est * 0.10)
                shares = int(alloc // close) if close > 0 else 0
                if shares <= 0:
                    continue
                cost = shares * close + FEE_PER_SIDE_USD
                cash -= cost
                pos_seq += 1
                pid = f"POS-{pos_seq:05d}"
                atr_val = float(sig["atr"])
                positions[sym] = {
                    "position_id": pid,
                    "ticker": sym,
                    "signal": sig["signal"],
                    "entry_date": dt.strftime("%Y-%m-%d"),
                    "last_buy_date": dt,
                    "entry_regime": day_regime,
                    "shares": shares,
                    "avg_entry": close,
                    "entry_atr": atr_val,
                    "stop": close - cfg.stop_atr_mult * atr_val,
                    "tranches_bought": 1,
                    "total_bought_usd": shares * close,
                    "fees_usd": FEE_PER_SIDE_USD,
                }
                fills.append(
                    {
                        "position_id": pid,
                        "ticker": sym,
                        "signal": sig["signal"],
                        "action": "ENTRY",
                        "exit_reason": "",
                        "date": dt.strftime("%Y-%m-%d"),
                        "regime": day_regime,
                        "shares": shares,
                        "price": close,
                        "avg_entry": close,
                        "gross_pnl_usd": 0.0,
                        "fees_usd": FEE_PER_SIDE_USD,
                        "net_pnl": -FEE_PER_SIDE_USD,
                        "return_pct": 0.0,
                    }
                )

        # 3. 组合净值记录
        mv = 0.0
        for sym, pos in positions.items():
            df = price_data.get(sym)
            if df is not None and dt in df.index:
                mv += pos["shares"] * float(df.loc[dt, "close"])
            else:
                mv += pos["shares"] * pos["avg_entry"]
        equity_rows.append({"date": dt.strftime("%Y-%m-%d"), "cash": cash, "market_value": mv, "equity": cash + mv})

    return {
        "trades": pd.DataFrame(trades),
        "fills": pd.DataFrame(fills),
        "equity_curve": pd.DataFrame(equity_rows),
        "open_positions": positions,
    }