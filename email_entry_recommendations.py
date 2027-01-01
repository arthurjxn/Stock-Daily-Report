import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# ============================================================
# 1. 信号与风控默认参数（可与主策略参数文件对齐）
# ============================================================
STOP_ATR = 2.5
RISK_OFF_STOP_ATR = 2.0
RISK_OFF_VIX_CAP = 30.0
ENABLE_RISK_OFF_PROBE = False  # 仅作为实际 regime 状态记录，邮件纯技术面扫描可绕过
STRICT_UPTREND_ONLY = False

ENABLE_GAP_UP_PULLBACK = True
GAP_UP_MIN_PCT = 10.0
GAP_UP_MIN_RVOL = 2.0

MAX_ATR_PCT_NON_DEFENSIVE = 6.5
MIN_ADV_USD = 5_000_000
BREAKOUT_MIN_ADV_USD = 10_000_000
BREAKOUT_MIN_RVOL = 1.5
BREAKOUT_MIN_ADX = 999.0
BREAKOUT_MIN_CLOSE_POS = 0.70

SIGNAL_EXCLUDED_FROM_POOL = {"SPY", "QQQ", "VOO", "DIA"}
DEFENSIVE = {"JNJ", "UNH", "CVS", "HRL", "MCD", "WMT", "MO", "VPU", "XOM"}

REQUIRED_INDICATOR_COLS = [
    "close", "open", "high", "low", "rsi", "atr", "atr_pct", "adx", "adx_up",
    "pdi", "mdi", "ma20", "ma50", "ma200", "ma20_gt_50",
    "ma50_up", "rvol", "high20", "close_pos", "bull", "adv20"
]

ISO_DATE_FULL_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ============================================================
# 2. 基础工具与指标函数
# ============================================================
def normalize_symbol(sym: str) -> str:
    return str(sym).strip().upper().replace(".", "-")


def _find_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "v10_universe.json").exists() or (candidate / ".git").exists():
            return candidate
    return here


def load_universe_config() -> Dict[str, Any]:
    default_cfg = {
        "excluded_from_pool": sorted(normalize_symbol(x) for x in SIGNAL_EXCLUDED_FROM_POOL),
        "custom_tickers": [],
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
    return {
        "excluded_from_pool": [
            normalize_symbol(x) for x in (raw.get("excluded_from_pool") or default_cfg["excluded_from_pool"])
        ],
        "custom_tickers": [normalize_symbol(x) for x in (raw.get("custom_tickers") or []) if str(x).strip()],
        "yearly_snapshots": raw.get("yearly_snapshots") if isinstance(raw.get("yearly_snapshots"), dict) else {},
    }


def get_active_universe_for_year(cfg: Dict[str, Any], year: int, fallback_symbols: Optional[Iterable[str]] = None):
    excluded = set(cfg.get("excluded_from_pool") or SIGNAL_EXCLUDED_FROM_POOL)
    custom = [s for s in (cfg.get("custom_tickers") or []) if s not in excluded]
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


def wilder(series: pd.Series, n: int = 14) -> pd.Series:
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def indicators(df: pd.DataFrame) -> pd.DataFrame:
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


def make_regime(proxy_df: pd.DataFrame) -> pd.Series:
    x = indicators(proxy_df)
    ma50 = x["ma50"]
    up = (x["close"] > ma50) & (ma50 > ma50.shift(5))
    down = (x["close"] < ma50) & (ma50 < ma50.shift(5))
    state = pd.Series("MIXED", index=x.index)
    state.loc[up] = "UPTREND"
    state.loc[down] = "RISK_OFF"
    return state


def get_regime_at_close(regime: Optional[pd.Series], date: Any) -> str:
    if regime is None or len(regime) == 0:
        return "UNKNOWN"
    s = regime.sort_index()
    prior = s.loc[s.index <= pd.Timestamp(date).normalize()]
    return str(prior.iloc[-1]) if not prior.empty else "UNKNOWN"


def is_row_valid_for_signal(row: pd.Series) -> bool:
    if any(pd.isna(row.get(k)) for k in REQUIRED_INDICATOR_COLS):
        return False
    adv_usd = float(row["adv20"])
    return np.isfinite(adv_usd) and adv_usd >= MIN_ADV_USD


def is_stock_trend_confirmed(row: pd.Series) -> bool:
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


def classify_technical_buy_signal(symbol: str, z: pd.Series) -> Optional[Tuple[str, bool]]:
    """纯技术面买点判定（不看 regime / VIX / 现金 / 持仓数量）。"""
    if symbol in SIGNAL_EXCLUDED_FROM_POOL or not is_row_valid_for_signal(z):
        return None
    price = float(z["close"])
    adv_usd = float(z["adv20"])

    if ENABLE_GAP_UP_PULLBACK and bool(z["gap_up_pullback"]):
        return ("GAP_UP_PULLBACK", True)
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
        return ("BREAKOUT WATCH", True)
    return None


def calculate_initial_stop(entry_price: float, atr: float, stop_mult: float = STOP_ATR) -> float:
    return float(entry_price) - float(stop_mult) * float(atr)


# ============================================================
# 3. 风险提示（remarks）生成
# ============================================================
def build_candidate_remarks(
    symbol: str,
    row: pd.Series,
    regime_actual: str,
    vix_actual: float,
    signal_name: str,
) -> str:
    notes: List[str] = []
    vix_is_high = np.isfinite(vix_actual) and vix_actual >= RISK_OFF_VIX_CAP

    if regime_actual == "RISK_OFF":
        notes.append("高风险：SPY 处于 RISK_OFF（逆大盘开仓，默认硬拦截已绕过）")
    elif regime_actual == "MIXED":
        notes.append("中风险：SPY 处于 MIXED 震荡态，注意假突破")
    elif regime_actual == "UNKNOWN":
        notes.append("风险提示：SPY 状态未知，需人工复核")

    if vix_is_high:
        notes.append(f"波动警告：VIX={vix_actual:.2f} >= {RISK_OFF_VIX_CAP:.0f}")

    if not is_stock_trend_confirmed(row):
        notes.append("个股趋势未全确认（非 MA50/MA200/DI 多头共振）")

    atr_pct = float(row["atr_pct"]) if pd.notna(row["atr_pct"]) else np.nan
    if np.isfinite(atr_pct) and atr_pct > MAX_ATR_PCT_NON_DEFENSIVE and symbol not in DEFENSIVE:
        notes.append(f"高波动：ATR%={atr_pct:.1f}% > {MAX_ATR_PCT_NON_DEFENSIVE:.1f}%")

    if signal_name == "GAP_UP_PULLBACK":
        notes.append("跳空回踩形态，防次日低开吞噬")

    close_px = float(row["close"])
    atr_px = float(row["atr"])
    stop_mult = RISK_OFF_STOP_ATR if regime_actual == "RISK_OFF" else STOP_ATR
    if np.isfinite(close_px) and np.isfinite(atr_px) and atr_px > 0:
        ref_stop = calculate_initial_stop(close_px, atr_px, stop_mult=stop_mult)
        notes.append(f"参考止损 {ref_stop:.2f}（{stop_mult:.1f}×ATR）")

    return "；".join(notes) if notes else "常规趋势信号，仍需执行止损纪律"


# ============================================================
# 4. 纯技术面候选扫描（无现金、无持仓限制、RISK_OFF 可见）
# ============================================================
def build_email_entry_candidates(
    data: Dict[str, pd.DataFrame],
    regime: Optional[pd.Series],
    vix: Optional[pd.Series],
    as_of_date: Any,
    yearly_universe: Optional[Dict[int, set]] = None,
    include_risk_off_technical: bool = True,
    timing_label: str = "下一交易日开盘 (T+1 OPEN)",
) -> List[Dict[str, Any]]:
    as_of_ts = pd.Timestamp(as_of_date).normalize()
    cfg = load_universe_config()
    all_syms = set(data.keys())
    yr = int(as_of_ts.year)
    active_syms = (
        yearly_universe.get(yr)
        if (yearly_universe and yr in yearly_universe)
        else get_active_universe_for_year(cfg, yr, fallback_symbols=all_syms)[0]
    )

    regime_actual = get_regime_at_close(regime, as_of_ts)
    prior_vix = vix.loc[vix.index <= as_of_ts] if (vix is not None and not vix.empty) else pd.Series(dtype=float)
    vix_actual = float(prior_vix.iloc[-1]) if not prior_vix.empty else np.nan

    if (regime_actual == "RISK_OFF") and (not include_risk_off_technical):
        return []

    candidates: List[Dict[str, Any]] = []
    for sym, df in sorted(data.items()):
        if sym in SIGNAL_EXCLUDED_FROM_POOL or (active_syms and sym not in active_syms):
            continue
        if as_of_ts not in df.index:
            continue
        row = df.loc[as_of_ts]
        sig = classify_technical_buy_signal(sym, row)
        if not sig:
            continue

        signal_name = sig[0]
        timing = (
            f"{timing_label}（观察/轻仓试探，逆风）"
            if regime_actual == "RISK_OFF"
            else timing_label
        )
        remarks = build_candidate_remarks(sym, row, regime_actual, vix_actual, signal_name)
        candidates.append({
            "ticker": sym,
            "recommended_timing": timing,
            "signal": signal_name,
            "remarks": remarks,
            "regime_actual": regime_actual,
            "adv_usd": float(row["adv20"]),
        })

    candidates.sort(
        key=lambda r: (
            0 if r["signal"] == "GAP_UP_PULLBACK" else 1,
            -float(r["adv_usd"]),
            r["ticker"],
        )
    )
    return candidates


# ============================================================
# 5. 邮件渲染（仅开仓推荐股票、买入时机、信号、remarks）
# ============================================================
def render_entry_only_email(
    as_of_date: Any,
    candidates: List[Dict[str, Any]],
    regime_actual: str,
    vix_actual: float,
) -> Tuple[str, str]:
    date_str = pd.Timestamp(as_of_date).strftime("%Y-%m-%d")
    vix_txt = f"{vix_actual:.2f}" if np.isfinite(vix_actual) else "N/A"

    header_risk_banner = (
        "风险提示：当前 SPY 为 RISK_OFF，以下为纯技术面候选（不计现金与仓位上限，逆势风险高）。"
        if regime_actual == "RISK_OFF"
        else "说明：仅展示开仓推荐与买入时机，不计现金与仓位上限。"
    )

    txt_lines = [
        f"开仓推荐 ({date_str}) | SPY: {regime_actual} | VIX: {vix_txt}",
        header_risk_banner,
        "-" * 72,
    ]
    rows_html: List[str] = []

    if not candidates:
        txt_lines.append("无纯技术面开仓候选")
        rows_html.append(
            "<tr><td colspan='4' style='padding:8px;color:#6b7280;'>无纯技术面开仓候选</td></tr>"
        )
    else:
        for c in candidates:
            txt_lines.append(
                f"{c['ticker']} | {c['recommended_timing']} | {c['signal']} | remarks: {c['remarks']}"
            )
            badge_color = "#b91c1c" if regime_actual == "RISK_OFF" else "#374151"
            rows_html.append(
                f"<tr>"
                f"<td style='padding:6px 8px;border:1px solid #d1d5db;font-weight:700;'>{c['ticker']}</td>"
                f"<td style='padding:6px 8px;border:1px solid #d1d5db;'>{c['recommended_timing']}</td>"
                f"<td style='padding:6px 8px;border:1px solid #d1d5db;'>{c['signal']}</td>"
                f"<td style='padding:6px 8px;border:1px solid #d1d5db;color:{badge_color};font-size:12px;'>{c['remarks']}</td>"
                f"</tr>"
            )

    banner_bg = "#fef2f2" if regime_actual == "RISK_OFF" else "#f9fafb"
    banner_border = "#fca5a5" if regime_actual == "RISK_OFF" else "#e5e7eb"
    banner_color = "#991b1b" if regime_actual == "RISK_OFF" else "#374151"

    html = (
        f"<div style='font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;color:#111827;'>"
        f"<h3 style='margin:0 0 6px 0;'>开仓推荐（{date_str}）</h3>"
        f"<p style='margin:0 0 8px 0;font-size:12px;color:#6b7280;'>"
        f"SPY: <b>{regime_actual}</b> | VIX: <b>{vix_txt}</b> | 不计现金</p>"
        f"<div style='padding:8px 10px;margin:0 0 10px 0;border:1px solid {banner_border};"
        f"background:{banner_bg};color:{banner_color};font-size:12px;border-radius:4px;'>"
        f"{header_risk_banner}</div>"
        f"<table style='border-collapse:collapse;width:100%;font-size:13px;'>"
        f"<thead><tr style='background:#1f2937;color:#ffffff;'>"
        f"<th style='padding:6px 8px;border:1px solid #d1d5db;text-align:left;'>股票</th>"
        f"<th style='padding:6px 8px;border:1px solid #d1d5db;text-align:left;'>推荐买入时机</th>"
        f"<th style='padding:6px 8px;border:1px solid #d1d5db;text-align:left;'>信号</th>"
        f"<th style='padding:6px 8px;border:1px solid #d1d5db;text-align:left;'>remarks（风险提示）</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
    )
    return "\n".join(txt_lines), html