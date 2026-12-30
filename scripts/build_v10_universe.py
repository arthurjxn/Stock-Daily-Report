import json
import re
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

SP500_HIST_URLS = [
    (
        "https://raw.githubusercontent.com/fja05680/sp500/master/"
        "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
    ),
    (
        "https://raw.githubusercontent.com/fja05680/sp500/master/"
        "S%26P%20500%20Historical%20Components%20%26%20Changes.csv"
    ),
]

WIKI_NDX_CURR = "https://en.wikipedia.org/wiki/Nasdaq-100"
WIKI_NDX_HIST = "https://en.wikipedia.org/wiki/Historical_components_of_the_Nasdaq-100"
WIKI_DOW_CURR = "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average"
WIKI_DOW_HIST = "https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

DEFAULT_CUSTOM = [
    "UNH", "GOOG", "MCD", "COHR", "ASTH", "HRL", "MIRM", "NVO", "POET", "CVS", "VSH", "IREN", "FN", "AAPL", "AEHR",
    "RKLB", "MSTR", "BAC", "EVAX", "OMDA", "NOK", "ONDS", "CRDO", "RMBS", "CMPX", "ACMR", "GRCE", "SOUN", "XE", "OKLO",
    "VPU", "RKLX", "POEL", "AGLT", "STX", "TER", "TEVA", "WDNA", "ANT", "BE", "MRNA", "MO", "MU", "SNOW", "CRM",
    "META", "AVGO", "MSFT", "LLY", "TSLA", "WMT", "V", "JPM", "XOM", "JNJ", "CSCO",
]
DEFAULT_EXCLUDED = ["SPY", "QQQ", "VOO", "DIA"]


def norm(sym: str) -> str:
    return str(sym).strip().upper().replace(".", "-")


def _http_get_text(url: str, timeout: int = 30) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def fetch_current_wiki_tickers(url: str, cand_cols: list[str]) -> list[str]:
    try:
        html = _http_get_text(url)
        tables = pd.read_html(StringIO(html))
    except Exception as exc:
        print(f"[WARN] Failed to fetch current wiki tickers from {url}: {exc}")
        return []

    best: list[str] = []
    for tbl in tables:
        cols = {str(c).strip().lower(): c for c in tbl.columns}
        for cand in cand_cols:
            if cand in cols:
                series = tbl[cols[cand]].dropna().tolist()
                syms = [norm(x) for x in series]
                syms = [s for s in syms if s and len(s) <= 6 and s.replace("-", "").isalnum()]
                if len(syms) > len(best):
                    best = sorted(set(syms))
    return best


def _parse_sp500_csv_text(text: str) -> pd.DataFrame:
    stripped = text.lstrip()
    if not stripped or stripped.startswith("<"):
        raise ValueError("Response is empty or HTML instead of CSV")

    df = pd.read_csv(StringIO(text), sep=None, engine="python")
    df.columns = [str(c).strip().lower() for c in df.columns]

    date_col = next(
        (c for c in ("date", "effective_date", "as_of_date", "timestamp") if c in df.columns),
        None,
    )
    tick_col = next(
        (c for c in ("tickers", "ticker", "symbols", "symbol", "constituents") if c in df.columns),
        None,
    )

    if date_col is None or tick_col is None or len(df.columns) < 2:
        raise ValueError(f"Unexpected CSV columns: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    if df.empty:
        raise ValueError("No valid dated rows in S&P 500 CSV")
    return df.rename(columns={date_col: "date", tick_col: "tickers"})


def fetch_sp500_yearly(years: list[int]) -> dict[str, list[str]]:
    last_err = None
    df = None
    for url in SP500_HIST_URLS:
        try:
            text = _http_get_text(url)
            df = _parse_sp500_csv_text(text)
            print(f"[INFO] Loaded S&P 500 historical CSV from {url} ({len(df)} rows)")
            break
        except Exception as exc:
            last_err = exc
            print(f"[WARN] S&P 500 CSV failed ({url}): {exc}")

    if df is None:
        raise RuntimeError(f"All S&P 500 historical CSV sources failed; last error={last_err}")

    out: dict[str, list[str]] = {}
    for year in years:
        cutoff = pd.Timestamp(f"{year}-01-02")
        sub = df[df["date"] <= cutoff]
        if sub.empty:
            sub = df.head(1)
        raw_tickers = str(sub.iloc[-1]["tickers"]).split(",")
        cleaned = sorted({norm(item.split("-")[0]) for item in raw_tickers if str(item).strip()})
        out[str(year)] = cleaned
    return out


def _extract_codes(cell_val) -> list[str]:
    if cell_val is None or (isinstance(cell_val, float) and pd.isna(cell_val)):
        return []
    text = str(cell_val)
    matches = re.findall(r"\b[A-Z]{1,5}(?:\.[A-Z])?\b", text)
    stop_words = {"THE", "AND", "INC", "CORP", "CO", "LTD", "PLC", "NV", "SA", "ETF", "NYSE", "NASDAQ"}
    return [norm(m) for m in matches if norm(m) not in stop_words]


def parse_wiki_events(url: str) -> list[tuple[pd.Timestamp, list[str], list[str]]]:
    try:
        html = _http_get_text(url)
        tables = pd.read_html(StringIO(html))
    except Exception as exc:
        print(f"[WARN] Failed to parse wiki historical events from {url}: {exc}")
        return []

    events: list[tuple[pd.Timestamp, list[str], list[str]]] = []
    for tbl in tables:
        if tbl.shape[1] < 2:
            continue
        cols_lower = [str(c).strip().lower() for c in tbl.columns]
        if not any("date" in c for c in cols_lower):
            continue

        for _, row in tbl.iterrows():
            vals = list(row.values)
            dt = pd.to_datetime(str(vals[0]).strip(), errors="coerce")
            if pd.isna(dt):
                continue

            added = _extract_codes(vals[1]) if len(vals) > 1 else []
            removed = _extract_codes(vals[3]) if len(vals) > 3 else []
            if added or removed:
                events.append((pd.Timestamp(dt).normalize(), added, removed))

    events.sort(key=lambda item: item[0])
    return events


def replay_backward(
    base_list: list[str],
    events: list[tuple[pd.Timestamp, list[str], list[str]]],
    years: list[int],
) -> dict[str, list[str]]:
    cur = {norm(x) for x in base_list if str(x).strip()}
    by_year: dict[str, list[str]] = {}
    for year in sorted(years, reverse=True):
        by_year[str(year)] = sorted(cur)
        cutoff = pd.Timestamp(f"{year}-01-01")
        for event_dt, added, removed in reversed(events):
            if event_dt >= cutoff:
                for sym in added:
                    cur.discard(sym)
                for sym in removed:
                    cur.add(sym)
    return {str(year): by_year[str(year)] for year in years}


def main() -> None:
    cfg_path = Path("v10_universe.json")
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = {}

    cfg["excluded_from_pool"] = list(
        dict.fromkeys(norm(x) for x in (cfg.get("excluded_from_pool") or DEFAULT_EXCLUDED) if str(x).strip())
    )
    cfg["custom_tickers"] = list(
        dict.fromkeys(norm(x) for x in (cfg.get("custom_tickers") or DEFAULT_CUSTOM) if str(x).strip())
    )

    years = list(range(2000, 2027))
    sp500_by_year = fetch_sp500_yearly(years)

    base_ndx = fetch_current_wiki_tickers(WIKI_NDX_CURR, ["ticker", "symbol"])
    base_dow = fetch_current_wiki_tickers(WIKI_DOW_CURR, ["symbol", "ticker"])

    ndx_events = parse_wiki_events(WIKI_NDX_HIST)
    dow_events = parse_wiki_events(WIKI_DOW_HIST)

    ndx_by_year = replay_backward(base_ndx, ndx_events, years)
    dow_by_year = replay_backward(base_dow, dow_events, years)

    snapshots = {}
    for year in years:
        key = str(year)
        sp = sp500_by_year.get(key, [])
        ndx = ndx_by_year.get(key, [])
        dow = dow_by_year.get(key, [])
        snapshots[key] = {
            "sp500": sp,
            "ndx100": ndx,
            "dow30": dow,
        }

    cfg["yearly_snapshots"] = snapshots
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    sample_years = [2000, 2005, 2010, 2015, 2020, 2025, 2026]
    summary = {
        str(y): {
            "sp500": len(snapshots[str(y)]["sp500"]),
            "ndx100": len(snapshots[str(y)]["ndx100"]),
            "dow30": len(snapshots[str(y)]["dow30"]),
        }
        for y in sample_years
    }
    print(f"[INFO] Wrote {len(years)} yearly snapshots to {cfg_path}")
    print("[INFO] Sample counts:", json.dumps(summary))


if __name__ == "__main__":
    main()