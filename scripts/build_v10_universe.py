import json
import re
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

SP500_HIST_CSV = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)
WIKI_NDX_CURR = "https://en.wikipedia.org/wiki/Nasdaq-100"
WIKI_NDX_HIST = "https://en.wikipedia.org/wiki/Historical_components_of_the_Nasdaq-100"
WIKI_DOW_CURR = "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average"
WIKI_DOW_HIST = "https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average"
HEADERS = {"User-Agent": "Mozilla/5.0"}

DEFAULT_CUSTOM = [
    "UNH","GOOG","MCD","COHR","ASTH","HRL","MIRM","NVO","POET","CVS","VSH","IREN","FN","AAPL","AEHR",
    "RKLB","MSTR","BAC","EVAX","OMDA","NOK","ONDS","CRDO","RMBS","CMPX","ACMR","GRCE","SOUN","XE","OKLO",
    "VPU","RKLX","POEL","AGLT","STX","TER","TEVA","WDNA","ANT","BE","MRNA","MO","MU","SNOW","CRM",
    "META","AVGO","MSFT","LLY","TSLA","WMT","V","JPM","XOM","JNJ","CSCO"
]
DEFAULT_EXCLUDED = ["SPY", "QQQ", "VOO", "DIA"]

def norm(s: str) -> str:
    return str(s).strip().upper().replace(".", "-")

def fetch_current_wiki_tickers(url: str, cand_cols: list[str]) -> list[str]:
    html = requests.get(url, headers=HEADERS, timeout=30).text
    tables = pd.read_html(StringIO(html))
    best = []
    for t in tables:
        cols = {str(c).strip().lower(): c for c in t.columns}
        for c in cand_cols:
            if c in cols:
                syms = [norm(x) for x in t[cols[c]].dropna().tolist()]
                syms = [s for s in syms if s and len(s) <= 6 and s.replace("-", "").isalnum()]
                if len(syms) > len(best):
                    best = sorted(set(syms))
    return best

def fetch_sp500_yearly(years: list[int]) -> dict[str, list[str]]:
    text = requests.get(SP500_HIST_CSV, headers=HEADERS, timeout=30).text
    df = pd.read_csv(StringIO(text))
    date_col = "date" if "date" in df.columns else df.columns[0]
    tick_col = "tickers" if "tickers" in df.columns else df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    out = {}
    for y in years:
        sub = df[df[date_col] <= pd.Timestamp(f"{y}-01-02")]
        if sub.empty:
            sub = df.head(1)
        raw = str(sub.iloc[-1][tick_col]).split(",")
        out[str(y)] = sorted({norm(x.split("-")[0]) for x in raw if str(x).strip()})
    return out

def parse_wiki_events(url: str):
    html = requests.get(url, headers=HEADERS, timeout=30).text
    tables = pd.read_html(StringIO(html))
    events = []
    for tbl in tables:
        if not any("date" in str(c).lower() for c in tbl.columns):
            continue
        for _, row in tbl.iterrows():
            dt = pd.to_datetime(str(row.iloc[0]).strip(), errors="coerce")
            if pd.isna(dt):
                continue
            added = re.findall(r"\b[A-Z]{1,5}(?:\.[A-Z])?\b", str(row.iloc[1])) if len(row) > 1 else []
            removed = re.findall(r"\b[A-Z]{1,5}(?:\.[A-Z])?\b", str(row.iloc[3])) if len(row) > 3 else []
            if added or removed:
                events.append((dt, [norm(x) for x in added], [norm(x) for x in removed]))
    events.sort(key=lambda x: x[0])
    return events

def replay_backward(base_list: list[str], events, years: list[int]) -> dict[str, list[str]]:
    cur = set(norm(x) for x in base_list)
    by_year = {}
    for y in sorted(years, reverse=True):
        by_year[str(y)] = sorted(cur)
        cutoff = pd.Timestamp(f"{y}-01-01")
        for dt, added, removed in reversed(events):
            if dt >= cutoff:
                for s in added:
                    cur.discard(s)
                for s in removed:
                    cur.add(s)
    return {str(y): by_year[str(y)] for y in years}

def main():
    cfg_path = Path("v10_universe.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cfg.setdefault("excluded_from_pool", DEFAULT_EXCLUDED)
    cfg.setdefault("custom_tickers", DEFAULT_CUSTOM)

    years = list(range(2000, 2027))
    sp500_y = fetch_sp500_yearly(years)
    base_ndx = fetch_current_wiki_tickers(WIKI_NDX_CURR, ["ticker", "symbol"])
    base_dow = fetch_current_wiki_tickers(WIKI_DOW_CURR, ["symbol", "ticker"])
    ndx_y = replay_backward(base_ndx, parse_wiki_events(WIKI_NDX_HIST), years)
    dow_y = replay_backward(base_dow, parse_wiki_events(WIKI_DOW_HIST), years)

    cfg["yearly_snapshots"] = {
        str(y): {
            "sp500": sp500_y.get(str(y), []),
            "ndx100": ndx_y.get(str(y), []),
            "dow30": dow_y.get(str(y), []),
        }
        for y in years
    }
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {cfg_path} with {len(years)} yearly snapshots.")

if __name__ == "__main__":
    main()
