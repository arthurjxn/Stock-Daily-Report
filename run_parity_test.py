import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import v10_core as core

class DailyExecutionAdapter:
    def __init__(self, initial_capital=core.INITIAL_CAPITAL):
        self.cash = float(initial_capital)
        self.positions = []
        self.pos_seq = 0
        self.events = []
        self.signals = set()

    def run(self, data, regime, vix, start_ts, end_ts, cal):
        all_dates = [d for d in cal if start_ts <= d < end_ts]
        if not all_dates and data:
            all_dates = sorted(set().union(*(set(x.index[(x.index >= start_ts) & (x.index < end_ts)]) for x in data.values())))
        last_bar_date_by_ticker = {
            sym: x.index[(x.index >= start_ts) & (x.index < end_ts)][-1]
            for sym, x in data.items() if len(x.index[(x.index >= start_ts) & (x.index < end_ts)]) > 0
        }
        prev_eod_equity = float(self.cash)
        stopped_same_day = set()

        for date in all_dates:
            open_regime = core.get_regime_before_open(regime, date)
            close_regime = core.get_regime_at_close(regime, date)
            pre_exec_equity = prev_eod_equity

            # 1. OPEN: Gap Stops
            still_open = []
            for pos in self.positions:
                x = data.get(pos["ticker"])
                if x is None or date not in x.index:
                    still_open.append(pos)
                    continue
                bar = x.loc[date]
                if float(bar["open"]) <= pos["stop"]:
                    raw_px = core.compute_gap_stop_raw_price(bar["open"], pos["stop"])
                    exec_px = raw_px * (1 - core.SLIPPAGE_BPS / 10000.0)
                    avg_entry = pos["cost_basis_usd"] / pos["shares"]
                    gross = (exec_px - avg_entry) * pos["shares"]
                    fee = core.FEE_PER_SIDE_USD
                    net = gross - fee
                    self.cash += exec_px * pos["shares"] - fee
                    self.events.append({
                        "key": f"{pos['position_id']}|{date.strftime('%Y-%m-%d')}|EXIT",
                        "position_id": pos["position_id"], "date": date.strftime("%Y-%m-%d"),
                        "ticker": pos["ticker"], "action": "EXIT", "exit_reason": "STOP",
                        "shares": int(pos["shares"]), "price": round(exec_px, 6),
                        "regime": open_regime, "net_pnl": round(net, 4),
                    })
                    stopped_same_day.add((pos["ticker"], date))
                    continue
                still_open.append(pos)
            self.positions = still_open

            # 2. OPEN: Pyramids
            for pos in self.positions:
                x = data.get(pos["ticker"])
                if x is None or date not in x.index:
                    continue
                prev_dates = x.index[(x.index >= start_ts) & (x.index < date)]
                if len(prev_dates) == 0:
                    continue
                prev_d = prev_dates[-1]
                prev_reg = core.get_regime_at_close(regime, prev_d)
                prev_vix = vix.loc[vix.index <= prev_d].iloc[-1] if (vix is not None and not vix.loc[vix.index <= prev_d].empty) else float("nan")
                h_view = {
                    "qty": pos["shares"], "cost": pos["cost_basis_usd"] / pos["shares"],
                    "stop": pos["stop"], "entry_atr": pos["atr_signal"],
                    "tranches_bought": pos["tranches_bought"], "last_add_date": pos["last_add_date"],
                }
                acct_view = {"bar_open": float(x.loc[date]["open"]), "equity": pre_exec_equity, "cash": self.cash}
                dec = core.evaluate_daily_decision(
                    pos["ticker"], x.loc[prev_d], prev_reg, prev_vix,
                    holding_state=h_view, account_state=acct_view,
                    current_date=date, trading_calendar=cal, can_signal=True
                )
                if dec["action"] == "PYRAMID_ELIGIBLE":
                    pyr = core.evaluate_pyramid_add(
                        {
                            "shares": pos["shares"], "cost_basis_usd": pos["cost_basis_usd"],
                            "budget_used_usd": pos["budget_used_usd"], "tranches_bought": pos["tranches_bought"],
                            "atr_signal": pos["atr_signal"], "stop": pos["stop"], "last_add_date": pos["last_add_date"]
                        },
                        {"signal": dec["signal"], "atr": float(x.loc[prev_d]["atr"])},
                        bar_open=float(x.loc[date]["open"]), equity=pre_exec_equity, cash=self.cash,
                        day_regime=prev_reg, current_date=date, trading_calendar=cal
                    )
                    if pyr["status"] == "ELIGIBLE":
                        sh_add, exec_px = pyr["shares"], pyr["exec_price"]
                        notional = sh_add * exec_px
                        fee = core.FEE_PER_SIDE_USD
                        self.cash -= notional + fee
                        pos["shares"] += sh_add
                        pos["cost_basis_usd"] += notional
                        pos["budget_used_usd"] += notional
                        pos["tranches_bought"] += 1
                        pos["last_add_date"] = date.strftime("%Y-%m-%d")
                        pos["atr_signal"] = float(x.loc[prev_d]["atr"])
                        pos["stop"] = pyr["new_stop"]
                        self.events.append({
                            "key": f"{pos['position_id']}|{date.strftime('%Y-%m-%d')}|PYRAMID",
                            "position_id": pos["position_id"], "date": date.strftime("%Y-%m-%d"),
                            "ticker": pos["ticker"], "action": "PYRAMID", "exit_reason": "",
                            "shares": int(sh_add), "price": round(exec_px, 6),
                            "regime": open_regime, "net_pnl": round(-fee, 4),
                        })

            # 3. OPEN: Entries
            cands = []
            for sym, x in data.items():
                if sym in core.SIGNAL_EXCLUDED_FROM_POOL or date not in x.index:
                    continue
                if (sym, date) in stopped_same_day or any(p["ticker"] == sym for p in self.positions):
                    continue
                prev_dates = x.index[(x.index >= start_ts) & (x.index < date)]
                if len(prev_dates) == 0:
                    continue
                prev_d = prev_dates[-1]
                prev_reg = core.get_regime_at_close(regime, prev_d)
                prev_vix = vix.loc[vix.index <= prev_d].iloc[-1] if (vix is not None and not vix.loc[vix.index <= prev_d].empty) else float("nan")
                dec = core.evaluate_daily_decision(sym, x.loc[prev_d], prev_reg, prev_vix, holding_state=None, can_signal=True)
                if dec["action"] == "NEW_BUY_CANDIDATE":
                    cands.append((0 if dec["signal"] == "GAP_UP_PULLBACK" else 1, -float(x.loc[prev_d]["adv20"]), sym, dec, prev_d))
            cands.sort(key=lambda z: (z[0], z[1], z[2]))

            for _, _, sym, dec, prev_d in cands:
                if len(self.positions) >= core.MAX_OPEN_POSITIONS or self.cash <= core.FEE_PER_SIDE_USD:
                    break
                shares, exec_px = core.calculate_position_size(pre_exec_equity, self.cash, float(data[sym].loc[date]["open"]))
                notional = shares * exec_px
                fee = core.FEE_PER_SIDE_USD
                if shares > 0 and notional + fee <= self.cash:
                    self.cash -= notional + fee
                    self.pos_seq += 1
                    pid = f"POS-{self.pos_seq:05d}"
                    atr = float(data[sym].loc[prev_d]["atr"])
                    self.positions.append({
                        "position_id": pid, "ticker": sym, "shares": shares,
                        "cost_basis_usd": notional, "budget_used_usd": notional,
                        "stop": core.calculate_initial_stop(exec_px, atr),
                        "atr_signal": atr, "tranches_bought": 1,
                        "last_add_date": date.strftime("%Y-%m-%d"),
                    })
                    self.events.append({
                        "key": f"{pid}|{date.strftime('%Y-%m-%d')}|ENTRY",
                        "position_id": pid, "date": date.strftime("%Y-%m-%d"),
                        "ticker": sym, "action": "ENTRY", "exit_reason": "",
                        "shares": int(shares), "price": round(exec_px, 6),
                        "regime": open_regime, "net_pnl": round(-fee, 4),
                    })

            # 4. INTRADAY: Stop touch
            still_open = []
            for pos in self.positions:
                x = data.get(pos["ticker"])
                if x is None or date not in x.index:
                    still_open.append(pos)
                    continue
                bar = x.loc[date]
                if float(bar["low"]) <= pos["stop"]:
                    raw_px = core.compute_gap_stop_raw_price(bar["open"], pos["stop"])
                    exec_px = raw_px * (1 - core.SLIPPAGE_BPS / 10000.0)
                    avg_entry = pos["cost_basis_usd"] / pos["shares"]
                    gross = (exec_px - avg_entry) * pos["shares"]
                    fee = core.FEE_PER_SIDE_USD
                    net = gross - fee
                    self.cash += exec_px * pos["shares"] - fee
                    self.events.append({
                        "key": f"{pos['position_id']}|{date.strftime('%Y-%m-%d')}|EXIT",
                        "position_id": pos["position_id"], "date": date.strftime("%Y-%m-%d"),
                        "ticker": pos["ticker"], "action": "EXIT", "exit_reason": "STOP",
                        "shares": int(pos["shares"]), "price": round(exec_px, 6),
                        "regime": close_regime, "net_pnl": round(net, 4),
                    })
                    stopped_same_day.add((pos["ticker"], date))
                    continue
                still_open.append(pos)
            self.positions = still_open

            # 5. CLOSE: MA50 exits & early last-bar liquidation
            still_open = []
            for pos in self.positions:
                x = data.get(pos["ticker"])
                if x is None or date not in x.index:
                    still_open.append(pos)
                    continue
                bar = x.loc[date]
                if core.is_sell_signal(bar):
                    exec_px = float(bar["close"]) * (1 - core.SLIPPAGE_BPS / 10000.0)
                    avg_entry = pos["cost_basis_usd"] / pos["shares"]
                    gross = (exec_px - avg_entry) * pos["shares"]
                    fee = core.FEE_PER_SIDE_USD
                    net = gross - fee
                    self.cash += exec_px * pos["shares"] - fee
                    self.events.append({
                        "key": f"{pos['position_id']}|{date.strftime('%Y-%m-%d')}|EXIT",
                        "position_id": pos["position_id"], "date": date.strftime("%Y-%m-%d"),
                        "ticker": pos["ticker"], "action": "EXIT", "exit_reason": "SELL_SIGNAL",
                        "shares": int(pos["shares"]), "price": round(exec_px, 6),
                        "regime": close_regime, "net_pnl": round(net, 4),
                    })
                    continue
                if last_bar_date_by_ticker.get(pos["ticker"]) == date and date != all_dates[-1]:
                    exec_px = float(bar["close"]) * (1 - core.SLIPPAGE_BPS / 10000.0)
                    avg_entry = pos["cost_basis_usd"] / pos["shares"]
                    gross = (exec_px - avg_entry) * pos["shares"]
                    fee = core.FEE_PER_SIDE_USD
                    net = gross - fee
                    self.cash += exec_px * pos["shares"] - fee
                    self.events.append({
                        "key": f"{pos['position_id']}|{date.strftime('%Y-%m-%d')}|EXIT",
                        "position_id": pos["position_id"], "date": date.strftime("%Y-%m-%d"),
                        "ticker": pos["ticker"], "action": "EXIT", "exit_reason": "END_OF_TEST",
                        "shares": int(pos["shares"]), "price": round(exec_px, 6),
                        "regime": close_regime, "net_pnl": round(net, 4),
                    })
                    continue
                still_open.append(pos)
            self.positions = still_open

            # 6. EOD MTM & signal snapshot
            prev_eod_equity = self.cash + sum(
                float(data[p["ticker"]].loc[data[p["ticker"]].index <= date].iloc[-1]["close"]) * p["shares"]
                for p in self.positions if not data[p["ticker"]].loc[data[p["ticker"]].index <= date].empty
            )
            prior_vix = vix.loc[vix.index <= date] if (vix is not None and not vix.empty) else pd.Series(dtype=float)
            vix_val = float(prior_vix.iloc[-1]) if not prior_vix.empty else float("nan")
            for sym, x in data.items():
                if sym in core.SIGNAL_EXCLUDED_FROM_POOL or date not in x.index:
                    continue
                dec = core.evaluate_daily_decision(sym, x.loc[date], close_regime, vix_val, holding_state=None, can_signal=True)
                if dec["action"] == "NEW_BUY_CANDIDATE":
                    self.signals.add((sym, date.strftime("%Y-%m-%d"), dec["signal"], close_regime))

        # Final END_OF_TEST liquidation
        for pos in self.positions:
            x = data.get(pos["ticker"])
            if x is None:
                continue
            avail = x.index[(x.index >= start_ts) & (x.index < end_ts)]
            if len(avail) == 0:
                continue
            last_d = avail[-1]
            exec_px = float(x.loc[last_d]["close"]) * (1 - core.SLIPPAGE_BPS / 10000.0)
            avg_entry = pos["cost_basis_usd"] / pos["shares"]
            gross = (exec_px - avg_entry) * pos["shares"]
            fee = core.FEE_PER_SIDE_USD
            net = gross - fee
            self.cash += exec_px * pos["shares"] - fee
            self.events.append({
                "key": f"{pos['position_id']}|{last_d.strftime('%Y-%m-%d')}|EXIT",
                "position_id": pos["position_id"], "date": last_d.strftime("%Y-%m-%d"),
                "ticker": pos["ticker"], "action": "EXIT", "exit_reason": "END_OF_TEST",
                "shares": int(pos["shares"]), "price": round(exec_px, 6),
                "regime": core.get_regime_at_close(regime, last_d), "net_pnl": round(net, 4),
            })
        return pd.DataFrame(self.events)

def audit_position_lifecycle(events_df, label):
    if events_df.empty:
        return
    if events_df["key"].duplicated().any():
        dups = events_df[events_df["key"].duplicated(keep=False)]["key"].tolist()
        raise ValueError(f"Duplicate {label} event key: {dups[:5]}")
    for pid, grp in events_df.groupby("position_id"):
        actions = grp["action"].tolist()
        if actions.count("ENTRY") != 1:
            raise ValueError(f"{label} {pid} must have exactly 1 ENTRY, got {actions}")
        entry_idx = actions.index("ENTRY")
        if "EXIT" in actions:
            exit_idx = actions.index("EXIT")
            if exit_idx < entry_idx:
                raise ValueError(f"{label} {pid} EXIT before ENTRY")
            if "PYRAMID" in actions[exit_idx:]:
                raise ValueError(f"{label} {pid} PYRAMID after EXIT")

def run_synthetic_boundary_tests():
    dates = pd.date_range("2026-01-05", periods=6, freq="B")
    cal = pd.DatetimeIndex(dates)
    regime = pd.Series("UPTREND", index=dates)
    vix = pd.Series(15.0, index=dates)

    def mk_df(opens, highs, lows, closes, gap_up_pb=False):
        n = len(dates)
        df = pd.DataFrame({
            "close": closes, "open": opens, "high": highs, "low": lows,
            "prev_close": pd.Series(closes).shift(1).fillna(closes[0]),
            "gap_pct": [0.0] * n, "rsi": [55.0] * n, "atr": [2.0] * n, "atr_pct": [2.0] * n,
            "adx": [30.0] * n, "adx_up": [True] * n, "pdi": [30.0] * n, "mdi": [15.0] * n,
            "ma20": [98.0] * n, "ma50": [95.0] * n, "ma200": [90.0] * n,
            "ma20_gt_50": [True] * n, "ma50_up": [True] * n, "rvol": [2.0] * n,
            "high20": [99.0] * n, "close_pos": [0.8] * n, "bull": [True] * n,
            "adv20": [50_000_000.0] * n, "gap_up_pullback": [gap_up_pb] * n,
        }, index=dates)
        return df

    # 1. Gap down below stop -> exit at open gap stop
    df_gap = mk_df([100, 100, 88, 90, 91, 92], [102, 102, 90, 92, 93, 94], [98, 99, 85, 88, 89, 90], [101, 101, 89, 91, 92, 93], gap_up_pb=True)
    # 2. Intraday stop touch -> exit at stop with slippage
    df_intra = mk_df([100, 100, 100, 100, 100, 100], [102, 102, 102, 102, 102, 102], [99, 99, 94, 98, 98, 98], [101, 101, 99, 101, 101, 101], gap_up_pb=True)
    # 3. MA50 sell signal at close -> exit at close
    df_sell = mk_df([100, 100, 100, 100, 100, 100], [102, 102, 102, 102, 102, 102], [99, 99, 99, 99, 99, 99], [101, 101, 90, 91, 92, 93], gap_up_pb=True)
    df_sell["ma50_up"] = False
    # 4. T sell signal -> T+1 no pyramid
    df_sell_pyr = mk_df([100, 100, 100, 100, 100, 100], [102, 102, 102, 102, 102, 102], [99, 99, 99, 99, 99, 99], [101, 101, 90, 101, 101, 101], gap_up_pb=True)
    df_sell_pyr.loc[dates[2], "ma50_up"] = False
    # 5. Stopped same day -> no re-entry same day
    df_stop_re = mk_df([100, 100, 88, 100, 100, 100], [102, 102, 90, 102, 102, 102], [99, 99, 85, 99, 99, 99], [101, 101, 89, 101, 101, 101], gap_up_pb=True)
    # 6. Missing trading day -> no future leak
    df_miss = mk_df([100, 100, 100, 100, 100, 100], [102, 102, 102, 102, 102, 102], [99, 99, 99, 99, 99, 99], [101, 101, 101, 101, 101, 101], gap_up_pb=True)
    df_miss = df_miss.drop(dates[2])

    synth_data = {
        "GAP": df_gap, "INTRA": df_intra, "SELL": df_sell,
        "SELLP": df_sell_pyr, "STOPRE": df_stop_re, "MISS": df_miss,
    }
    _, bt_fills, _, _, _, bt_recon = core.run_backtest_engine(synth_data, regime, vix, dates[0], dates[-1] + pd.Timedelta(days=1), trading_calendar=cal)
    assert bt_recon["reconciled"], f"Synthetic ledger failed: {bt_recon}"

    gap_exits = bt_fills[(bt_fills["ticker"] == "GAP") & (bt_fills["action"] == "EXIT")]
    assert not gap_exits.empty and gap_exits.iloc[0]["exit_reason"] == "STOP"
    expected_gap_px = 88.0 * (1 - core.SLIPPAGE_BPS / 10000.0)
    assert abs(gap_exits.iloc[0]["price"] - expected_gap_px) < 1e-6, "Gap stop did not fill at open"

    stopre_same_day = bt_fills[(bt_fills["ticker"] == "STOPRE") & (bt_fills["date"] == dates[2]) & (bt_fills["action"] == "ENTRY")]
    assert stopre_same_day.empty, "Re-entered same day after stop"

    sellp_pyr = bt_fills[(bt_fills["ticker"] == "SELLP") & (bt_fills["date"] == dates[3]) & (bt_fills["action"] == "PYRAMID")]
    assert sellp_pyr.empty, "Pyramided after prior-day SELL_SIGNAL"

    # Independent check: SELL_SIGNAL strictly beats PYRAMID in evaluate_daily_decision
    dec_conflict = core.evaluate_daily_decision(
        "SELL", df_sell.loc[dates[2]], "UPTREND", 15.0,
        holding_state={"qty": 10, "cost": 100.0, "stop": 80.0, "entry_atr": 2.0, "tranches_bought": 1, "last_add_date": dates[0].strftime("%Y-%m-%d")},
        account_state={"bar_open": 100.0, "equity": 50000.0, "cash": 20000.0},
        current_date=dates[2], trading_calendar=cal, can_signal=True
    )
    assert dec_conflict["action"] == "EXIT_SELL_SIGNAL", f"Expected EXIT_SELL_SIGNAL, got {dec_conflict}"
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default="AAPL,MSFT,NVDA,GOOG,UNH,MCD,TSLA,META,AMZN,AMD")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-12-29")
    parser.add_argument("--full-universe", action="store_true")
    parser.add_argument("--min-coverage", type=float, default=0.80)
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--out-dir", default="parity_results")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    synthetic_pass = True
    if not args.skip_synthetic:
        synthetic_pass = run_synthetic_boundary_tests()
        print(f"SYNTHETIC_BOUNDARY_PASS:    {synthetic_pass}")

    start_ts = pd.Timestamp(args.start)
    end_excl = pd.Timestamp(args.end) + pd.Timedelta(days=1)
    dl_start = start_ts - pd.Timedelta(days=420)
    cal = core.get_nyse_trading_calendar(start_ts, end_excl - pd.Timedelta(days=1))
    cal_in_range = [d for d in cal if start_ts <= d < end_excl]
    cal_count = max(len(cal_in_range), 1)

    if args.full_universe:
        tickers, _, _ = core.build_universe(require_dow=True, require_ndx=True)
    else:
        tickers = [core.normalize_symbol(t) for t in args.tickers.split(",") if t.strip()]

    data, errors, cov_rows = {}, [], []
    for sym in tickers:
        try:
            raw = core.fetch_history(sym, dl_start, end_excl)
            in_range_dates = raw.index[(raw.index >= start_ts) & (raw.index < end_excl)]
            cov = len(in_range_dates) / cal_count
            if len(in_range_dates) == 0:
                status = "NO_DATA"
                errors.append({"ticker": sym, "reason": status})
            elif len(raw) < 220:
                status = "INSUFFICIENT_WARMUP"
                errors.append({"ticker": sym, "reason": f"{status}({len(raw)})"})
            elif cov < args.min_coverage:
                status = "LOW_COVERAGE"
                errors.append({"ticker": sym, "reason": f"{status}({cov:.2%})"})
                data[sym] = core.indicators(raw)
            else:
                status = "PASS"
                data[sym] = core.indicators(raw)
            cov_rows.append({"ticker": sym, "in_range_days": len(in_range_dates), "cal_days": cal_count, "coverage": round(cov, 4), "status": status})
        except Exception as exc:
            errors.append({"ticker": sym, "reason": str(exc)})
            cov_rows.append({"ticker": sym, "in_range_days": 0, "cal_days": cal_count, "coverage": 0.0, "status": "NO_DATA"})

    vix_ok = True
    try:
        vix = core.fetch_history("^VIX", dl_start, end_excl)["Close"]
        if vix.loc[(vix.index >= start_ts) & (vix.index < end_excl)].empty:
            vix_ok = False
    except Exception as exc:
        vix = pd.Series(dtype=float)
        vix_ok = False
        errors.append({"ticker": "^VIX", "reason": str(exc)})

    proxy_ok = True
    try:
        proxy = core.fetch_history(core.PROXY_SYMBOL, dl_start, end_excl)
        regime = core.make_regime(proxy)
    except Exception as exc:
        regime = pd.Series(dtype=object)
        proxy_ok = False
        errors.append({"ticker": core.PROXY_SYMBOL, "reason": str(exc)})

    pd.DataFrame(errors, columns=["ticker", "reason"]).to_csv(out / "data_errors.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(out / "coverage_report.csv", index=False)

    pass_count = sum(1 for r in cov_rows if r["status"] == "PASS")
    coverage_ratio = pass_count / max(len(tickers), 1)
    data_quality_pass = bool(coverage_ratio >= args.min_coverage and vix_ok and proxy_ok and len(data) > 0)

    bt_sig, bt_fills, bt_trades, bt_eq, bt_eot, bt_recon = core.run_backtest_engine(
        data, regime, vix, start_ts, end_excl, trading_calendar=cal
    )
    adapter = DailyExecutionAdapter(core.INITIAL_CAPITAL)
    dl_events = adapter.run(data, regime, vix, start_ts, end_excl, cal)

    bt_events = pd.DataFrame()
    if not bt_fills.empty:
        bt_events = pd.DataFrame({
            "key": [f"{r['position_id']}|{str(r['date'])[:10]}|{r['action']}" for _, r in bt_fills.iterrows()],
            "position_id": bt_fills["position_id"],
            "date": [str(d)[:10] for d in bt_fills["date"]],
            "ticker": bt_fills["ticker"],
            "action": bt_fills["action"],
            "exit_reason": bt_fills["exit_reason"].fillna(""),
            "shares": bt_fills["shares"].astype(int),
            "price": bt_fills["price"].round(6),
            "regime": bt_fills["regime"],
            "net_pnl": bt_fills["net_pnl"].round(4),
        })

    audit_position_lifecycle(bt_events, "BT")
    audit_position_lifecycle(dl_events, "DAILY")

    diffs = []
    bt_sig_set = (
        set((r["ticker"], str(r["date"])[:10], r["signal"], r["regime"]) for _, r in bt_sig.iterrows())
        if not bt_sig.empty else set()
    )
    for k in sorted(bt_sig_set - adapter.signals):
        diffs.append({"stage": "SIGNAL", "key": f"{k[0]}|{k[1]}", "field": "signal", "bt_value": f"{k[2]}|{k[3]}", "daily_value": "MISSING"})
    for k in sorted(adapter.signals - bt_sig_set):
        diffs.append({"stage": "SIGNAL", "key": f"{k[0]}|{k[1]}", "field": "signal", "bt_value": "MISSING", "daily_value": f"{k[2]}|{k[3]}"})

    bt_map = {r["key"]: r for _, r in bt_events.iterrows()} if not bt_events.empty else {}
    dl_map = {r["key"]: r for _, r in dl_events.iterrows()} if not dl_events.empty else {}
    for k in sorted(set(bt_map) | set(dl_map)):
        if k not in dl_map:
            diffs.append({"stage": "EXECUTION", "key": k, "field": "event", "bt_value": "PRESENT", "daily_value": "MISSING"})
            continue
        if k not in bt_map:
            diffs.append({"stage": "EXECUTION", "key": k, "field": "event", "bt_value": "MISSING", "daily_value": "PRESENT"})
            continue
        for fld in ("date", "ticker", "action", "exit_reason", "shares", "price", "regime", "net_pnl"):
            bv, dv = bt_map[k][fld], dl_map[k][fld]
            mismatch = (abs(float(bv) - float(dv)) > 1e-3) if isinstance(bv, (float, np.floating)) else (bv != dv)
            if mismatch:
                diffs.append({"stage": "EXECUTION", "key": k, "field": fld, "bt_value": bv, "daily_value": dv})

    diff_df = pd.DataFrame(diffs, columns=["stage", "key", "field", "bt_value", "daily_value"])
    diff_df.to_csv(out / "parity_diff.csv", index=False)

    execution_parity_pass = bool(len(diffs) == 0 and synthetic_pass)
    ledger_reconciliation_pass = bool(bt_recon["reconciled"])
    overall_pass = bool(data_quality_pass and execution_parity_pass and ledger_reconciliation_pass)

    print(f"DATA_QUALITY_PASS:          {data_quality_pass} (pass_cov={coverage_ratio:.2%}, vix_ok={vix_ok}, proxy_ok={proxy_ok}, errors={len(errors)})")
    print(f"EXECUTION_PARITY_PASS:      {execution_parity_pass} (diffs={len(diffs)}, BT={len(bt_map)}, Daily={len(dl_map)})")
    print(f"LEDGER_RECONCILIATION_PASS: {ledger_reconciliation_pass} (recon={bt_recon})")
    print(f"OVERALL_PARITY_PASS:        {overall_pass}")

    if not overall_pass:
        raise SystemExit(1)

if __name__ == "__main__":
    main()