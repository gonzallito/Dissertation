"""
inspect_runs.py — Dump a clean, chronological per-run table from results/metrics/*.json.

Purpose: lock the exact figures quoted in the dissertation (especially the
patience iterations in Section 5.7), by listing every evaluation run with the
configuration that produced it and its key behavioural / economic metrics.

Usage:
    python inspect_runs.py                 # all runs, chronological
    python inspect_runs.py --grid 10       # only 10x10 runs
    python inspect_runs.py --scenario mixed
    python inspect_runs.py --patience      # only runs with USE_PATIENCE=True
    python inspect_runs.py --csv runs.csv  # also write a CSV

Columns are chosen to map directly onto the numbers cited in Chapter 5:
reward, delivery rates, empty driving, detours, waiting, cancellations/expiries,
and the reward-design knobs (tiered penalties, flat flag, patience settings).
"""

import argparse
import csv
import glob
import json
import os


def _get(d, *keys, default=None):
    """Safe nested get."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_runs(metrics_dir="results/metrics"):
    runs = []
    for path in glob.glob(os.path.join(metrics_dir, "*.json")):
        try:
            with open(path) as f:
                d = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        d["_path"] = path
        runs.append(d)
    # chronological by timestamp string (sorts correctly: YYYYMMDD_HHMMSS)
    runs.sort(key=lambda r: r.get("timestamp", ""))
    return runs


def penalty_tag(cfg):
    """Compact description of the reward-penalty scheme."""
    if cfg.get("use_flat_penalty"):
        return f"flat({cfg.get('flat_step_penalty')})"
    e = cfg.get("reward_step_empty")
    p = cfg.get("reward_step_parcel_only")
    x = cfg.get("reward_step_passenger")
    base = f"tiered({e}/{p}/{x})"
    if "reward_step_stay" in cfg:
        base += f"+stay({cfg['reward_step_stay']})"
    return base


def patience_tag(cfg):
    if not cfg.get("use_patience"):
        return "off"
    return (f"pax{cfg.get('patience_limit_passenger')}/"
            f"loc{cfg.get('patience_limit_parcel')}/"
            f"carry{cfg.get('deadline_parcel_carry')}/"
            f"exp{cfg.get('reward_parcel_expired')}")


def row_for(run):
    cfg = run.get("config", {})
    dom = run.get("domain_metrics", {})
    eco = run.get("economic_metrics", {})
    ev  = run.get("eval_summary", {})
    return {
        "timestamp":   run.get("timestamp", "")[:19],
        "scenario":    run.get("scenario", ""),
        "grid":        cfg.get("grid_size"),
        "steps":       _get(run, "algorithm_metrics", "total_timesteps"),
        "penalty":     penalty_tag(cfg),
        "patience":    patience_tag(cfg),
        "reward":      ev.get("mean_reward"),
        "reward_std":  ev.get("std_reward"),
        "pax_rate":    dom.get("delivery_rate_passengers"),
        "parc_rate":   dom.get("delivery_rate_parcels"),
        "comb_rate":   dom.get("delivery_rate_combined"),
        "empty":       dom.get("mean_empty_driving_ratio"),
        "pax_wait":    dom.get("mean_passenger_wait_steps"),
        "pax_detour":  dom.get("mean_passenger_detour_pct"),
        "parc_detour": dom.get("mean_parcel_detour_pct"),
        "pax_cancel":  dom.get("passenger_cancellation_rate"),
        "parc_expiry": dom.get("parcel_expiry_rate"),
        "profit":      eco.get("mean_profit_per_shift"),
        "emis_per_del": eco.get("mean_emissions_per_delivery"),
        "util":        eco.get("mean_utilisation_rate"),
    }


def fmt(v, spec="{:.2f}"):
    if v is None:
        return "-"
    try:
        return spec.format(v)
    except (ValueError, TypeError):
        return str(v)


def pct(v):
    if v is None:
        return "-"
    try:
        return f"{v*100:.1f}"
    except (ValueError, TypeError):
        return "-"


def print_table(rows):
    # Compact, fixed-width table. Rates printed as percentages.
    header = (
        f"{'date':<17} {'scen':<7} {'g':<3} {'steps':>9}  "
        f"{'penalty':<26} {'patience':<24} "
        f"{'rew':>8} {'paxR':>5} {'parR':>5} {'combR':>5} "
        f"{'empty':>5} {'wait':>5} {'paxDt':>6} {'parDt':>7} "
        f"{'canc':>5} {'expy':>5} {'profit':>7} {'em/del':>6} {'util':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['timestamp']:<17} {str(r['scenario']):<7} {str(r['grid']):<3} "
            f"{fmt(r['steps'], '{:,}'):>9}  "
            f"{r['penalty']:<26} {r['patience']:<24} "
            f"{fmt(r['reward']):>8} {pct(r['pax_rate']):>5} {pct(r['parc_rate']):>5} "
            f"{pct(r['comb_rate']):>5} {pct(r['empty']):>5} {fmt(r['pax_wait'],'{:.1f}'):>5} "
            f"{fmt(r['pax_detour'],'{:.0f}'):>6} {fmt(r['parc_detour'],'{:.0f}'):>7} "
            f"{pct(r['pax_cancel']):>5} {pct(r['parc_expiry']):>5} "
            f"{fmt(r['profit']):>7} {fmt(r['emis_per_del']):>6} {pct(r['util']):>5}"
        )
    print("-" * len(header))
    print("Rates (paxR/parR/combR/empty/canc/expy/util) are percentages; "
          "detours are percentage extra distance; rew/profit/em-per-del are raw.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, help="filter by grid size (e.g. 10)")
    ap.add_argument("--scenario", help="filter by scenario (people/parcels/mixed)")
    ap.add_argument("--patience", action="store_true", help="only USE_PATIENCE=True runs")
    ap.add_argument("--dir", default="results/metrics", help="metrics directory")
    ap.add_argument("--csv", help="optional CSV output path")
    args = ap.parse_args()

    runs = load_runs(args.dir)
    rows = []
    for run in runs:
        cfg = run.get("config", {})
        if args.grid is not None and cfg.get("grid_size") != args.grid:
            continue
        if args.scenario and run.get("scenario") != args.scenario:
            continue
        if args.patience and not cfg.get("use_patience"):
            continue
        rows.append(row_for(run))

    if not rows:
        print("No runs matched the filters.")
        return

    print_table(rows)
    print(f"\n{len(rows)} run(s) shown (of {len(runs)} total).")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"CSV written: {args.csv}")


if __name__ == "__main__":
    main()
