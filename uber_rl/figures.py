"""
figures.py — Generate every figure used in the dissertation as a vector PDF.

Run:
    python figures.py            # generate all figures into figures/
    python figures.py --png      # also emit PNG copies (for quick preview)

Design:
  - One function per figure, named fig_<n>_<slug>().
  - Schematic figures (MDP loop, demand life cycle, observation layout, reward
    flow) are drawn with matplotlib primitives, so no external drawing tool is
    needed.
  - Data-driven figures (viability, fleet, ablation, patience) read the
    committed results/metrics/*.json so they always reflect the locked numbers.
  - The environment grid is a purpose-built static schematic (not the animation).

All outputs go to figures/ as <name>.pdf (and optionally .png).
"""

import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle, RegularPolygon
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

# Consistent palette across the dissertation
C = {
    "people":    "#185FA5",
    "parcels":   "#0F6E56",
    "mixed":     "#993556",
    "random":    "#B4B2A9",
    "greedy":    "#E8963E",
    "ppo":       "#993556",
    "uber":      "#2C2C2A",
    "passenger": "#185FA5",
    "pass_dest": "#85B7EB",
    "locker":    "#0F6E56",
    "dropoff":   "#5DCAA5",
    "traffic2":  "#F0D27B",
    "traffic3":  "#E8963E",
    "box":       "#DCE6F0",
    "box_edge":  "#5A7A9A",
    "accent":    "#993556",
}

_EMIT_PNG = False


def save(fig, name):
    path_pdf = os.path.join(OUT_DIR, name + ".pdf")
    fig.savefig(path_pdf, bbox_inches="tight")
    if _EMIT_PNG:
        fig.savefig(os.path.join(OUT_DIR, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  saved {path_pdf}")


# ---------------------------------------------------------------------------
# Metrics loading (for data-driven figures)
# ---------------------------------------------------------------------------

def _latest(scenario, flat=False, patience=None):
    """Return the most recent metrics dict matching the filters, or None."""
    best = None
    for path in glob.glob("results/metrics/*.json"):
        try:
            d = json.load(open(path))
        except (json.JSONDecodeError, OSError):
            continue
        if d.get("scenario") != scenario:
            continue
        cfg = d.get("config", {})
        if cfg.get("grid_size") != 10 or cfg.get("num_parcels") != 2:
            continue
        if bool(cfg.get("use_flat_penalty", False)) != flat:
            continue
        if patience is not None and bool(cfg.get("use_patience", False)) != patience:
            continue
        ts = d.get("timestamp", "")
        if best is None or ts > best.get("timestamp", ""):
            best = d
    return best


def _val(d, group, key, default=None):
    return (d or {}).get(group, {}).get(key, default)


# ===========================================================================
# CHAPTER 4 — SCHEMATICS
# ===========================================================================

def fig_mdp_loop():
    """Fig 4.1 — Agent-environment interaction loop of the MDP."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                    fc=fc, ec=C["box_edge"], lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12)

    box(0.6, 2.0, 3.2, 1.2, "Agent\n(PPO policy)", C["box"])
    box(6.2, 2.0, 3.2, 1.2, "Environment\n(city grid)", "#E7E0D6")

    # action arrow (top)
    ax.add_patch(FancyArrowPatch((3.8, 3.0), (6.2, 3.0),
                 arrowstyle="-|>", mutation_scale=18, lw=1.6, color=C["accent"]))
    ax.text(5.0, 3.35, r"action $a_t$ (move)", ha="center", fontsize=10)

    # state + reward arrow (bottom)
    ax.add_patch(FancyArrowPatch((6.2, 2.2), (3.8, 2.2),
                 arrowstyle="-|>", mutation_scale=18, lw=1.6, color=C["box_edge"]))
    ax.text(5.0, 1.5, r"state $s_{t+1}$,  reward $r_{t+1}$", ha="center", fontsize=10)

    ax.text(5.0, 4.5, "Markov Decision Process", ha="center",
            fontsize=12, fontweight="bold")
    save(fig, "fig_mdp_loop")


def fig_env_grid():
    """Fig 4.2 — Purpose-built static snapshot of the environment."""
    N = 10
    fig, ax = plt.subplots(figsize=(6.2, 6.2))

    # traffic corridors at index 4 and 9 (range(4, N, 5))
    avenue_idx = list(range(4, N, 5))
    for c in range(N):
        for r in range(N):
            t = 1
            if c in avenue_idx:
                t = 3
            if r in avenue_idx:
                t = max(t, 2)
            if t == 3:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1,
                             fc=C["traffic3"], alpha=0.45, ec="none", zorder=0))
            elif t == 2:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1,
                             fc=C["traffic2"], alpha=0.45, ec="none", zorder=0))

    for i in range(N + 1):
        ax.axhline(i - 0.5, color="#DEDEDE", lw=0.7, zorder=1)
        ax.axvline(i - 0.5, color="#DEDEDE", lw=0.7, zorder=1)

    def marker(col, row, kind, label):
        if kind == "uber":
            ax.add_patch(RegularPolygon((col, row), numVertices=6, radius=0.42,
                         color=C["uber"], zorder=4))
            ax.text(col, row, "U", ha="center", va="center", color="white",
                    fontsize=11, fontweight="bold", zorder=5)
        elif kind == "P":
            ax.add_patch(Circle((col, row), 0.38, color=C["passenger"], zorder=3))
            ax.text(col, row, "P", ha="center", va="center", color="white",
                    fontsize=10, fontweight="bold", zorder=4)
        elif kind == "X":
            ax.add_patch(Circle((col, row), 0.38, color=C["pass_dest"], zorder=3))
            ax.text(col, row, "X", ha="center", va="center", color="white",
                    fontsize=10, fontweight="bold", zorder=4)
        elif kind == "L":
            ax.add_patch(Rectangle((col - 0.38, row - 0.38), 0.76, 0.76,
                         color=C["locker"], zorder=3))
            ax.text(col, row, "L", ha="center", va="center", color="white",
                    fontsize=10, fontweight="bold", zorder=4)
        elif kind == "D":
            ax.add_patch(Rectangle((col - 0.38, row - 0.38), 0.76, 0.76,
                         color=C["dropoff"], zorder=3))
            ax.text(col, row, "D", ha="center", va="center", color="white",
                    fontsize=10, fontweight="bold", zorder=4)

    # a representative scene
    marker(2, 7, "uber", "")
    marker(1, 2, "P", "")
    marker(7, 8, "X", "")
    marker(5, 1, "L", "")
    marker(8, 4, "D", "")
    marker(3, 5, "L", "")
    marker(6, 6, "D", "")

    ax.set_xlim(-0.5, N - 0.5); ax.set_ylim(-0.5, N - 0.5)
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.tick_params(length=0)

    legend = [
        Line2D([0], [0], marker="h", color="w", markerfacecolor=C["uber"], markersize=12, label="U  vehicle"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["passenger"], markersize=11, label="P  passenger origin"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["pass_dest"], markersize=11, label="X  passenger destination"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C["locker"], markersize=11, label="L  parcel locker (origin)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C["dropoff"], markersize=11, label="D  parcel dropoff"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C["traffic3"], markersize=11, label="avenue (traffic x3)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C["traffic2"], markersize=11, label="cross-street (traffic x2)"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.03),
              ncol=2, frameon=False, fontsize=9)
    save(fig, "fig_env_grid")


def fig_demand_lifecycle():
    """Fig 4.3 — Demand life cycle and slot recycling."""
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.axis("off")

    states = ["Empty\nslot", "Waiting\n(origin)", "On board", "Delivered", "Slot\nreleased"]
    xs = [0.5, 3.0, 5.5, 8.0, 10.3]
    w = 1.8
    for x, s in zip(xs, states):
        fc = C["box"] if s not in ("Delivered",) else C["dropoff"]
        ax.add_patch(FancyBboxPatch((x, 1.4), w, 1.2, boxstyle="round,pad=0.08",
                                    fc=fc, ec=C["box_edge"], lw=1.3))
        ax.text(x + w / 2, 2.0, s, ha="center", va="center", fontsize=9.5)

    labels = ["spawn\n(prob.)", "collect", "deliver", ""]
    for i in range(4):
        x0 = xs[i] + w
        x1 = xs[i + 1]
        ax.add_patch(FancyArrowPatch((x0, 2.0), (x1, 2.0), arrowstyle="-|>",
                     mutation_scale=14, lw=1.4, color=C["accent"]))
        if labels[i]:
            ax.text((x0 + x1) / 2, 2.45, labels[i], ha="center", fontsize=8.5)

    # recycling arrow from released back to empty
    ax.add_patch(FancyArrowPatch((11.2, 1.4), (1.4, 1.4),
                 connectionstyle="arc3,rad=0.35", arrowstyle="-|>",
                 mutation_scale=14, lw=1.4, color=C["box_edge"], ls="--"))
    ax.text(6.3, 0.35, "slot recycled — available to spawn new demand",
            ha="center", fontsize=9, color=C["box_edge"])
    save(fig, "fig_demand_lifecycle")


def fig_observation_layout():
    """Fig 4.4 — Composition of the 130-dimension observation vector."""
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.set_xlim(0, 130); ax.set_ylim(0, 3); ax.axis("off")

    blocks = [
        ("Vehicle\nposition", 0, 2, "#C9D9EC"),
        ("Passenger slot 1", 2, 7, "#9EC4E6"),
        ("Passenger slot 2", 9, 7, "#9EC4E6"),
        ("Parcel slot 1", 16, 7, "#9AD2BE"),
        ("Parcel slot 2", 23, 7, "#9AD2BE"),
        ("Traffic grid (10 x 10 flattened)", 30, 100, "#F0D9A6"),
    ]
    for label, start, size, fc in blocks:
        ax.add_patch(Rectangle((start, 1.0), size, 1.2, fc=fc, ec=C["box_edge"], lw=1.2))
        ax.text(start + size / 2, 1.6, label, ha="center", va="center",
                fontsize=8.5 if size > 4 else 7.5, rotation=0 if size > 4 else 90)
        ax.text(start + size / 2, 0.7, f"{size}", ha="center", va="center", fontsize=8)

    ax.annotate("", xy=(130, 2.55), xytext=(0, 2.55),
                arrowprops=dict(arrowstyle="<->", color="#666"))
    ax.text(65, 2.75, "130 dimensions (baseline)  /  +4 with patience urgency = 134",
            ha="center", fontsize=9)
    ax.text(9, 0.2, "per slot: origin(2) + destination(2) + active(1) + onboard(1) + delivered(1)  [+ urgency(1)]",
            ha="left", fontsize=8, color="#444")
    save(fig, "fig_observation_layout")


def fig_reward_flow():
    """Fig 4.5 — Per-step reward computation flow."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.5); ax.axis("off")

    def box(x, y, w, h, text, fc, fs=9.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                    fc=fc, ec=C["box_edge"], lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    box(0.4, 5.0, 2.4, 1.0, "Step taken", "#E7E0D6")

    # delivery branch
    box(3.6, 5.2, 4.0, 1.0, "Delivery this step?\n+20 passenger / +15 parcel", C["dropoff"])
    # penalty branch by load
    box(0.2, 2.8, 3.2, 1.4,
        "Load state\nempty: -0.40\nparcel: -0.20\npassenger: -0.10", C["box"])
    box(4.0, 3.0, 2.6, 1.0, r"$\times$ traffic" + "\nmultiplier (1-3)", "#F0D9A6")
    # expiry branch
    box(7.2, 2.8, 4.4, 1.4,
        "Expiry (if patience on)\npassenger cancel: -10\nparcel expire: -5", "#E9C9D2")

    box(4.2, 0.5, 3.6, 1.0, r"Total reward $R(s_t,a_t)$", C["accent"], fs=10)
    ax.texts[-1].set_color("white")

    arrows = [
        ((1.6, 5.0), (1.6, 4.2)),     # step -> load
        ((1.8, 2.8), (4.6, 1.5)),     # load -> total
        ((5.3, 3.0), (5.6, 1.5)),     # traffic -> total (via)
        ((5.6, 5.2), (6.0, 1.5)),     # delivery -> total
        ((9.0, 2.8), (7.2, 1.5)),     # expiry -> total
        ((3.4, 3.5), (4.0, 3.5)),     # load -> traffic
    ]
    for (x0, y0), (x1, y1) in arrows:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                     mutation_scale=13, lw=1.3, color="#777"))
    save(fig, "fig_reward_flow")


# ===========================================================================
# CHAPTER 5 — DATA-DRIVEN
# ===========================================================================

def fig_reward_regimes():
    """Fig 5.x — The three behavioural regimes from the deterministic sweep."""
    # Verified values from the article (regime aggregates).
    regimes = {
        "Passenger-shielding": dict(dpax=198.0, dpar=69.2, color="#C44E52"),
        "Parcel-hoarding":     dict(dpax=5.0,   dpar=181.8, color="#E8963E"),
        "Balanced co-modal":   dict(dpax=0.6,   dpar=82.3, color="#0F6E56"),
    }
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for name, r in regimes.items():
        ax.scatter(r["dpax"], r["dpar"], s=220, color=r["color"],
                   edgecolor="black", lw=1, label=name, zorder=3)
    ax.set_xlabel("Passenger detour (\\% extra distance)")
    ax.set_ylabel("Parcel detour (\\% extra distance)")
    ax.set_title("Behavioural regimes induced by the reward")
    ax.axhline(0, color="#ccc", lw=0.6); ax.axvline(0, color="#ccc", lw=0.6)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    save(fig, "fig_reward_regimes")


def fig_viability_returns():
    """Fig 5.x — Mean return: Random/Greedy/PPO across scenarios."""
    scen = ["people", "parcels", "mixed"]
    rnd, grd, ppo, rnd_s, grd_s, ppo_s = [], [], [], [], [], []
    for s in scen:
        d = _latest(s, flat=False, patience=False)
        ev = d["eval_summary"]; rb = d["random_baseline"]
        ppo.append(ev["mean_reward"]); ppo_s.append(ev["std_reward"])
        rnd.append(rb["mean_reward"]); rnd_s.append(rb["std_reward"])
        # greedy not in JSON; pulled from significance report
    # greedy means from significance_report
    sr = json.load(open("results/stats/significance_report.json"))
    for s in scen:
        key = f"{s}_ppo_vs_greedy"
        grd.append(sr[key]["mean_b"]); grd_s.append(sr[key]["std_b"])

    x = np.arange(len(scen)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(x - w, rnd, w, yerr=rnd_s, capsize=4, label="Random", color=C["random"])
    ax.bar(x,     grd, w, yerr=grd_s, capsize=4, label="Greedy", color=C["greedy"])
    ax.bar(x + w, ppo, w, yerr=ppo_s, capsize=4, label="PPO",    color=C["mixed"])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in scen])
    ax.set_ylabel("Mean episodic return")
    ax.set_title("PPO versus baselines across scenarios")
    ax.legend(frameon=False)
    save(fig, "fig_viability_returns")


def fig_fleet_comparison():
    """Fig 5.x — Mixed (1 vehicle) vs Dedicated (2 vehicles)."""
    people = _latest("people", patience=False)
    parcels = _latest("parcels", patience=False)
    mixed = _latest("mixed", flat=False, patience=False)

    m_eco = mixed["economic_metrics"]; m_dom = mixed["domain_metrics"]
    pe_eco = people["economic_metrics"]; pa_eco = parcels["economic_metrics"]
    pe_dom = people["domain_metrics"]; pa_dom = parcels["domain_metrics"]

    mixed_total = m_eco["mean_total_deliveries_per_shift"]
    ded_total = pe_eco["mean_total_deliveries_per_shift"] + pa_eco["mean_total_deliveries_per_shift"]
    mixed_empty = m_dom["mean_empty_driving_ratio"] * 100
    ded_empty = (pe_dom["mean_empty_driving_ratio"] + pa_dom["mean_empty_driving_ratio"]) / 2 * 100
    mixed_emis = m_eco["mean_emissions_per_delivery"]
    ded_emis = ((pe_eco["mean_distance_per_shift"] + pa_eco["mean_distance_per_shift"]) /
                ded_total)
    mixed_profit = m_eco["mean_profit_per_shift"]
    ded_profit = pe_eco["mean_profit_per_shift"] + pa_eco["mean_profit_per_shift"]

    panels = [
        ("Deliveries per vehicle", mixed_total, ded_total / 2),
        ("Empty-driving ratio (\\%)", mixed_empty, ded_empty),
        ("Emissions per delivery", mixed_emis, ded_emis),
        ("Profit per vehicle", mixed_profit, ded_profit / 2),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
    for ax, (title, mv, dv) in zip(axes, panels):
        ax.bar(["Mixed", "Dedicated"], [mv, dv],
               color=[C["mixed"], C["random"]], width=0.6)
        ax.set_title(title, fontsize=10)
        for i, v in enumerate([mv, dv]):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.margins(y=0.2)
    fig.suptitle("One mixed vehicle versus a dedicated two-vehicle fleet", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "fig_fleet_comparison")


def fig_ablation_tiered_flat():
    """Fig 5.x — Tiered vs flat penalty: behavioural metrics.

    Tiered from JSON; flat values are the locked ablation numbers. If a flat
    JSON becomes available it is used automatically.
    """
    tiered = _latest("mixed", flat=False, patience=False)
    flat = _latest("mixed", flat=True, patience=False)
    td = tiered["domain_metrics"]

    if flat is not None:
        fd = flat["domain_metrics"]
        flat_vals = dict(
            parcel_detour=fd["mean_parcel_detour_pct"],
            empty=fd["mean_empty_driving_ratio"] * 100,
            wait=fd["mean_passenger_wait_steps"],
            comb=fd["delivery_rate_combined"] * 100,
        )
    else:
        # Locked ablation numbers (see VERIFICATION_CHECKLIST.md).
        flat_vals = dict(parcel_detour=190.0, empty=35.7, wait=16.3, comb=80.0)

    metrics = [
        ("Parcel detour (\\%)", td["mean_parcel_detour_pct"], flat_vals["parcel_detour"]),
        ("Empty driving (\\%)", td["mean_empty_driving_ratio"] * 100, flat_vals["empty"]),
        ("Passenger wait", td["mean_passenger_wait_steps"], flat_vals["wait"]),
        ("Combined delivery (\\%)", td["delivery_rate_combined"] * 100, flat_vals["comb"]),
    ]
    labels = [m[0] for m in metrics]
    tvals = [m[1] for m in metrics]
    fvals = [m[2] for m in metrics]
    x = np.arange(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(x - w / 2, tvals, w, label="Tiered penalty", color=C["mixed"])
    ax.bar(x + w / 2, fvals, w, label="Flat penalty", color=C["greedy"])
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Effect of removing the load-conditioned reward gradient")
    ax.legend(frameon=False)
    for i, (t, f) in enumerate(zip(tvals, fvals)):
        ax.text(i - w / 2, t, f"{t:.0f}" if t > 5 else f"{t:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, f, f"{f:.0f}" if f > 5 else f"{f:.1f}", ha="center", va="bottom", fontsize=8)
    save(fig, "fig_ablation_tiered_flat")


def fig_patience_journey():
    """Fig 5.x — Parcel delivery rate and detour across patience iterations."""
    # Ordered, verified runs (see VERIFICATION_CHECKLIST.md).
    runs = [
        ("Baseline\n(off)",        68.5, 302),
        ("carry40\nexp-8",         31.9, 655),
        ("carry60\nexp-8",         29.9, 946),
        ("locker50\nexp-2",        22.2, 2026),
        ("locker50\nexp-5",        67.6, 601),
        ("+stay",                  13.0, 2203),
        ("final\npax30/c80",       28.1, 1329),
        ("variant\npax50/c80",     30.7, 1346),
    ]
    labels = [r[0] for r in runs]
    rate = [r[1] for r in runs]
    detour = [r[2] for r in runs]
    x = np.arange(len(runs))

    fig, ax1 = plt.subplots(figsize=(9.5, 4.4))
    ax2 = ax1.twinx()
    b = ax1.bar(x, rate, color=C["parcels"], alpha=0.8, width=0.6,
                label="Parcel delivery rate")
    l, = ax2.plot(x, detour, color=C["accent"], marker="o", lw=2,
                  label="Parcel detour")
    ax1.set_ylabel("Parcel delivery rate (\\%)", color=C["parcels"])
    ax2.set_ylabel("Parcel detour (\\% extra)", color=C["accent"])
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_title("Parcel performance across the patience design iterations")
    ax1.set_ylim(0, 80)
    lines = [b, l]
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=False)
    fig.tight_layout()
    save(fig, "fig_patience_journey")


# ===========================================================================
# Runner
# ===========================================================================

ALL_FIGS = [
    fig_mdp_loop,
    fig_env_grid,
    fig_demand_lifecycle,
    fig_observation_layout,
    fig_reward_flow,
    fig_reward_regimes,
    fig_viability_returns,
    fig_fleet_comparison,
    fig_ablation_tiered_flat,
    fig_patience_journey,
]


def main():
    global _EMIT_PNG
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true", help="also emit PNG copies")
    ap.add_argument("--only", help="comma-separated function names to run")
    args = ap.parse_args()
    _EMIT_PNG = args.png

    figs = ALL_FIGS
    if args.only:
        wanted = set(args.only.split(","))
        figs = [f for f in ALL_FIGS if f.__name__ in wanted]

    print(f"Generating {len(figs)} figure(s) into {OUT_DIR}/ ...")
    for f in figs:
        try:
            f()
        except Exception as e:
            print(f"  [!] {f.__name__} failed: {e}")
    print("Done.")


if __name__ == "__main__":
    main()
