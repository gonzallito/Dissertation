"""
Generates publication-quality figures for the reward-shaping ablation paper.

Reads:   uber_rl/results/reward_search/all_results.json
Writes:  paper/figures/*.pdf
"""
import json
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ---------------------------------------------------------------------------
# Style — IEEE single-column friendly
# ---------------------------------------------------------------------------
rcParams.update({
    "font.family":      "serif",
    "font.size":        9,
    "axes.titlesize":   9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

PAPER_DIR  = Path(__file__).resolve().parent
FIG_DIR    = PAPER_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True, parents=True)

DATA_PATH  = PAPER_DIR.parent / "uber_rl" / "results" / "reward_search" / "all_results.json"
RESULTS    = json.load(open(DATA_PATH))

# ---------------------------------------------------------------------------
# Regime classification (the analytical contribution of the paper)
# ---------------------------------------------------------------------------
def classify_regime(r):
    p = r["params"]
    pa = p["reward_step_passenger"]
    po = p["reward_step_parcel_only"]
    e  = p["reward_step_empty"]
    pass_det = r["mean_passenger_detour_pct"] or 0
    parc_det = r["mean_parcel_detour_pct"]    or 0

    # Define regimes by behavioral signature (data-driven thresholds)
    if pass_det > 100 and parc_det > 100:
        return "Dual exploit"
    if pass_det > 100:
        return "Passenger-shielding"
    if parc_det > 100:
        return "Parcel-hoarding"
    return "Balanced co-modal"

REGIME_COLORS = {
    "Balanced co-modal":   "#0F6E56",
    "Passenger-shielding": "#185FA5",
    "Parcel-hoarding":     "#993556",
    "Dual exploit":        "#7A4FB5",
}
REGIME_MARKERS = {
    "Balanced co-modal":   "o",
    "Passenger-shielding": "s",
    "Parcel-hoarding":     "D",
    "Dual exploit":        "^",
}

for r in RESULTS:
    r["regime"] = classify_regime(r)

# ---------------------------------------------------------------------------
# Figure 1 — Reward landscape: 3-variable grid (single column)
# ---------------------------------------------------------------------------
def fig_reward_landscape():
    """3x3 grid of single-row heatmaps showing mean reward across the
    full 3D step-penalty cube."""
    empty_vals  = sorted(set(r["params"]["reward_step_empty"]      for r in RESULTS))
    pass_vals   = sorted(set(r["params"]["reward_step_passenger"]  for r in RESULTS))
    parc_vals   = sorted(set(r["params"]["reward_step_parcel_only"] for r in RESULTS))

    metric = "mean_reward"
    all_vals = [r[metric] for r in RESULTS if r[metric] is not None]
    vmin, vmax = min(all_vals), max(all_vals)

    fig, axes = plt.subplots(len(empty_vals), len(pass_vals),
                             figsize=(3.45, 3.0), squeeze=False,
                             sharex=True, sharey=True)

    for ri, ev in enumerate(empty_vals):
        for ci, pv in enumerate(pass_vals):
            ax = axes[ri][ci]
            row = []
            for parv in parc_vals:
                m = [r[metric] for r in RESULTS
                     if r["params"]["reward_step_empty"]      == ev
                     and r["params"]["reward_step_passenger"]  == pv
                     and r["params"]["reward_step_parcel_only"] == parv]
                row.append(m[0] if m else np.nan)

            mat = np.array(row).reshape(1, -1)
            im = ax.imshow(mat, aspect="auto", cmap="RdYlGn",
                           vmin=vmin, vmax=vmax)

            for xi, val in enumerate(row):
                if not np.isnan(val):
                    ax.text(xi, 0, f"{val:.1f}", ha="center", va="center",
                            fontsize=7, color="black")

            ax.set_xticks(range(len(parc_vals)))
            ax.set_xticklabels([f"{v:.2f}" for v in parc_vals], fontsize=6)
            ax.set_yticks([])
            if ri == len(empty_vals) - 1:
                ax.set_xlabel(r"$p_{parcel}$", fontsize=7)
            if ci == 0:
                ax.set_ylabel(rf"$p_{{empty}}={ev:.2f}$", fontsize=7)
            if ri == 0:
                ax.set_title(rf"$p_{{pass}}={pv:.2f}$", fontsize=7, pad=2)

    fig.subplots_adjust(left=0.13, right=0.86, top=0.88, bottom=0.14,
                        hspace=0.5, wspace=0.18)
    cax = fig.add_axes([0.88, 0.20, 0.02, 0.6])
    plt.colorbar(im, cax=cax, label="Mean reward")
    cax.tick_params(labelsize=6)
    cax.yaxis.label.set_size(7)

    out = FIG_DIR / "fig_reward_landscape.pdf"
    plt.savefig(out)
    plt.close()
    print("Saved", out)

# ---------------------------------------------------------------------------
# Figure 2 — Behavioral regimes: passenger detour and parcel detour grids
# ---------------------------------------------------------------------------
def fig_regime_grids():
    """Two stacked panels: passenger detour and parcel detour, each as
    a 3x3 grid over (p_empty rows, p_pass cols, p_parcel x-axis)."""
    empty_vals = sorted(set(r["params"]["reward_step_empty"]      for r in RESULTS))
    pass_vals  = sorted(set(r["params"]["reward_step_passenger"]  for r in RESULTS))
    parc_vals  = sorted(set(r["params"]["reward_step_parcel_only"] for r in RESULTS))

    metrics = [
        ("mean_passenger_detour_pct", "Passenger detour (\\%)"),
        ("mean_parcel_detour_pct",    "Parcel detour (\\%)"),
    ]

    for metric, title in metrics:
        all_vals = [r[metric] for r in RESULTS if r[metric] is not None]
        vmin, vmax = 0, max(all_vals)

        fig, axes = plt.subplots(len(empty_vals), len(pass_vals),
                                 figsize=(3.45, 3.0), squeeze=False,
                                 sharex=True, sharey=True)

        for ri, ev in enumerate(empty_vals):
            for ci, pv in enumerate(pass_vals):
                ax = axes[ri][ci]
                row = []
                for parv in parc_vals:
                    m = [r[metric] for r in RESULTS
                         if r["params"]["reward_step_empty"]       == ev
                         and r["params"]["reward_step_passenger"]   == pv
                         and r["params"]["reward_step_parcel_only"] == parv]
                    row.append(m[0] if (m and m[0] is not None) else np.nan)

                mat = np.array(row).reshape(1, -1)
                im = ax.imshow(mat, aspect="auto", cmap="RdYlGn_r",
                               vmin=vmin, vmax=vmax)

                for xi, val in enumerate(row):
                    if not np.isnan(val):
                        col = "white" if val > vmax * 0.55 else "black"
                        ax.text(xi, 0, f"{val:.0f}", ha="center", va="center",
                                fontsize=7, color=col)

                ax.set_xticks(range(len(parc_vals)))
                ax.set_xticklabels([f"{v:.2f}" for v in parc_vals], fontsize=6)
                ax.set_yticks([])
                if ri == len(empty_vals) - 1:
                    ax.set_xlabel(r"$p_{parcel}$", fontsize=7)
                if ci == 0:
                    ax.set_ylabel(rf"$p_{{empty}}={ev:.2f}$", fontsize=7)
                if ri == 0:
                    ax.set_title(rf"$p_{{pass}}={pv:.2f}$", fontsize=7, pad=2)

        fig.subplots_adjust(left=0.13, right=0.86, top=0.88, bottom=0.14,
                            hspace=0.5, wspace=0.18)
        cax = fig.add_axes([0.88, 0.20, 0.02, 0.6])
        plt.colorbar(im, cax=cax, label=title)
        cax.tick_params(labelsize=6)
        cax.yaxis.label.set_size(7)

        out = FIG_DIR / f"fig_{metric}.pdf"
        plt.savefig(out)
        plt.close()
        print("Saved", out)

# ---------------------------------------------------------------------------
# Figure 3 — Reward / behavior decoupling: reward vs raw detour metrics
# ---------------------------------------------------------------------------
def _spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rk_a = np.argsort(np.argsort(a))
    rk_b = np.argsort(np.argsort(b))
    n = len(a)
    return 1 - 6 * np.sum((rk_a - rk_b) ** 2) / (n * (n**2 - 1))

def fig_reward_behavior_decoupling():
    """Two-panel scatter: mean reward vs passenger detour and vs parcel
    detour. Both panels colour points by regime. Each panel reports its
    own Spearman rank correlation."""
    rewards = np.array([r["mean_reward"]                       for r in RESULTS])
    pass_d  = np.array([r["mean_passenger_detour_pct"] or 0    for r in RESULTS])
    parc_d  = np.array([r["mean_parcel_detour_pct"]    or 0    for r in RESULTS])
    regimes = [r["regime"] for r in RESULTS]

    rho_pax = _spearman(rewards, pass_d)
    rho_par = _spearman(rewards, parc_d)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)

    for ax, ydata, ylabel, rho in [
        (axes[0], pass_d, "Passenger detour (\\%)", rho_pax),
        (axes[1], parc_d, "Parcel detour (\\%)",    rho_par),
    ]:
        plotted = set()
        for r, y, reg in zip(rewards, ydata, regimes):
            kwargs = dict(s=30, alpha=0.85, edgecolor="black", linewidth=0.4,
                          color=REGIME_COLORS[reg], marker=REGIME_MARKERS[reg])
            if reg not in plotted:
                kwargs["label"] = reg
                plotted.add(reg)
            ax.scatter(r, y, **kwargs)

        ax.set_xlabel("Mean reward (training objective)")
        ax.set_ylabel(ylabel)
        ax.set_title(rf"Spearman $\rho={rho:+.2f}$")
        ax.grid(True, alpha=0.25, linewidth=0.5)

    # shared legend below
    handles = []
    seen = set()
    for r in RESULTS:
        if r["regime"] not in seen:
            handles.append(plt.Line2D([0], [0], marker=REGIME_MARKERS[r["regime"]],
                                      color="white",
                                      markerfacecolor=REGIME_COLORS[r["regime"]],
                                      markeredgecolor="black", markersize=6,
                                      label=r["regime"]))
            seen.add(r["regime"])
    fig.legend(handles=handles, loc="lower center",
               ncol=len(handles), frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.26, wspace=0.30)

    out = FIG_DIR / "fig_reward_behavior_decoupling.pdf"
    plt.savefig(out)
    plt.close()
    print("Saved", out)
    return rho_pax, rho_par

# ---------------------------------------------------------------------------
# Figure 4 — Detour signature plot: pass detour vs parcel detour, colored by regime
# ---------------------------------------------------------------------------
def fig_detour_signature():
    pass_d  = np.array([r["mean_passenger_detour_pct"] or 0 for r in RESULTS])
    parc_d  = np.array([r["mean_parcel_detour_pct"]    or 0 for r in RESULTS])
    rewards = np.array([r["mean_reward"] for r in RESULTS])
    regimes = [r["regime"] for r in RESULTS]

    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    plotted = set()
    
    # Normalize rewards between 0 and 1 to create a clean scaling factor
    rew_min = rewards.min()
    rew_max = rewards.max()
    # Avoid division by zero if all rewards are identical
    rew_range = (rew_max - rew_min) if rew_max != rew_min else 1.0

    for pd_, ld_, reg, rw in zip(pass_d, parc_d, regimes, rewards):
        # Calculate a normalized scale (0.0 to 1.0)
        norm_rw = (rw - rew_min) / rew_range
        
        # Square the normalized reward to make size differences highly prominent
        # Base size is 12, max size adds up to +80 area points
        marker_size = 12 + (norm_rw ** 2) * 80

        kwargs = dict(s=marker_size,
                      alpha=0.85, edgecolor="black", linewidth=0.4,
                      color=REGIME_COLORS[reg], 
                      marker=REGIME_MARKERS[reg])
        if reg not in plotted:
            kwargs["label"] = reg
            plotted.add(reg)
        ax.scatter(pd_, ld_, **kwargs)

    # ax.axhline(100, color="gray", linewidth=0.5, linestyle="--")
    # ax.axvline(100, color="gray", linewidth=0.5, linestyle="--")
    # ax.text(101, ax.get_ylim()[1] * 0.95, "100\\% detour",
    #         fontsize=6, color="gray", va="top")

    ax.set_xlabel("Passenger detour (%)")
    ax.set_ylabel("Parcel detour (%)")
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.9)

    out = FIG_DIR / "fig_detour_signature.pdf"
    plt.savefig(out)
    plt.close()
    print("Saved", out)

# (fig_top_comparison removed — replaced by Table~\ref{tab:top} in the paper.)

# ---------------------------------------------------------------------------
# Figure 6 — Environment schematic
# ---------------------------------------------------------------------------
def fig_env_schematic():
    """A small illustrative panel of the 10x10 grid with one Uber, two
    passengers, two parcels, plus the load-state legend."""
    rng = np.random.default_rng(7)
    coords = []
    while len(coords) < 9:  # uber + 2 px origins + 2 px dests + 2 pl origins + 2 pl dests
        c = tuple(rng.integers(0, 10, size=2))
        if c not in coords:
            coords.append(c)

    uber           = coords[0]
    pax_origins    = coords[1:3]
    pax_dests      = coords[3:5]
    parcel_origins = coords[5:7]
    parcel_dests   = coords[7:9]

    fig, ax = plt.subplots(figsize=(3.45, 3.45))
    # grid
    for i in range(11):
        ax.plot([i, i], [0, 10], color="lightgray", linewidth=0.5, zorder=0)
        ax.plot([0, 10], [i, i], color="lightgray", linewidth=0.5, zorder=0)

    def cell(c, color, marker, label, size=110, edge="black"):
        ax.scatter(c[1] + 0.5, c[0] + 0.5, s=size, marker=marker,
                   color=color, edgecolor=edge, linewidth=0.7, zorder=3, label=label)

    cell(uber, "#222222", "s", "Vehicle", size=140)

    seen = set()
    for o, d in zip(pax_origins, pax_dests):
        cell(o, "#185FA5", "o", None if "pax_o" in seen else "Passenger origin")
        seen.add("pax_o")
        cell(d, "#185FA5", "X", None if "pax_d" in seen else "Passenger destination")
        seen.add("pax_d")
        ax.annotate("", xy=(d[1]+0.5, d[0]+0.5), xytext=(o[1]+0.5, o[0]+0.5),
                    arrowprops=dict(arrowstyle="->", color="#185FA5",
                                    lw=0.6, alpha=0.5))
    for o, d in zip(parcel_origins, parcel_dests):
        cell(o, "#0F6E56", "o", None if "par_o" in seen else "Parcel origin")
        seen.add("par_o")
        cell(d, "#0F6E56", "X", None if "par_d" in seen else "Parcel destination")
        seen.add("par_d")
        ax.annotate("", xy=(d[1]+0.5, d[0]+0.5), xytext=(o[1]+0.5, o[0]+0.5),
                    arrowprops=dict(arrowstyle="->", color="#0F6E56",
                                    lw=0.6, alpha=0.5))

    ax.set_xlim(0, 10); ax.set_ylim(10, 0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ["top", "right", "bottom", "left"]:
        ax.spines[s].set_color("gray")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=3, fontsize=6.5, frameon=False, columnspacing=0.8)
    fig.subplots_adjust(bottom=0.18, top=0.96, left=0.04, right=0.96)
    out = FIG_DIR / "fig_env_schematic.pdf"
    plt.savefig(out)
    plt.close()
    print("Saved", out)

# ---------------------------------------------------------------------------
# Helpful CSV/text dumps for the LaTeX table
# ---------------------------------------------------------------------------
def dump_summary_tables():
    out_top    = PAPER_DIR / "table_top_by_reward.txt"
    out_bot    = PAPER_DIR / "table_top_by_composite.txt"
    by_rew = sorted(RESULTS, key=lambda r: r["mean_reward"], reverse=True)
    rng = (0, len(by_rew))

    def line(r):
        p = r["params"]
        return (f"{p['reward_step_empty']:>5.2f} "
                f"{p['reward_step_parcel_only']:>5.2f} "
                f"{p['reward_step_passenger']:>5.2f} | "
                f"R={r['mean_reward']:>5.2f}+-{r['seed_std_reward']:.2f} "
                f"PaxDR={r['delivery_rate_passengers']*100:>5.1f}% "
                f"ParDR={r['delivery_rate_parcels']*100:>5.1f}% "
                f"Emp={r['mean_empty_driving_ratio']*100:>5.1f}% "
                f"PassDet={r['mean_passenger_detour_pct'] or 0:>6.1f}% "
                f"ParDet={r['mean_parcel_detour_pct']    or 0:>6.1f}% "
                f"[{r['regime']}]")

    with open(out_top, "w") as f:
        f.write("All combinations sorted by mean reward (descending)\n\n")
        f.write("p_empty p_parc p_pass | metrics ...\n")
        f.write("-" * 100 + "\n")
        for r in by_rew:
            f.write(line(r) + "\n")
    print("Saved", out_top)

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loaded {len(RESULTS)} combinations from {DATA_PATH.name}")
    print("Regime counts:")
    from collections import Counter
    for k, v in Counter(r["regime"] for r in RESULTS).most_common():
        print(f"  {k:>22s}: {v}")
    print()

    fig_env_schematic()
    fig_reward_landscape()
    fig_regime_grids()
    rho_pax, rho_par = fig_reward_behavior_decoupling()
    fig_detour_signature()
    dump_summary_tables()
    print(f"\nSpearman rho (reward, passenger detour) = {rho_pax:+.3f}")
    print(f"Spearman rho (reward, parcel detour)    = {rho_par:+.3f}")
