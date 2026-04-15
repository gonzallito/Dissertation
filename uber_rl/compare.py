import json
import os
import glob
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

os.makedirs("results/plots/comparisons", exist_ok=True)

# ---------------------------------------------------------------------------
# Load all JSON metric files
# ---------------------------------------------------------------------------

def load_all_metrics(metrics_dir: str = "results/metrics") -> list:
    files = glob.glob(os.path.join(metrics_dir, "*.json"))
    runs  = []
    for f in sorted(files):
        with open(f) as fp:
            data = json.load(fp)
        # parse timestamp from run_tag for chronological sorting
        try:
            ts_str = "_".join(data["run_tag"].split("_")[-2:])
            data["_dt"] = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
        except Exception:
            data["_dt"] = datetime.min
        runs.append(data)
    runs.sort(key=lambda x: x["_dt"])
    return runs

# ---------------------------------------------------------------------------
# Group runs by config tag and scenario
# ---------------------------------------------------------------------------

def group_runs(runs: list) -> dict:
    """
    Returns:
        {
            "g6_p1_par1": {
                "people":  [run, run, ...],
                "parcels": [run, run, ...],
                "mixed":   [run, run, ...],
            },
            "g6_p2_par2": { ... },
        }
    """
    groups = {}
    for run in runs:
        cfg = run["config"]
        tag = (f"g{cfg['grid_size']}_"
               f"p{cfg['num_passengers']}_"
               f"par{cfg['num_parcels']}")
        scenario = run["scenario"]
        if tag not in groups:
            groups[tag] = {}
        if scenario not in groups[tag]:
            groups[tag][scenario] = []
        groups[tag][scenario].append(run)
    return groups

# ---------------------------------------------------------------------------
# Print summary table for a config group
# ---------------------------------------------------------------------------

def print_group_table(config_tag: str, scenarios: dict):
    print(f"\n{'='*70}")
    print(f"  Config: {config_tag}")
    print(f"{'='*70}")
    print(f"{'Scenario':<10} {'Run':<5} {'Timestamp':<20} "
          f"{'PPO Reward':>12} {'Std':>8} "
          f"{'Pass Del':>9} {'Parc Del':>9} "
          f"{'Ep Len':>8} {'Conv Step':>12}")
    print("-"*70)

    for scenario, runs in scenarios.items():
        for i, run in enumerate(runs):
            es   = run["eval_summary"]
            dm   = run["domain_metrics"]
            am   = run.get("algorithm_metrics", {})
            ts   = run["timestamp"][:16].replace("T", " ")
            conv = am.get("steps_to_convergence")
            conv_str = f"{conv:,}" if conv else "N/A"

            print(f"{scenario:<10} #{i+1:<4} {ts:<20} "
                  f"{es['mean_reward']:>12.2f} "
                  f"{es['std_reward']:>8.2f} "
                  f"{dm['delivery_rate_passengers']*100:>8.1f}% "
                  f"{dm['delivery_rate_parcels']*100:>8.1f}% "
                  f"{es['mean_ep_length']:>8.1f} "
                  f"{conv_str:>12}")
        print("-"*70)

# ---------------------------------------------------------------------------
# Plot 1: Chronological reward progression (same config, same scenario)
# ---------------------------------------------------------------------------

def plot_chronological(groups: dict):
    colors = {
        "people":  "#185FA5",
        "parcels": "#0F6E56",
        "mixed":   "#993556"
    }

    for config_tag, scenarios in groups.items():
        # only plot if any scenario has more than 1 run
        if not any(len(runs) > 1 for runs in scenarios.values()):
            continue

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle(f"Reward progression over runs — {config_tag}", fontsize=13)

        for ax, scenario in zip(axes, ["people", "parcels", "mixed"]):
            runs = scenarios.get(scenario, [])
            if not runs:
                ax.set_visible(False)
                continue

            x       = list(range(1, len(runs) + 1))
            rewards = [r["eval_summary"]["mean_reward"] for r in runs]
            stds    = [r["eval_summary"]["std_reward"]   for r in runs]
            rnd     = [r["random_baseline"]["mean_reward"] for r in runs]

            ax.plot(x, rewards, marker="o", color=colors[scenario],
                    linewidth=2, label="PPO", zorder=3)
            ax.fill_between(x,
                            [r - s for r, s in zip(rewards, stds)],
                            [r + s for r, s in zip(rewards, stds)],
                            alpha=0.15, color=colors[scenario])
            ax.plot(x, rnd, marker="s", color="#B4B2A9",
                    linewidth=1.5, linestyle="--", label="Random")
            ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
            ax.set_title(scenario.capitalize())
            ax.set_xlabel("Run number")
            ax.set_ylabel("Mean reward")
            ax.set_xticks(x)
            ax.legend(fontsize=8)

        plt.tight_layout()
        fname = f"results/plots/comparisons/chronological_{config_tag}.png"
        plt.savefig(fname, dpi=150)
        plt.show()
        print(f"Saved: {fname}")

# ---------------------------------------------------------------------------
# Plot 2: Domain metrics across configs (scalability)
# ---------------------------------------------------------------------------

def plot_scalability(groups: dict):
    if len(groups) < 2:
        print("  [!] Need at least 2 different configs for scalability plot.")
        return

    colors = {
        "people":  "#185FA5",
        "parcels": "#0F6E56",
        "mixed":   "#993556"
    }
    scenarios = ["people", "parcels", "mixed"]

    # use the most recent run per config per scenario
    config_tags = sorted(groups.keys())

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("Scalability — domain metrics across configs", fontsize=13)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    metrics_to_plot = [
        ("eval_summary",  "mean_reward",                  "Mean reward",           False),
        ("eval_summary",  "std_reward",                   "Reward std dev",         False),
        ("domain_metrics","delivery_rate_passengers",     "Passenger delivery (%)", True),
        ("domain_metrics","delivery_rate_parcels",        "Parcel delivery (%)",    True),
        ("domain_metrics","mean_empty_driving_ratio",     "Empty driving ratio (%)",True),
        ("domain_metrics","mean_episode_length",          "Mean episode length",    False),
    ]

    for idx, (section, key, label, as_pct) in enumerate(metrics_to_plot):
        ax  = fig.add_subplot(gs[idx // 3, idx % 3])
        x   = np.arange(len(config_tags))
        w   = 0.25
        offsets = np.linspace(-(w * (len(scenarios)-1)/2),
                               (w * (len(scenarios)-1)/2),
                               len(scenarios))

        for j, scenario in enumerate(scenarios):
            vals = []
            for cfg_tag in config_tags:
                runs = groups[cfg_tag].get(scenario, [])
                if runs:
                    latest = runs[-1]  # most recent run
                    v = latest[section][key]
                    vals.append(v * 100 if as_pct and v is not None else v)
                else:
                    vals.append(None)

            # filter None
            valid_x    = [x[i] + offsets[j] for i, v in enumerate(vals) if v is not None]
            valid_vals = [v for v in vals if v is not None]

            ax.bar(valid_x, valid_vals, width=w,
                   color=colors[scenario], alpha=0.85,
                   label=scenario.capitalize())

        ax.set_title(label, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(config_tags, fontsize=7, rotation=15)
        ax.axhline(0, color="black", linewidth=0.4, linestyle=":")
        if idx == 0:
            ax.legend(fontsize=7)

    fname = "results/plots/comparisons/scalability.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")

# ---------------------------------------------------------------------------
# Plot 3: Algorithm metrics across configs
# ---------------------------------------------------------------------------

def plot_algorithm_metrics(groups: dict):
    colors = {
        "people":  "#185FA5",
        "parcels": "#0F6E56",
        "mixed":   "#993556"
    }
    scenarios   = ["people", "parcels", "mixed"]
    config_tags = sorted(groups.keys())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Algorithm metrics across configs", fontsize=13)

    am_metrics = [
        ("steps_to_convergence", "Steps to convergence (90% threshold)"),
        ("final_explained_variance", "Final explained variance"),
        ("final_entropy", "Final entropy"),
    ]

    for ax, (key, label) in zip(axes, am_metrics):
        x       = np.arange(len(config_tags))
        w       = 0.25
        offsets = np.linspace(-(w * (len(scenarios)-1)/2),
                               (w * (len(scenarios)-1)/2),
                               len(scenarios))

        for j, scenario in enumerate(scenarios):
            vals = []
            for cfg_tag in config_tags:
                runs = groups[cfg_tag].get(scenario, [])
                if runs:
                    am  = runs[-1].get("algorithm_metrics", {})
                    vals.append(am.get(key))
                else:
                    vals.append(None)

            valid_x    = [x[i] + offsets[j]
                          for i, v in enumerate(vals) if v is not None]
            valid_vals = [v for v in vals if v is not None]

            ax.bar(valid_x, valid_vals, width=w,
                   color=colors[scenario], alpha=0.85,
                   label=scenario.capitalize())

        ax.set_title(label, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(config_tags, fontsize=8, rotation=15)
        ax.axhline(0, color="black", linewidth=0.4, linestyle=":")
        ax.legend(fontsize=7)

    plt.tight_layout()
    fname = "results/plots/comparisons/algorithm_metrics.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")

# ---------------------------------------------------------------------------
# Plot 4: Side by side scenario comparison (latest run per config)
# ---------------------------------------------------------------------------

def plot_scenario_comparison(groups: dict):
    colors = {
        "people":  "#185FA5",
        "parcels": "#0F6E56",
        "mixed":   "#993556"
    }
    config_tags = sorted(groups.keys())
    scenarios   = ["people", "parcels", "mixed"]

    fig, axes = plt.subplots(len(config_tags), 3,
                              figsize=(15, 5 * len(config_tags)))
    if len(config_tags) == 1:
        axes = [axes]  # ensure 2D indexing

    fig.suptitle("Scenario comparison — latest run per config", fontsize=13)

    for row, cfg_tag in enumerate(config_tags):
        for col, scenario in enumerate(scenarios):
            ax   = axes[row][col]
            runs = groups[cfg_tag].get(scenario, [])

            if not runs:
                ax.set_visible(False)
                continue

            latest = runs[-1]
            dm     = latest["domain_metrics"]
            es     = latest["eval_summary"]
            rb     = latest["random_baseline"]

            # bar chart: PPO vs random reward
            ax.bar(["Random", "PPO"],
                   [rb["mean_reward"], es["mean_reward"]],
                   yerr=[rb["std_reward"], es["std_reward"]],
                   color=["#B4B2A9", colors[scenario]],
                   capsize=5, width=0.5)
            ax.axhline(0, color="black", linewidth=0.5, linestyle="--")

            pass_del = dm["delivery_rate_passengers"] * 100
            parc_del = dm["delivery_rate_parcels"]    * 100
            ep_len   = es["mean_ep_length"]

            ax.set_title(
                f"{cfg_tag} — {scenario}\n"
                f"Pass: {pass_del:.0f}%  Parc: {parc_del:.0f}%  "
                f"Ep: {ep_len:.0f} steps",
                fontsize=8
            )
            ax.set_ylabel("Mean reward")

    plt.tight_layout()
    fname = "results/plots/comparisons/scenario_comparison.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")

# ---------------------------------------------------------------------------
# Print full dissertation-ready summary
# ---------------------------------------------------------------------------

def print_dissertation_summary(groups: dict):
    print("\n" + "="*70)
    print("  DISSERTATION SUMMARY — ALL RUNS")
    print("="*70)

    for cfg_tag, scenarios in sorted(groups.items()):
        print_group_table(cfg_tag, scenarios)

    print("\n  KEY FINDINGS")
    print("-"*70)

    for cfg_tag, scenarios in sorted(groups.items()):
        print(f"\n  [{cfg_tag}]")
        for scenario, runs in scenarios.items():
            if not runs:
                continue
            latest = runs[-1]
            es     = latest["eval_summary"]
            dm     = latest["domain_metrics"]
            rb     = latest["random_baseline"]
            am     = latest.get("algorithm_metrics", {})
            improvement = es["mean_reward"] - rb["mean_reward"]
            conv        = am.get("steps_to_convergence")

            print(f"  {scenario:<10} | "
                  f"reward: {es['mean_reward']:>7.2f} ± {es['std_reward']:.2f} | "
                  f"vs random: {improvement:>+7.2f} | "
                  f"pass: {dm['delivery_rate_passengers']*100:.0f}% | "
                  f"parc: {dm['delivery_rate_parcels']*100:.0f}% | "
                  f"conv: {f'{conv:,}' if conv else 'N/A'}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading all metric files...")
    runs   = load_all_metrics()
    groups = group_runs(runs)

    print(f"Found {len(runs)} runs across {len(groups)} config(s): "
          f"{', '.join(sorted(groups.keys()))}")

    # summary table
    print_dissertation_summary(groups)

    # chronological plots (within same config)
    print("\nGenerating chronological plots...")
    plot_chronological(groups)

    # scalability plots (across configs)
    print("\nGenerating scalability plots...")
    plot_scalability(groups)

    # algorithm metrics
    print("\nGenerating algorithm metrics plots...")
    plot_algorithm_metrics(groups)

    # scenario comparison
    print("\nGenerating scenario comparison plots...")
    plot_scenario_comparison(groups)

    print("\nAll done. Check results/plots/comparisons/")