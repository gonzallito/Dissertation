import os
import sys
import json
import itertools
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.vec_env import SubprocVecEnv


# ensure correct working directory
if not os.path.basename(os.getcwd()) == "uber_rl":
    print("[!] Please run from inside the 'uber_rl' directory.")
    sys.exit(1)

import config
from env.manhattan_env import ManhattanEnv
from evaluate import run_episode_detailed
from metrics import compute_domain_metrics, save_metrics

os.makedirs("results/reward_search", exist_ok=True)
os.makedirs("results/reward_search/models", exist_ok=True)
os.makedirs("results/reward_search/plots",  exist_ok=True)

# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------

SEARCH_SPACE = {
    "reward_step_empty":          [-0.35, -0.4, -0.45],
    "reward_step_parcel_only":    [-0.15, -0.2, -0.25],
    "reward_step_passenger":      [-0.05, -0.1, -0.15],
    "reward_passenger_delivered": [20],
    "reward_parcel_delivered":    [10],
}

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TIMESTEPS  = 25_000_000
N_EVAL_EPS = 1000        # per seed — total across 3 seeds = 3000 episodes
N_SEEDS    = 3           # number of independent training seeds
SEEDS      = [42, 123, 777]  # fixed seeds for reproducibility
SCENARIO   = config.SCENARIO_MIXED

# ---------------------------------------------------------------------------
# Generate valid combinations
# ---------------------------------------------------------------------------

def generate_combinations() -> list:
    keys   = list(SEARCH_SPACE.keys())
    values = list(SEARCH_SPACE.values())
    all_combos = list(itertools.product(*values))

    valid = []
    for combo in all_combos:
        params = dict(zip(keys, combo))

        # constraint 1: step penalties must be ordered
        # empty < parcel_only < passenger (all negative, so empty most negative)
        if not (params["reward_step_empty"]
                < params["reward_step_parcel_only"]
                < params["reward_step_passenger"]):
            continue

        # constraint 2: passenger delivery always worth more than parcel
        if not (params["reward_passenger_delivered"]
                > params["reward_parcel_delivered"]):
            continue

        valid.append(params)

    return valid

# ---------------------------------------------------------------------------
# Train one combination
# ---------------------------------------------------------------------------

def train_combo(params: dict, combo_id: str, seed: int = 42) -> str:

    # capture params locally for the lambda closure
    step_empty   = params["reward_step_empty"]
    step_parcel  = params["reward_step_parcel_only"]
    step_pass    = params["reward_step_passenger"]
    pass_reward  = params["reward_passenger_delivered"]
    parc_reward  = params["reward_parcel_delivered"]

    def make_env():
        # create env then patch rewards directly on the config
        # before environment uses them
        import config as cfg
        cfg.REWARD_STEP_EMPTY          = step_empty
        cfg.REWARD_STEP_PARCEL_ONLY    = step_parcel
        cfg.REWARD_STEP_PASSENGER      = step_pass
        cfg.REWARD_PASSENGER_DELIVERED = pass_reward
        cfg.REWARD_PARCEL_DELIVERED    = parc_reward
        return ManhattanEnv(scenario=SCENARIO)

    model_dir = f"results/reward_search/models/{combo_id}/seed{seed}"
    os.makedirs(model_dir, exist_ok=True)

    train_env = make_vec_env(
        make_env,
        n_envs=64,
        vec_env_cls=SubprocVecEnv,
        seed=seed
    )
    eval_env = ManhattanEnv(scenario=SCENARIO)

    stop_cb = StopTrainingOnRewardThreshold(
        reward_threshold=999,
        verbose=0
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=model_dir,
        eval_freq=5_000,
        n_eval_episodes=20,
        callback_on_new_best=stop_cb,
        verbose=0
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=1024,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        seed=seed,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        verbose=0,
        tensorboard_log=f"logs/tensorboard/reward_search/",
        device="cuda"
    )

    model.learn(
        total_timesteps=TIMESTEPS,
        callback=eval_cb,
        tb_log_name=f"{combo_id}_seed{seed}"
    )
    model.save(f"{model_dir}/final_model")

    train_env.close()
    eval_env.close()

    return model_dir

# ---------------------------------------------------------------------------
# Evaluate one combination
# ---------------------------------------------------------------------------

def evaluate_combo_seed(model_dir: str, params: dict, seed: int) -> dict:
    """Evaluate one trained model (one seed)."""
    model_path = f"{model_dir}/final_model"
    if not os.path.exists(model_path + ".zip"):
        model_path = f"{model_dir}/best_model"

    model = PPO.load(model_path)
    env   = ManhattanEnv(scenario=SCENARIO)

    histories = []
    for ep in range(N_EVAL_EPS):
        h = run_episode_detailed(env, model=model, seed=ep)
        histories.append(h)
    env.close()

    rewards    = [h["total_reward"] for h in histories]
    ep_lengths = [h["steps"]        for h in histories]
    domain     = compute_domain_metrics(None, histories)

    return {
        "seed":            seed,
        "mean_reward":     float(np.mean(rewards)),
        "std_reward":      float(np.std(rewards)),
        "mean_ep_length":  float(np.mean(ep_lengths)),
        "delivery_rate_passengers": domain["delivery_rate_passengers"],
        "delivery_rate_parcels":    domain["delivery_rate_parcels"],
        "delivery_rate_combined":   domain["delivery_rate_combined"],
        "mean_empty_driving_ratio": domain["mean_empty_driving_ratio"],
        "mean_passenger_detour_pct": domain["mean_passenger_detour_pct"],
        "mean_parcel_detour_pct":    domain["mean_parcel_detour_pct"],
    }
    
    
def aggregate_seeds(seed_results: list, params: dict) -> dict:
    """Aggregate metrics across multiple seeds into mean ± std."""
    def mean_of(key): 
        vals = [r[key] for r in seed_results if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    def std_of(key):
        vals = [r[key] for r in seed_results if r[key] is not None]
        return float(np.std(vals)) if vals else None

    return {
        # mean across seeds
        "mean_reward":               mean_of("mean_reward"),
        "std_reward":                mean_of("std_reward"),
        "mean_ep_length":            mean_of("mean_ep_length"),
        "delivery_rate_passengers":  mean_of("delivery_rate_passengers"),
        "delivery_rate_parcels":     mean_of("delivery_rate_parcels"),
        "delivery_rate_combined":    mean_of("delivery_rate_combined"),
        "mean_empty_driving_ratio":  mean_of("mean_empty_driving_ratio"),
        "mean_passenger_detour_pct": mean_of("mean_passenger_detour_pct"),
        "mean_parcel_detour_pct":    mean_of("mean_parcel_detour_pct"),

        # std across seeds — this is the key new metric
        "seed_std_reward":               std_of("mean_reward"),
        "seed_std_delivery_passengers":  std_of("delivery_rate_passengers"),
        "seed_std_delivery_parcels":     std_of("delivery_rate_parcels"),
        "seed_std_ep_length":            std_of("mean_ep_length"),
        "seed_std_empty_driving":        std_of("mean_empty_driving_ratio"),
        "seed_std_passenger_detour":     std_of("mean_passenger_detour_pct"),
        "seed_std_parcel_detour":        std_of("mean_parcel_detour_pct"),

        # metadata
        "n_seeds":       len(seed_results),
        "seeds_used":    [r["seed"] for r in seed_results],
        "seed_results":  seed_results,
        "params":        params,
    }

# ---------------------------------------------------------------------------
# Save all results to JSON
# ---------------------------------------------------------------------------

def save_search_results(all_results: list):
    fpath = "results/reward_search/all_results.json"
    with open(fpath, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved all results: {fpath}")
    return fpath

def load_search_results() -> list:
    fpath = "results/reward_search/all_results.json"
    if not os.path.exists(fpath):
        return []
    with open(fpath) as f:
        return json.load(f)

# ---------------------------------------------------------------------------
# Progress tracker — save after each combo so nothing is lost if interrupted
# ---------------------------------------------------------------------------

PROGRESS_FILE = "results/reward_search/progress.json"

def load_progress() -> dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"completed": [], "results": []}

def save_progress(progress: dict):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f, indent=2)

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_heatmap(all_results: list, x_key: str, y_key: str,
                 metric: str, title: str, fname: str):
    """Generic heatmap: x_key vs y_key, colored by metric."""

    x_vals = sorted(set(r["params"][x_key] for r in all_results))
    y_vals = sorted(set(r["params"][y_key] for r in all_results))

    matrix = np.full((len(y_vals), len(x_vals)), np.nan)

    for r in all_results:
        xi = x_vals.index(r["params"][x_key])
        yi = y_vals.index(r["params"][y_key])
        # if multiple runs hit same cell, take mean
        if np.isnan(matrix[yi, xi]):
            matrix[yi, xi] = r[metric]
        else:
            matrix[yi, xi] = (matrix[yi, xi] + r[metric]) / 2

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn",
                   vmin=np.nanmin(matrix), vmax=np.nanmax(matrix))

    ax.set_xticks(range(len(x_vals)))
    ax.set_yticks(range(len(y_vals)))
    ax.set_xticklabels([str(v) for v in x_vals])
    ax.set_yticklabels([str(v) for v in y_vals])
    ax.set_xlabel(x_key.replace("_", " "))
    ax.set_ylabel(y_key.replace("_", " "))
    ax.set_title(title, fontsize=12)

    # annotate cells
    for yi in range(len(y_vals)):
        for xi in range(len(x_vals)):
            val = matrix[yi, xi]
            if not np.isnan(val):
                ax.text(xi, yi, f"{val:.2f}",
                        ha="center", va="center",
                        fontsize=8,
                        color="black")

    plt.colorbar(im, ax=ax, label=metric.replace("_", " "))
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved: {fname}")

def plot_top_results(all_results: list, n: int = 10):
    """Bar chart of top N combinations by mean reward."""
    sorted_results = sorted(all_results,
                             key=lambda r: r["mean_reward"],
                             reverse=True)[:n]

    labels  = []
    rewards = []
    stds    = []
    pass_dr = []
    parc_dr = []

    for i, r in enumerate(sorted_results):
        p = r["params"]
        labels.append(
            f"#{i+1}\n"
            f"e={p['reward_step_empty']} "
            f"po={p['reward_step_parcel_only']} "
            f"pa={p['reward_step_passenger']}\n"
            f"PD={p['reward_passenger_delivered']} "
            f"PKD={p['reward_parcel_delivered']}"
        )
        rewards.append(r["mean_reward"])
        stds.append(r["std_reward"])
        pass_dr.append(r["delivery_rate_passengers"] * 100)
        parc_dr.append(r["delivery_rate_parcels"] * 100)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(f"Top {n} reward combinations — Mixed scenario", fontsize=13)

    # mean reward
    ax = axes[0]
    bars = ax.bar(range(len(labels)), rewards, yerr=stds,
                  color="#993556", capsize=4, alpha=0.85)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("Mean reward")
    ax.set_title("Mean reward (higher = better)")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")

    # delivery rates
    ax = axes[1]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, pass_dr, w, label="Passengers",
           color="#185FA5", alpha=0.85)
    ax.bar(x + w/2, parc_dr, w, label="Parcels",
           color="#0F6E56", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("Delivery rate (%)")
    ax.set_title("Delivery rates")
    ax.set_ylim(0, 110)
    ax.legend()

    plt.tight_layout()
    fname = "results/reward_search/plots/top_results.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved: {fname}")

def plot_all_heatmaps(all_results: list):
    """Generate heatmaps for the most informative parameter pairs."""
    pairs = [
        ("reward_step_empty",          "reward_step_passenger",
         "mean_reward",
         "Mean reward: empty penalty vs passenger penalty"),
        ("reward_passenger_delivered", "reward_parcel_delivered",
         "mean_reward",
         "Mean reward: passenger reward vs parcel reward"),
        ("reward_step_empty",          "reward_passenger_delivered",
         "delivery_rate_combined",
         "Combined delivery rate: empty penalty vs passenger reward"),
        ("reward_step_parcel_only",    "reward_parcel_delivered",
         "delivery_rate_parcels",
         "Parcel delivery rate: parcel penalty vs parcel reward"),
        ("reward_step_empty",          "reward_step_passenger",
         "delivery_rate_passengers",
         "Passenger delivery: empty penalty vs passenger penalty"),
        ("reward_passenger_delivered", "reward_parcel_delivered",
         "delivery_rate_combined",
         "Combined delivery: passenger reward vs parcel reward"),
    ]

    for x_key, y_key, metric, title in pairs:
        safe_title = title.replace(" ", "_").replace(":", "")[:50]
        fname = f"results/reward_search/plots/heatmap_{safe_title}.png"
        plot_heatmap(all_results, x_key, y_key, metric, title, fname)

def print_summary_table(all_results: list, top_n: int = 15):
    sorted_results = sorted(all_results,
                             key=lambda r: r["mean_reward"],
                             reverse=True)

    print("\n" + "="*110)
    print(f"  REWARD SEARCH — TOP {top_n} (sorted by mean reward, averaged over {N_SEEDS} seeds)")
    print("="*110)
    print(f"{'#':<4} {'Reward':>8} {'SeedStd':>9} "
          f"{'Pass%':>7} {'±':>5} {'Parc%':>7} {'±':>5} "
          f"{'EpLen':>7} {'StepE':>7} {'StepPO':>8} {'StepP':>7}")
    print("-"*110)

    for i, r in enumerate(sorted_results[:top_n]):
        p = r["params"]
        print(f"{i+1:<4} "
              f"{r['mean_reward']:>8.2f} "
              f"{r['seed_std_reward']:>9.2f} "
              f"{r['delivery_rate_passengers']*100:>6.1f}% "
              f"{r['seed_std_delivery_passengers']*100:>4.1f}% "
              f"{r['delivery_rate_parcels']*100:>6.1f}% "
              f"{r['seed_std_delivery_parcels']*100:>4.1f}% "
              f"{r['mean_ep_length']:>7.1f} "
              f"{p['reward_step_empty']:>7.2f} "
              f"{p['reward_step_parcel_only']:>8.2f} "
              f"{p['reward_step_passenger']:>7.2f}")

    print("="*110)



def plot_domain_metrics_top(all_results: list, n: int = 10):
    """Bar charts of domain metrics for top N combinations."""
    sorted_results = sorted(all_results,
                             key=lambda r: r["mean_reward"],
                             reverse=True)[:n]

    labels = []
    for i, r in enumerate(sorted_results):
        p = r["params"]
        labels.append(
            f"#{i+1}\n"
            f"e={p['reward_step_empty']} "
            f"po={p['reward_step_parcel_only']} "
            f"pa={p['reward_step_passenger']}\n"
            f"PD={p['reward_passenger_delivered']} "
            f"PKD={p['reward_parcel_delivered']}"
        )

    empty_ratios   = [r["mean_empty_driving_ratio"] * 100       for r in sorted_results]
    pass_detours   = [r["mean_passenger_detour_pct"]             for r in sorted_results]
    parc_detours   = [r["mean_parcel_detour_pct"]                for r in sorted_results]

    # replace None with 0 for plotting
    pass_detours = [v if v is not None else 0 for v in pass_detours]
    parc_detours = [v if v is not None else 0 for v in parc_detours]

    x   = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f"Domain metrics — top {n} combinations by reward", fontsize=13)

    # empty driving ratio
    ax = axes[0]
    ax.bar(x, empty_ratios, color="#993556", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("Empty driving (%)")
    ax.set_title("Empty driving ratio\n(lower = better)")
    ax.axhline(np.mean(empty_ratios), color="black",
               linewidth=1, linestyle="--", label="mean")
    ax.legend(fontsize=8)

    # passenger detour
    ax = axes[1]
    ax.bar(x, pass_detours, color="#185FA5", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("Extra steps (%)")
    ax.set_title("Passenger detour factor\n(lower = better)")
    ax.axhline(np.mean(pass_detours), color="black",
               linewidth=1, linestyle="--", label="mean")
    ax.legend(fontsize=8)

    # parcel detour
    ax = axes[2]
    ax.bar(x, parc_detours, color="#0F6E56", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("Extra steps (%)")
    ax.set_title("Parcel detour factor\n(lower = better)")
    ax.axhline(np.mean(parc_detours), color="black",
               linewidth=1, linestyle="--", label="mean")
    ax.legend(fontsize=8)

    plt.tight_layout()
    fname = "results/reward_search/plots/domain_metrics_top.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")


def plot_domain_heatmaps(all_results: list):
    """Heatmaps for domain metrics across parameter pairs."""
    pairs = [
        ("reward_step_empty", "reward_step_passenger",
         "mean_empty_driving_ratio",
         "Empty driving ratio: empty penalty vs passenger penalty"),
        ("reward_step_empty", "reward_step_parcel_only",
         "mean_empty_driving_ratio",
         "Empty driving ratio: empty penalty vs parcel penalty"),
        ("reward_passenger_delivered", "reward_parcel_delivered",
         "mean_empty_driving_ratio",
         "Empty driving ratio: passenger reward vs parcel reward"),
        ("reward_step_empty", "reward_step_passenger",
         "mean_passenger_detour_pct",
         "Passenger detour: empty penalty vs passenger penalty"),
        ("reward_step_empty", "reward_step_parcel_only",
        "mean_passenger_detour_pct",
        "Passenger detour: empty penalty vs parcel penalty"),
        ("reward_step_parcel_only", "reward_step_passenger",
        "mean_passenger_detour_pct",
        "Passenger detour: parcel penalty vs passenger penalty"),
        ("reward_passenger_delivered", "reward_parcel_delivered",
         "mean_passenger_detour_pct",
         "Passenger detour: passenger reward vs parcel reward"),
        ("reward_step_parcel_only", "reward_parcel_delivered",
         "mean_parcel_detour_pct",
         "Parcel detour: parcel penalty vs parcel reward"),
        ("reward_step_empty", "reward_parcel_delivered",
         "mean_parcel_detour_pct",
         "Parcel detour: empty penalty vs parcel reward"),
        ("reward_passenger_delivered", "reward_parcel_delivered",
         "mean_parcel_detour_pct",
         "Parcel detour: passenger reward vs parcel reward"),
    ]

    for x_key, y_key, metric, title in pairs:
        # for detour pct replace None with nan before heatmap
        cleaned = []
        for r in all_results:
            rc = dict(r)
            if rc.get(metric) is None:
                rc[metric] = float("nan")
            cleaned.append(rc)

        safe_title = title.replace(" ", "_").replace(":", "")[:50]
        fname = f"results/reward_search/plots/heatmap_domain_{safe_title}.png"
        plot_heatmap(cleaned, x_key, y_key, metric, title, fname)
    
    
def plot_3var_heatmap(all_results: list, metric: str, title: str, fname: str):
    """
    3-variable heatmap grid.
    Rows    = reward_step_empty values
    Columns = reward_step_passenger values
    Each cell = heatmap of reward_step_parcel_only (x) — but since parcel_only
    has only 3 values and must sit between empty and passenger, we show it
    as the x-axis of each subplot.
    Color = metric value.
    """
    empty_vals   = sorted(set(r["params"]["reward_step_empty"]       for r in all_results))
    pass_vals    = sorted(set(r["params"]["reward_step_passenger"]    for r in all_results))
    parcel_vals  = sorted(set(r["params"]["reward_step_parcel_only"]  for r in all_results))

    n_rows = len(empty_vals)
    n_cols = len(pass_vals)

    # global min/max for consistent color scale
    all_vals = []
    for r in all_results:
        v = r.get(metric)
        if v is not None and not np.isnan(float(v)):
            all_vals.append(float(v))
    vmin = min(all_vals) if all_vals else 0
    vmax = max(all_vals) if all_vals else 1

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(5 * n_cols, 4 * n_rows),
                              squeeze=False)
    fig.suptitle(title, fontsize=13, y=1.02)

    for ri, empty_v in enumerate(empty_vals):
        for ci, pass_v in enumerate(pass_vals):
            ax = axes[ri][ci]

            # filter results matching this empty + passenger combination
            subset = [r for r in all_results
                      if r["params"]["reward_step_empty"]    == empty_v
                      and r["params"]["reward_step_passenger"] == pass_v]

            # build 1D array indexed by parcel_only value
            row_vals = []
            for pv in parcel_vals:
                matches = [r for r in subset
                           if r["params"]["reward_step_parcel_only"] == pv]
                if matches:
                    v = matches[0].get(metric)
                    row_vals.append(float(v) if v is not None else np.nan)
                else:
                    row_vals.append(np.nan)

            # display as 1-row heatmap
            matrix = np.array(row_vals).reshape(1, -1)
            im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn",
                           vmin=vmin, vmax=vmax)

            # annotate values
            for xi, val in enumerate(row_vals):
                if not np.isnan(val):
                    ax.text(xi, 0, f"{val:.1f}",
                            ha="center", va="center",
                            fontsize=10, fontweight="bold",
                            color="black")

            ax.set_xticks(range(len(parcel_vals)))
            ax.set_xticklabels([str(v) for v in parcel_vals], fontsize=9)
            ax.set_yticks([])
            ax.set_xlabel("step parcel only", fontsize=8)

            # row and column labels on edges only
            if ci == 0:
                ax.set_ylabel(f"empty={empty_v}", fontsize=9,
                              rotation=0, labelpad=60, va="center")
            if ri == 0:
                ax.set_title(f"passenger={pass_v}", fontsize=10)

    # shared colorbar
    fig.subplots_adjust(right=0.88, hspace=0.4, wspace=0.3)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    sm = plt.cm.ScalarMappable(
        cmap="RdYlGn",
        norm=mcolors.Normalize(vmin=vmin, vmax=vmax)
    )
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax,
                 label=metric.replace("_", " "))

    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {fname}")
    
    
def plot_all_3var_heatmaps(all_results: list):
    metrics = [
        ("mean_passenger_detour_pct",
         "Passenger detour % — step penalties (green=low detour=better)"),
        ("mean_parcel_detour_pct",
         "Parcel detour % — step penalties (green=low detour=better)"),
        ("mean_empty_driving_ratio",
         "Empty driving ratio — step penalties (green=low empty=better)"),
    ]
    for metric, title in metrics:
        safe = metric[:30]
        fname = f"results/reward_search/plots/3var_{safe}.png"
        plot_3var_heatmap(all_results, metric, title, fname)
    
    
    
def print_normalized_ranking(all_results: list, top_n: int = 15):
    """
    Rank combinations by scale-independent metrics only.
    These are valid to compare across different reward configurations.
    """
    # compute a composite score from scale-independent metrics
    # higher delivery rate = better, lower episode length = better,
    # lower empty driving = better, lower parcel detour = better
    for r in all_results:
        pass_dr  = r["delivery_rate_passengers"]
        parc_dr  = r["delivery_rate_parcels"]
        ep_len   = r["mean_ep_length"]
        empty    = r["mean_empty_driving_ratio"]
        parc_det = r["mean_parcel_detour_pct"] or 0

        # normalize episode length — shorter is better
        # we invert and normalize roughly to 0-1 range
        # assuming ep_len range of 50-150 steps
        ep_score = max(0, (150 - ep_len) / 100)

        # normalize parcel detour — lower is better
        # assuming range 0-250%
        det_score = max(0, (250 - parc_det) / 250)

        # composite: delivery rates weighted most heavily
        r["_composite"] = (
            pass_dr  * 0.35 +   # passenger delivery — highest priority
            parc_dr  * 0.25 +   # parcel delivery
            ep_score * 0.20 +   # episode efficiency
            (1 - empty) * 0.10 +  # empty driving (inverted)
            det_score * 0.10    # parcel detour (inverted)
        )

    sorted_results = sorted(all_results,
                             key=lambda r: r["_composite"],
                             reverse=True)

    print("\n" + "="*100)
    print(f"  SCALE-INDEPENDENT RANKING — TOP {top_n}")
    print(f"  (reward values excluded — metrics valid across different reward configs)")
    print("="*100)
    print(f"{'#':<4} {'Score':>7} {'Pass%':>7} {'Parc%':>7} "
          f"{'EpLen':>7} {'Empty%':>7} {'ParcDet%':>9} "
          f"{'StepE':>7} {'StepPO':>8} {'StepP':>7}")
    print("-"*100)

    for i, r in enumerate(sorted_results[:top_n]):
        p = r["params"]
        parc_det = r["mean_parcel_detour_pct"]
        print(f"{i+1:<4} "
              f"{r['_composite']:>7.4f} "
              f"{r['delivery_rate_passengers']*100:>6.1f}% "
              f"{r['delivery_rate_parcels']*100:>6.1f}% "
              f"{r['mean_ep_length']:>7.1f} "
              f"{r['mean_empty_driving_ratio']*100:>6.1f}% "
              f"{parc_det if parc_det else 0:>8.1f}% "
              f"{p['reward_step_empty']:>7.2f} "
              f"{p['reward_step_parcel_only']:>8.2f} "
              f"{p['reward_step_passenger']:>7.2f}")

    print("="*100)

    best = sorted_results[0]
    print(f"\n  BEST BY SCALE-INDEPENDENT METRICS:")
    print(f"  Composite score:       {best['_composite']:.4f}")
    print(f"  Passenger delivery:    {best['delivery_rate_passengers']*100:.1f}%")
    print(f"  Parcel delivery:       {best['delivery_rate_parcels']*100:.1f}%")
    print(f"  Episode length:        {best['mean_ep_length']:.1f} steps")
    print(f"  Empty driving:         {best['mean_empty_driving_ratio']*100:.1f}%")
    print(f"  Parcel detour:         {best['mean_parcel_detour_pct']:.1f}%")
    print(f"  reward_step_empty:          {best['params']['reward_step_empty']}")
    print(f"  reward_step_parcel_only:    {best['params']['reward_step_parcel_only']}")
    print(f"  reward_step_passenger:      {best['params']['reward_step_passenger']}")
    
    
    
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    combos   = generate_combinations()
    progress = load_progress()
    completed = set(progress["completed"])

    total_runs = len(combos) * N_SEEDS
    done_runs  = len(completed)

    print(f"Reward search — MIXED scenario — {N_SEEDS} seeds per combo")
    print(f"Total valid combinations: {len(combos)}")
    print(f"Total training runs:      {total_runs}")
    print(f"Already completed:        {done_runs}")
    print(f"Remaining:                {total_runs - done_runs}")
    est_mins = (total_runs - done_runs) * 14 # 14 mins to run average
    print(f"Estimated time:           ~{est_mins//60}h {est_mins%60}m")
    print("\nStarting in 3 seconds...")
    import time; time.sleep(3)

    start_time = datetime.now()
    all_results = []

    for i, params in enumerate(combos):
        combo_id = (f"e{params['reward_step_empty']}_"
                    f"po{params['reward_step_parcel_only']}_"
                    f"pa{params['reward_step_passenger']}_"
                    f"PD{params['reward_passenger_delivered']}_"
                    f"PKD{params['reward_parcel_delivered']}")

        seed_results = []

        for seed in SEEDS:
            run_key = f"{combo_id}_seed{seed}"

            if run_key in completed:
                print(f"  Skipping (done): {run_key}")
                # reload from progress
                for r in progress["results"]:
                    if r.get("_run_key") == run_key:
                        seed_results.append(r)
                        break
                continue

            elapsed  = (datetime.now() - start_time).seconds // 60
            done_now = len(completed)
            eta_str  = ""
            if done_now > 0:
                mins_per    = elapsed / done_now
                remaining_n = total_runs - done_now
                eta_mins    = int(mins_per * remaining_n)
                eta_str     = f" | ETA ~{eta_mins//60}h {eta_mins%60}m"

            print(f"\n[combo {i+1}/{len(combos)}, seed {seed}]{eta_str}")
            print(f"  Training: {run_key}")

            try:
                model_dir  = train_combo(params, combo_id, seed=seed)
                seed_result = evaluate_combo_seed(model_dir, params, seed)
                seed_result["_run_key"] = run_key

                print(f"  reward: {seed_result['mean_reward']:.2f} ± "
                      f"{seed_result['std_reward']:.2f} | "
                      f"pass: {seed_result['delivery_rate_passengers']*100:.1f}% | "
                      f"parc: {seed_result['delivery_rate_parcels']*100:.1f}%")

                seed_results.append(seed_result)
                completed.add(run_key)
                progress["completed"].append(run_key)
                progress["results"].append(seed_result)
                save_progress(progress)

            except Exception as e:
                print(f"  [!] Failed: {e} — skipping")
                continue

        # aggregate across seeds if we have all of them
        if len(seed_results) == N_SEEDS:
            aggregated = aggregate_seeds(seed_results, params)
            all_results.append(aggregated)
            print(f"\n  [{combo_id}] AGGREGATED across {N_SEEDS} seeds:")
            print(f"  reward: {aggregated['mean_reward']:.2f} "
                  f"(seed std: {aggregated['seed_std_reward']:.2f})")
            print(f"  pass: {aggregated['delivery_rate_passengers']*100:.1f}% "
                  f"(±{aggregated['seed_std_delivery_passengers']*100:.1f}%)")
            print(f"  parc: {aggregated['delivery_rate_parcels']*100:.1f}% "
                  f"(±{aggregated['seed_std_delivery_parcels']*100:.1f}%)")

    save_search_results(all_results)

    print_summary_table(all_results)
    print_normalized_ranking(all_results)
    plot_top_results(all_results)
    plot_all_3var_heatmaps(all_results)

    total_mins = (datetime.now() - start_time).seconds // 60
    print(f"\nTotal time: {total_mins//60}h {total_mins%60}m")
    print("All done.")