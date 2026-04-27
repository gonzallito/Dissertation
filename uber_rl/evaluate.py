import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env.manhattan_env import ManhattanEnv
from metrics import (compute_domain_metrics, load_tb_metrics,
                     save_metrics, print_metrics, make_run_tag)
import config
import os

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------------------
# Manhattan distance helper
# ---------------------------------------------------------------------------

def manhattan(pos_a: np.ndarray, pos_b: np.ndarray) -> int:
    return int(abs(pos_a[0] - pos_b[0]) + abs(pos_a[1] - pos_b[1]))

# ---------------------------------------------------------------------------
# Run one episode and collect full history
# ---------------------------------------------------------------------------

def run_episode_detailed(env, model=None, seed=None) -> dict:
    if seed is not None:
        obs, _ = env.reset(seed=seed)
    else:
        obs, _ = env.reset()
    done = False

    # per-passenger tracking
    pass_wait      = [0] * env.num_passengers    # steps waiting for pickup
    pass_carry     = [0] * env.num_passengers    # steps carrying passenger
    pass_optimal   = [0] * env.num_passengers    # optimal carry steps
    pass_picked    = [False] * env.num_passengers

    # per-parcel tracking
    parc_carry     = [0] * env.num_parcels
    parc_optimal   = [0] * env.num_parcels
    parc_picked    = [False] * env.num_parcels

    empty_steps    = 0
    total_reward   = 0
    steps          = 0

    # record optimal distances at pickup moment
    for i, p in enumerate(env.passengers):
        pass_optimal[i] = manhattan(p.origin, p.destination)
    for i, par in enumerate(env.parcels):
        parc_optimal[i] = manhattan(par.origin, par.destination)

    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        steps        += 1
        done          = terminated or truncated

        # --- empty driving ---
        passenger_onboard = any(p.onboard for p in env.passengers)
        parcel_onboard    = any(par.onboard for par in env.parcels)
        if not passenger_onboard and not parcel_onboard:
            empty_steps += 1

        # --- passenger wait and carry steps ---
        for i, p in enumerate(env.passengers):
            if not p.onboard and not p.delivered:
                pass_wait[i] += 1
            if p.onboard:
                pass_carry[i]  += 1
                pass_picked[i]  = True

        # --- parcel carry steps ---
        for i, par in enumerate(env.parcels):
            if par.onboard:
                parc_carry[i]  += 1
                parc_picked[i]  = True

    # --- detour factors (only for delivered entities) ---
    pass_detours = []
    for i, p in enumerate(env.passengers):
        if p.delivered and pass_optimal[i] > 0:
            pass_detours.append(pass_carry[i] / pass_optimal[i])

    parc_detours = []
    for i, par in enumerate(env.parcels):
        if par.delivered and parc_optimal[i] > 0:
            parc_detours.append(parc_carry[i] / parc_optimal[i])

    return {
        "total_reward":             total_reward,
        "steps":                    steps,
        "empty_steps":              empty_steps,
        "passengers_delivered":     sum(p.delivered   for p in env.passengers),
        "parcels_delivered":        sum(par.delivered for par in env.parcels),
        "passenger_wait_steps":     pass_wait,
        "passenger_detour_factors": pass_detours,
        "parcel_detour_factors":    parc_detours,
    }

# ---------------------------------------------------------------------------
# Evaluate trained model
# ---------------------------------------------------------------------------

def evaluate_scenario(scenario: str, n_episodes: int = 100) -> dict:
    config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
    model_path = f"models/{scenario}/{config_tag}/final_model"
    print(f"  Loading: {model_path}")

    if not os.path.exists(model_path + ".zip"):
        raise ValueError(
            f"No model found at {model_path}.zip — "
            f"train this scenario with the current config first."
        )

    model = PPO.load(model_path)
    env   = ManhattanEnv(scenario=scenario)
    
    model = PPO.load(model_path)

    # validate obs space matches current config
    expected_obs = env.observation_space.shape[0]
    model_obs    = model.observation_space.shape[0]
    if expected_obs != model_obs:
        raise ValueError(
            f"Config mismatch for '{scenario}': "
            f"env expects obs size {expected_obs} "
            f"but model has {model_obs}. "
            f"Retrain the model with the current config."
        )

    histories = []
    for ep in range(n_episodes):
        h = run_episode_detailed(env, model=model, seed=ep)
        histories.append(h)

    env.close()

    rewards    = [h["total_reward"] for h in histories]
    ep_lengths = [h["steps"]        for h in histories]

    eval_summary = {
        "mean_reward":    float(np.mean(rewards)),
        "std_reward":     float(np.std(rewards)),
        "mean_ep_length": float(np.mean(ep_lengths)),
        "n_episodes":     n_episodes,
    }

    print(f"\n--- {scenario.upper()} (PPO) ---")
    print(f"  Mean reward:         {eval_summary['mean_reward']:.2f} "
          f"+/- {eval_summary['std_reward']:.2f}")
    print(f"  Mean episode length: {eval_summary['mean_ep_length']:.1f} steps")
    print(f"  Passengers delivered:"
          f"{np.mean([h['passengers_delivered'] for h in histories]):.2f}"
          f" / {config.NUM_PASSENGERS}")
    print(f"  Parcels delivered:   "
          f"{np.mean([h['parcels_delivered'] for h in histories]):.2f}"
          f" / {config.NUM_PARCELS}")

    return histories, eval_summary

# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------

def random_baseline(scenario: str, n_episodes: int = 100) -> dict:
    env      = ManhattanEnv(scenario=scenario)
    histories = []

    for _ in range(n_episodes):
        h = run_episode_detailed(env, model=None)
        histories.append(h)

    env.close()

    rewards    = [h["total_reward"] for h in histories]
    ep_lengths = [h["steps"]        for h in histories]

    return {
        "mean_reward":    float(np.mean(rewards)),
        "std_reward":     float(np.std(rewards)),
        "mean_ep_length": float(np.mean(ep_lengths)),
        "histories":      histories,
    }

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_results(all_results: dict, all_baselines: dict):
    scenarios = list(all_results.keys())
    colors    = {"people": "#185FA5", "parcels": "#0F6E56", "mixed": "#993556"}

    # --- Plot 1: mean reward comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("PPO vs Random Baseline — Mean Reward per Scenario", fontsize=13)

    for i, scenario in enumerate(scenarios):
        ax    = axes[i]
        _, eval_summary = all_results[scenario]
        ppo_r = eval_summary["mean_reward"]
        ppo_s = eval_summary["std_reward"]
        rnd_r = all_baselines[scenario]["mean_reward"]
        rnd_s = all_baselines[scenario]["std_reward"]

        ax.bar(["Random", "PPO"], [rnd_r, ppo_r],
               yerr=[rnd_s, ppo_s],
               color=["#B4B2A9", colors[scenario]],
               capsize=6, width=0.5)
        ax.set_title(scenario.capitalize())
        ax.set_ylabel("Mean reward")
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylim(
            min(rnd_r - rnd_s, ppo_r - ppo_s) - 5,
            max(rnd_r + rnd_s, ppo_r + ppo_s) + 5
        )

    plt.tight_layout()
    plt.savefig("results/plots/reward_comparison.png", dpi=150)
    plt.show()
    print("Saved: results/plots/reward_comparison.png")

    # --- Plot 2: reward distribution boxplot ---
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Reward Distribution — PPO vs Random", fontsize=13)

    data   = []
    labels = []
    cols   = []
    for scenario in scenarios:
        rnd_rewards = [h["total_reward"]
                       for h in all_baselines[scenario]["histories"]]
        ppo_rewards = [h["total_reward"]
                       for h in all_results[scenario][0]]
        data.extend([rnd_rewards, ppo_rewards])
        labels.extend([f"{scenario}\nrandom", f"{scenario}\nPPO"])
        cols.extend(["#B4B2A9", colors[scenario]])

    bp = ax.boxplot(data, labels=labels,
                    patch_artist=True, medianprops={"color": "white"})
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Episode reward")
    plt.tight_layout()
    plt.savefig("results/plots/reward_distribution.png", dpi=150)
    plt.show()
    print("Saved: results/plots/reward_distribution.png")

    # --- Plot 3: domain metrics comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Domain Metrics — PPO", fontsize=13)

    domain_data = {s: compute_domain_metrics(None, all_results[s][0])
                   for s in scenarios}

    # delivery rate
    ax = axes[0]
    x  = np.arange(len(scenarios))
    w  = 0.35
    ax.bar(x - w/2,
           [domain_data[s]["delivery_rate_passengers"] * 100 for s in scenarios],
           w, label="Passengers", color=[colors[s] for s in scenarios], alpha=0.9)
    ax.bar(x + w/2,
           [domain_data[s]["delivery_rate_parcels"] * 100 for s in scenarios],
           w, label="Parcels", color=[colors[s] for s in scenarios], alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in scenarios])
    ax.set_ylabel("Delivery rate (%)")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.set_title("Delivery rate")

    # empty driving ratio
    ax = axes[1]
    ax.bar([s.capitalize() for s in scenarios],
           [domain_data[s]["mean_empty_driving_ratio"] * 100 for s in scenarios],
           color=[colors[s] for s in scenarios])
    ax.set_ylabel("Empty driving (%)")
    ax.set_title("Empty driving ratio")

    # detour factor
    ax = axes[2]
    
    # Extract data and replace None with 0 for plotting
    pass_detours = [domain_data[s]["mean_passenger_detour_pct"] for s in scenarios]
    parc_detours = [domain_data[s]["mean_parcel_detour_pct"] for s in scenarios]
    
    pass_detours = [p if p is not None else 0 for p in pass_detours]
    parc_detours = [p if p is not None else 0 for p in parc_detours]
    
    ax.bar(x - w/2,
           pass_detours,
           w, label="Passengers", color=[colors[s] for s in scenarios], alpha=0.9)
    ax.bar(x + w/2,
           parc_detours,
           w, label="Parcels", color=[colors[s] for s in scenarios], alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in scenarios])
    ax.set_ylabel("Extra steps (%)")
    ax.set_title("Detour factor")
    ax.legend()

    plt.tight_layout()
    plt.savefig("results/plots/domain_metrics.png", dpi=150)
    plt.show()
    print("Saved: results/plots/domain_metrics.png")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary_table(all_results: dict, all_baselines: dict):
    print("\n" + "="*65)
    print(f"{'Scenario':<10} {'Policy':<10} {'Mean Reward':>12} "
          f"{'Std':>8} {'Ep Length':>10}")
    print("-"*65)
    for scenario in all_results:
        b             = all_baselines[scenario]
        _, eval_summ  = all_results[scenario]
        print(f"{scenario:<10} {'Random':<10} "
              f"{b['mean_reward']:>12.2f} "
              f"{b['std_reward']:>8.2f} "
              f"{b['mean_ep_length']:>10.1f}")
        print(f"{scenario:<10} {'PPO':<10} "
              f"{eval_summ['mean_reward']:>12.2f} "
              f"{eval_summ['std_reward']:>8.2f} "
              f"{eval_summ['mean_ep_length']:>10.1f}")
        print("-"*65)
    print("="*65)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    scenarios = [
        #config.SCENARIO_PEOPLE,
        #config.SCENARIO_PARCELS,
        config.SCENARIO_MIXED,
    ]

    print("Evaluating trained models...")
    all_results   = {}
    all_baselines = {}

    for scenario in scenarios:
        # random baseline
        all_baselines[scenario] = random_baseline(scenario, n_episodes=1000)

        # PPO evaluation
        histories, eval_summary = evaluate_scenario(scenario, n_episodes=1000)
        all_results[scenario]   = (histories, eval_summary)

        # compute all metrics
        domain    = compute_domain_metrics(None, histories)
        config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
        algorithm  = load_tb_metrics(scenario, config_tag=config_tag)
        run_tag   = make_run_tag(scenario)

        # print to terminal
        print_metrics(domain, algorithm,
                      all_baselines[scenario], eval_summary)

        # save to JSON
        save_metrics(
            run_tag      = run_tag,
            scenario     = scenario,
            domain       = domain,
            algorithm    = algorithm,
            random_baseline = {
                "mean_reward": all_baselines[scenario]["mean_reward"],
                "std_reward":  all_baselines[scenario]["std_reward"],
            },
            eval_summary = eval_summary,
        )

    print_summary_table(all_results, all_baselines)
    plot_results(all_results, all_baselines)