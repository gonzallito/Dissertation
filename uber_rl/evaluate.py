import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env.manhattan_env import ManhattanEnv
from baselines import GreedyAgent
from metrics import (compute_domain_metrics, compute_economic_metrics,
                     load_tb_metrics, save_metrics, print_metrics, make_run_tag)
from stats import run_full_report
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
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    done = False

    # Dynamic tracking arrays
    completed_pass_waits = []
    completed_pass_carrys = []
    completed_pass_optimals = []

    completed_parc_waits = []
    completed_parc_carrys = []
    completed_parc_optimals = []

    empty_ticks    = 0
    total_reward   = 0
    num_moves      = 0   # count of agent decisions (each step = one grid move)

    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()

        # Track state BEFORE step
        prev_tick = env.current_step
        pass_was_onboard = [p.onboard for p in env.passengers]
        parc_was_onboard = [par.onboard for par in env.parcels]
        
        # Check if empty BEFORE step to attribute the upcoming ticks
        is_empty = not any(pass_was_onboard) and not any(parc_was_onboard)

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done          = terminated or truncated
        num_moves    += 1   # one grid-cell move per step

        # Calculate exactly how many ticks this step cost
        ticks_taken = env.current_step - prev_tick

        if is_empty:
            empty_ticks += ticks_taken

        # --- Track state AFTER step to detect dropoffs ---
        for i, p in enumerate(env.passengers):
            # If it was onboard, and now the slot is inactive, it was successfully delivered!
            if pass_was_onboard[i] and not p.is_active:
                completed_pass_waits.append(p.pickup_tick - p.spawn_tick)
                completed_pass_carrys.append(env.current_step - p.pickup_tick)
                completed_pass_optimals.append(manhattan(p.origin, p.destination))

        for i, par in enumerate(env.parcels):
            if parc_was_onboard[i] and not par.is_active:
                completed_parc_waits.append(par.pickup_tick - par.spawn_tick)
                completed_parc_carrys.append(env.current_step - par.pickup_tick)
                completed_parc_optimals.append(manhattan(par.origin, par.destination))

    # --- detour factors (only for delivered entities) ---
    pass_detours = []
    for c, o in zip(completed_pass_carrys, completed_pass_optimals):
        if o > 0:
            pass_detours.append(c / o)
        else:
            pass_detours.append(1.0) # Fallback if spawned exactly on destination

    parc_detours = []
    for c, o in zip(completed_parc_carrys, completed_parc_optimals):
        if o > 0:
            parc_detours.append(c / o)
        else:
            parc_detours.append(1.0)

    # We output keys that metrics.py expects, but populated with dynamic data
    return {
        "total_reward":             total_reward,
        "steps":                    env.current_step, # We pass total ticks here
        "empty_steps":              empty_ticks,      # We pass total empty ticks here
        "num_moves":                num_moves,        # grid moves = distance travelled (tiles)
        "passengers_delivered":     len(completed_pass_waits),
        "parcels_delivered":        len(completed_parc_waits),
        "passengers_spawned":       env.total_passengers_spawned,
        "parcels_spawned":          env.total_parcels_spawned,
        "passengers_cancelled":     env.total_passengers_cancelled,
        "parcels_expired":          env.total_parcels_expired,
        "passenger_wait_steps":     completed_pass_waits,
        "passenger_detour_factors": pass_detours,
        "parcel_detour_factors":    parc_detours,
        # trip distances (Manhattan origin->dest) of DELIVERED entities, for fares
        "passenger_trip_distances": completed_pass_optimals,
        "parcel_trip_distances":    completed_parc_optimals,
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

    # Upgraded terminal printouts to reflect continuous shift metrics
    print(f"\n--- {scenario.upper()} (PPO) ---")
    print(f"  Mean reward:         {eval_summary['mean_reward']:.2f} "
          f"+/- {eval_summary['std_reward']:.2f}")
    print(f"  Mean shift duration: {eval_summary['mean_ep_length']:.1f} ticks")
    print(f"  Passenger throughput:{np.mean([h['passengers_delivered'] for h in histories]):.2f} per shift")
    print(f"  Parcel throughput:   {np.mean([h['parcels_delivered'] for h in histories]):.2f} per shift")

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
# Greedy baseline
# ---------------------------------------------------------------------------

def greedy_baseline(scenario: str, n_episodes: int = 100) -> dict:
    env    = ManhattanEnv(scenario=scenario)
    greedy = GreedyAgent(env)
    histories = []

    for ep in range(n_episodes):
        h = run_episode_detailed(env, model=greedy, seed=ep)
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

def plot_results(all_results: dict, all_baselines: dict, all_greedy: dict = None):
    scenarios = list(all_results.keys())
    colors    = {"people": "#185FA5", "parcels": "#0F6E56", "mixed": "#993556"}

    # --- Plot 1: mean reward comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("PPO vs Baselines — Mean Reward per Scenario", fontsize=13)

    for i, scenario in enumerate(scenarios):
        ax    = axes[i]
        _, eval_summary = all_results[scenario]
        ppo_r = eval_summary["mean_reward"]
        ppo_s = eval_summary["std_reward"]
        rnd_r = all_baselines[scenario]["mean_reward"]
        rnd_s = all_baselines[scenario]["std_reward"]

        bar_labels = ["Random", "PPO"]
        bar_vals   = [rnd_r, ppo_r]
        bar_errs   = [rnd_s, ppo_s]
        bar_colors = ["#B4B2A9", colors[scenario]]

        if all_greedy and scenario in all_greedy:
            grd_r = all_greedy[scenario]["mean_reward"]
            grd_s = all_greedy[scenario]["std_reward"]
            bar_labels = ["Random", "Greedy", "PPO"]
            bar_vals   = [rnd_r, grd_r, ppo_r]
            bar_errs   = [rnd_s, grd_s, ppo_s]
            bar_colors = ["#B4B2A9", "#E8963E", colors[scenario]]

        ax.bar(bar_labels, bar_vals,
               yerr=bar_errs,
               color=bar_colors,
               capsize=6, width=0.5)
        ax.set_title(scenario.capitalize())
        ax.set_ylabel("Mean reward")
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylim(
            min(bar_vals) - max(bar_errs) - 10,
            max(bar_vals) + max(bar_errs) + 10
        )

    plt.tight_layout()
    plt.savefig("results/plots/reward_comparison.png", dpi=150)
    plt.show(block=False)
    print("Saved: results/plots/reward_comparison.png")

    # --- Plot 2: reward distribution boxplot ---
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle("Reward Distribution — PPO vs Baselines", fontsize=13)

    data   = []
    labels = []
    cols   = []
    for scenario in scenarios:
        rnd_rewards = [h["total_reward"]
                       for h in all_baselines[scenario]["histories"]]
        data.append(rnd_rewards)
        labels.append(f"{scenario}\nRandom")
        cols.append("#B4B2A9")

        if all_greedy and scenario in all_greedy:
            grd_rewards = [h["total_reward"]
                           for h in all_greedy[scenario]["histories"]]
            data.append(grd_rewards)
            labels.append(f"{scenario}\nGreedy")
            cols.append("#E8963E")

        ppo_rewards = [h["total_reward"]
                       for h in all_results[scenario][0]]
        data.append(ppo_rewards)
        labels.append(f"{scenario}\nPPO")
        cols.append(colors[scenario])

    bp = ax.boxplot(data, labels=labels,
                    patch_artist=True, medianprops={"color": "white"})
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Episode reward")
    plt.tight_layout()
    plt.savefig("results/plots/reward_distribution.png", dpi=150)
    plt.show(block=False)
    print("Saved: results/plots/reward_distribution.png")

    # --- Plot 3: domain metrics comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Dynamic Domain Metrics — PPO", fontsize=13)

    domain_data = {s: compute_domain_metrics(None, all_results[s][0])
                   for s in scenarios}

    # Throughput (Replaces Delivery Rate)
    ax = axes[0]
    x  = np.arange(len(scenarios))
    w  = 0.35
    
    pass_throughput = [np.mean([h["passengers_delivered"] for h in all_results[s][0]]) for s in scenarios]
    parc_throughput = [np.mean([h["parcels_delivered"] for h in all_results[s][0]]) for s in scenarios]
    
    ax.bar(x - w/2, pass_throughput, w, label="Passengers", color=[colors[s] for s in scenarios], alpha=0.9)
    ax.bar(x + w/2, parc_throughput, w, label="Parcels", color=[colors[s] for s in scenarios], alpha=0.5)
    
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in scenarios])
    ax.set_ylabel("Deliveries per shift")
    ax.set_title("Shift Throughput")
    ax.legend()

    # empty driving ratio
    ax = axes[1]
    ax.bar([s.capitalize() for s in scenarios],
           [domain_data[s]["mean_empty_driving_ratio"] * 100 for s in scenarios],
           color=[colors[s] for s in scenarios])
    ax.set_ylabel("Empty driving ticks (%)")
    ax.set_title("Empty Tick Ratio")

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
    ax.set_ylabel("Extra Ticks (%)")
    ax.set_title("Temporal Detour Factor")
    ax.legend()

    plt.tight_layout()
    plt.savefig("results/plots/domain_metrics.png", dpi=150)
    plt.show(block=False)
    print("Saved: results/plots/domain_metrics.png")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary_table(all_results: dict, all_baselines: dict, all_greedy: dict = None):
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
        if all_greedy and scenario in all_greedy:
            g = all_greedy[scenario]
            print(f"{scenario:<10} {'Greedy':<10} "
                  f"{g['mean_reward']:>12.2f} "
                  f"{g['std_reward']:>8.2f} "
                  f"{g['mean_ep_length']:>10.1f}")
        print(f"{scenario:<10} {'PPO':<10} "
              f"{eval_summ['mean_reward']:>12.2f} "
              f"{eval_summ['std_reward']:>8.2f} "
              f"{eval_summ['mean_ep_length']:>10.1f}")
        print("-"*65)
    print("="*65)

# ---------------------------------------------------------------------------
# System-level comparison: Mixed vs Dedicated Fleets
# ---------------------------------------------------------------------------

def print_fleet_comparison(all_results: dict, all_greedy: dict = None):
    """
    Compare a single mixed-policy vehicle vs dedicated single-purpose fleets.
    
    The claim: one mixed vehicle achieves comparable or better total system
    throughput than running separate people-only and parcels-only policies,
    while being more profitable and lower-emission per delivery.
    """
    if "mixed" not in all_results:
        return
    if "people" not in all_results or "parcels" not in all_results:
        print("\n[!] Fleet comparison requires all 3 scenarios. Skipping.")
        return
    
    mixed_h    = all_results["mixed"][0]
    people_h   = all_results["people"][0]
    parcels_h  = all_results["parcels"][0]

    # Economic metrics per scenario
    mixed_econ   = compute_economic_metrics(mixed_h)
    people_econ  = compute_economic_metrics(people_h)
    parcels_econ = compute_economic_metrics(parcels_h)
    
    # --- Throughput ---
    mixed_pass = np.mean([h["passengers_delivered"] for h in mixed_h])
    mixed_parc = np.mean([h["parcels_delivered"] for h in mixed_h])
    mixed_empty = np.mean([h["empty_steps"] / max(h["steps"], 1) for h in mixed_h])
    mixed_total = mixed_pass + mixed_parc
    
    ded_pass = np.mean([h["passengers_delivered"] for h in people_h])
    ded_parc = np.mean([h["parcels_delivered"] for h in parcels_h])
    ded_empty_people = np.mean([h["empty_steps"] / max(h["steps"], 1) for h in people_h])
    ded_empty_parcels = np.mean([h["empty_steps"] / max(h["steps"], 1) for h in parcels_h])
    ded_empty_avg = (ded_empty_people + ded_empty_parcels) / 2
    ded_total = ded_pass + ded_parc

    # --- Money: dedicated fleet = sum of the two single-purpose vehicles ---
    mixed_profit  = mixed_econ["mean_profit_per_shift"]
    mixed_revenue = mixed_econ["mean_revenue_per_shift"]
    ded_profit    = people_econ["mean_profit_per_shift"] + parcels_econ["mean_profit_per_shift"]
    ded_revenue   = people_econ["mean_revenue_per_shift"] + parcels_econ["mean_revenue_per_shift"]

    # --- Emissions (VKT per delivery): combine dedicated as total distance / total deliveries ---
    mixed_emis = mixed_econ["mean_emissions_per_delivery"]
    ded_dist   = people_econ["mean_distance_per_shift"] + parcels_econ["mean_distance_per_shift"]
    ded_emis   = ded_dist / ded_total if ded_total > 0 else 0.0
    
    print("\n" + "=" * 70)
    print("  FLEET COMPARISON: Mixed (1 vehicle) vs Dedicated (1+1 vehicles)")
    print("=" * 70)
    print(f"\n  {'Metric':<37} {'Mixed (1 veh)':<16} {'Dedicated (2 veh)':<16}")
    print(f"  {'-'*70}")
    print(f"  {'Passengers delivered/shift':<37} {mixed_pass:<16.2f} {ded_pass:<16.2f}")
    print(f"  {'Parcels delivered/shift':<37} {mixed_parc:<16.2f} {ded_parc:<16.2f}")
    print(f"  {'Total deliveries/shift':<37} {mixed_total:<16.2f} {ded_total:<16.2f}")
    print(f"  {'Empty driving ratio':<37} {mixed_empty*100:<15.1f}% {ded_empty_avg*100:<15.1f}%")
    print(f"  {'Revenue/shift':<37} {mixed_revenue:<16.2f} {ded_revenue:<16.2f}")
    print(f"  {'Profit/shift':<37} {mixed_profit:<16.2f} {ded_profit:<16.2f}")
    print(f"  {'Emissions per delivery (VKT/deliv)':<37} {mixed_emis:<16.2f} {ded_emis:<16.2f}")
    print(f"  {'Vehicles required':<37} {'1':<16} {'2':<16}")
    
    # --- Per-vehicle efficiency ---
    print(f"\n  {'PER-VEHICLE EFFICIENCY':<37} {'Mixed':<16} {'Dedicated':<16}")
    print(f"  {'-'*70}")
    print(f"  {'Deliveries per vehicle':<37} {mixed_total:<16.2f} {ded_total/2:<16.2f}")
    print(f"  {'Profit per vehicle':<37} {mixed_profit:<16.2f} {ded_profit/2:<16.2f}")
    
    if mixed_total > ded_total / 2:
        pct = ((mixed_total / (ded_total / 2)) - 1) * 100
        print(f"\n  >>> Mixed delivers {pct:.1f}% more per vehicle")
    if ded_profit / 2 != 0 and mixed_profit > ded_profit / 2:
        pct = ((mixed_profit / (ded_profit / 2)) - 1) * 100
        print(f"  >>> Mixed earns {pct:.1f}% more profit per vehicle")
    if ded_emis > 0 and mixed_emis < ded_emis:
        pct = (1 - mixed_emis / ded_emis) * 100
        print(f"  >>> Mixed emits {pct:.1f}% less per delivery")
    
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    scenarios = [
        config.SCENARIO_PEOPLE,
        config.SCENARIO_PARCELS,
        config.SCENARIO_MIXED,
    ]

    print("Evaluating trained models...")
    all_results   = {}
    all_baselines = {}
    all_greedy    = {}

    for scenario in scenarios:
        try:
            # random baseline
            all_baselines[scenario] = random_baseline(scenario, n_episodes=100)

            # greedy baseline
            print(f"\n--- {scenario.upper()} (Greedy) ---")
            all_greedy[scenario] = greedy_baseline(scenario, n_episodes=100)
            print(f"  Mean reward:         {all_greedy[scenario]['mean_reward']:.2f} "
                  f"+/- {all_greedy[scenario]['std_reward']:.2f}")

            # PPO evaluation
            histories, eval_summary = evaluate_scenario(scenario, n_episodes=100)
            all_results[scenario]   = (histories, eval_summary)

            # compute all metrics
            domain    = compute_domain_metrics(None, histories)
            economic  = compute_economic_metrics(histories)
            config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
            
            # Wrapped in a try-except in case TB metrics fail to load
            try:
                algorithm = load_tb_metrics(scenario, config_tag=config_tag)
            except Exception as e:
                print(f"Warning: Could not load TB metrics: {e}")
                algorithm = {}
                
            run_tag = make_run_tag(scenario)

            # print to terminal
            print_metrics(domain, algorithm,
                          all_baselines[scenario], eval_summary, economic)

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
                economic     = economic,
            )
        
        except ValueError as e:
            print(f"\n[!] Skipping {scenario}: {e}")
            continue

    # --- Summary table ---
    if all_results:
        print_summary_table(all_results, all_baselines, all_greedy)
    
    # --- Fleet comparison ---
    if all_results:
        print_fleet_comparison(all_results, all_greedy)
    
    # --- Statistical significance ---
    if all_results:
        run_full_report(all_results, all_baselines, all_greedy)
    
    # --- Plots ---
    if all_results:
        plot_results(all_results, all_baselines, all_greedy)
    
    # Keeps windows open until you close them
    plt.show()