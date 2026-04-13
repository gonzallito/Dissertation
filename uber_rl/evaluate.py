import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env.manhattan_env import ManhattanEnv
import config
import os

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------------------
# Evaluate a single scenario
# ---------------------------------------------------------------------------

def evaluate_scenario(scenario: str, n_episodes: int = 100):
    model_path = f"models/{scenario}/best_model"
    if not os.path.exists(model_path + ".zip"):
        model_path = f"models/{scenario}/final_model"
        print(f"  [!] No best model found, using final model for {scenario}")

    model = PPO.load(model_path)
    env   = ManhattanEnv(scenario=scenario)

    rewards        = []
    ep_lengths     = []
    deliveries_p   = []   # passengers delivered per episode
    deliveries_par = []   # parcels delivered per episode

    for ep in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        steps          = 0
        done           = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps          += 1
            done = terminated or truncated

        rewards.append(episode_reward)
        ep_lengths.append(steps)

        # count deliveries
        p_delivered   = sum(p.delivered for p in env.passengers)
        par_delivered = sum(par.delivered for par in env.parcels)
        deliveries_p.append(p_delivered)
        deliveries_par.append(par_delivered)

    env.close()

    results = {
        "scenario":        scenario,
        "mean_reward":     np.mean(rewards),
        "std_reward":      np.std(rewards),
        "mean_ep_length":  np.mean(ep_lengths),
        "mean_pass_del":   np.mean(deliveries_p),
        "mean_parc_del":   np.mean(deliveries_par),
        "rewards":         rewards,
        "ep_lengths":      ep_lengths,
    }

    print(f"\n--- {scenario.upper()} ---")
    print(f"  Mean reward:         {results['mean_reward']:.2f} +/- {results['std_reward']:.2f}")
    print(f"  Mean episode length: {results['mean_ep_length']:.1f} steps")
    print(f"  Passengers delivered:{results['mean_pass_del']:.2f} / {config.NUM_PASSENGERS}")
    print(f"  Parcels delivered:   {results['mean_parc_del']:.2f} / {config.NUM_PARCELS}")

    return results

# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------

def random_baseline(scenario: str, n_episodes: int = 100):
    env    = ManhattanEnv(scenario=scenario)
    rewards    = []
    ep_lengths = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        steps          = 0
        done           = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps          += 1
            done = terminated or truncated
        rewards.append(episode_reward)
        ep_lengths.append(steps)

    env.close()
    return {
        "mean_reward":    np.mean(rewards),
        "std_reward":     np.std(rewards),
        "mean_ep_length": np.mean(ep_lengths),
        "rewards":        rewards,
    }

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_results(all_results: dict, all_baselines: dict):
    scenarios = list(all_results.keys())
    colors    = {"people": "#185FA5", "parcels": "#0F6E56", "mixed": "#993556"}

    # --- Plot 1: mean reward comparison (PPO vs random) ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("PPO vs Random Baseline — Mean Reward per Scenario", fontsize=13)

    for i, scenario in enumerate(scenarios):
        ax     = axes[i]
        ppo_r  = all_results[scenario]["mean_reward"]
        ppo_s  = all_results[scenario]["std_reward"]
        rnd_r  = all_baselines[scenario]["mean_reward"]
        rnd_s  = all_baselines[scenario]["std_reward"]

        bars = ax.bar(
            ["Random", "PPO"],
            [rnd_r, ppo_r],
            yerr=[rnd_s, ppo_s],
            color=["#B4B2A9", colors[scenario]],
            capsize=6,
            width=0.5
        )
        ax.set_title(scenario.capitalize())
        ax.set_ylabel("Mean reward")
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylim(
            min(rnd_r - rnd_s, ppo_r - ppo_s) - 5,
            max(rnd_r + rnd_s, ppo_r + ppo_s) + 5
        )

    plt.tight_layout()
    plt.savefig("results/reward_comparison.png", dpi=150)
    plt.show()
    print("Saved: results/reward_comparison.png")

    # --- Plot 2: reward distribution (boxplot) ---
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Reward Distribution — PPO vs Random", fontsize=13)

    data   = []
    labels = []
    cols   = []
    for scenario in scenarios:
        data.append(all_baselines[scenario]["rewards"])
        labels.append(f"{scenario}\nrandom")
        cols.append("#B4B2A9")
        data.append(all_results[scenario]["rewards"])
        labels.append(f"{scenario}\nPPO")
        cols.append(colors[scenario])

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, medianprops={"color": "white"})
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Episode reward")
    plt.tight_layout()
    plt.savefig("results/reward_distribution.png", dpi=150)
    plt.show()
    print("Saved: results/reward_distribution.png")

    # --- Plot 3: episode length comparison ---
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Mean Episode Length — PPO vs Random", fontsize=13)

    x      = np.arange(len(scenarios))
    width  = 0.35
    rnd_lengths = [all_baselines[s]["mean_ep_length"] for s in scenarios]
    ppo_lengths = [all_results[s]["mean_ep_length"]   for s in scenarios]

    ax.bar(x - width/2, rnd_lengths, width, label="Random", color="#B4B2A9")
    ax.bar(x + width/2, ppo_lengths, width, label="PPO",
           color=[colors[s] for s in scenarios])
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in scenarios])
    ax.set_ylabel("Mean steps per episode")
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/episode_length.png", dpi=150)
    plt.show()
    print("Saved: results/episode_length.png")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary_table(all_results: dict, all_baselines: dict):
    print("\n" + "="*65)
    print(f"{'Scenario':<10} {'Policy':<10} {'Mean Reward':>12} {'Std':>8} {'Ep Length':>10}")
    print("-"*65)
    for scenario in all_results:
        b = all_baselines[scenario]
        r = all_results[scenario]
        print(f"{scenario:<10} {'Random':<10} {b['mean_reward']:>12.2f} {b['std_reward']:>8.2f} {b['mean_ep_length']:>10.1f}")
        print(f"{scenario:<10} {'PPO':<10} {r['mean_reward']:>12.2f} {r['std_reward']:>8.2f} {r['mean_ep_length']:>10.1f}")
        print("-"*65)
    print("="*65)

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

    for scenario in scenarios:
        all_baselines[scenario] = random_baseline(scenario, n_episodes=100)
        all_results[scenario]   = evaluate_scenario(scenario, n_episodes=100)

    print_summary_table(all_results, all_baselines)
    plot_results(all_results, all_baselines)