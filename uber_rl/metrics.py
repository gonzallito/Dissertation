import json
import os
import numpy as np
from datetime import datetime
from tensorboard.backend.event_processing import event_accumulator
import config

os.makedirs("results/metrics", exist_ok=True)
os.makedirs("results/plots",   exist_ok=True)

# ---------------------------------------------------------------------------
# Run tag — uniquely identifies a config + scenario + timestamp
# ---------------------------------------------------------------------------

def make_run_tag(scenario: str) -> str:
    return (f"g{config.GRID_SIZE}_"
            f"p{config.NUM_PASSENGERS}_"
            f"par{config.NUM_PARCELS}_"
            f"{scenario}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}")

# ---------------------------------------------------------------------------
# Domain metrics
# ---------------------------------------------------------------------------

def compute_domain_metrics(env, episode_histories: list) -> dict:
    """
    episode_histories: list of dicts, one per episode, each containing:
        - total_reward
        - steps
        - passengers: list of (wait_steps, carry_steps, optimal_carry, delivered)
        - parcels:    list of (carry_steps, optimal_carry, delivered)
        - empty_steps
    """
    n = len(episode_histories)

    # --- delivery rates ---
    pass_rates = [h["passengers_delivered"] / max(config.NUM_PASSENGERS, 1)
                  for h in episode_histories]
    parc_rates = [h["parcels_delivered"] / max(config.NUM_PARCELS, 1)
                  for h in episode_histories]

    # --- episode length ---
    ep_lengths = [h["steps"] for h in episode_histories]

    # --- empty driving ratio ---
    empty_ratios = [h["empty_steps"] / max(h["steps"], 1)
                    for h in episode_histories]

    # --- passenger wait time ---
    all_wait = []
    for h in episode_histories:
        all_wait.extend(h["passenger_wait_steps"])

    # --- detour factor (only episodes where entity was delivered) ---
    pass_detours = []
    parc_detours = []
    for h in episode_histories:
        pass_detours.extend(h["passenger_detour_factors"])
        parc_detours.extend(h["parcel_detour_factors"])

    # --- missed deliveries ---
    missed_pass = [1.0 - r for r in pass_rates]
    missed_parc = [1.0 - r for r in parc_rates]

    def safe_mean(lst): return float(np.mean(lst)) if lst else 0.0
    def safe_std(lst):  return float(np.std(lst))  if lst else 0.0

    return {
        # delivery
        "delivery_rate_passengers":      safe_mean(pass_rates),
        "delivery_rate_parcels":         safe_mean(parc_rates),
        "delivery_rate_combined":        safe_mean([np.mean([p, par])
                                         for p, par in zip(pass_rates, parc_rates)]),
        # episode length
        "mean_episode_length":           safe_mean(ep_lengths),
        "std_episode_length":            safe_std(ep_lengths),
        # empty driving
        "mean_empty_driving_ratio":      safe_mean(empty_ratios),
        "std_empty_driving_ratio":       safe_std(empty_ratios),
        # wait time
        "mean_passenger_wait_steps":     safe_mean(all_wait),
        "std_passenger_wait_steps":      safe_std(all_wait),
        # detour factor
        "mean_passenger_detour_factor":  safe_mean(pass_detours),
        "std_passenger_detour_factor":   safe_std(pass_detours),
        "mean_passenger_detour_pct": (safe_mean(pass_detours) - 1.0) * 100 if pass_detours else None,
        "mean_parcel_detour_factor":     safe_mean(parc_detours),
        "std_parcel_detour_factor":      safe_std(parc_detours),
        "mean_parcel_detour_pct":    (safe_mean(parc_detours) - 1.0) * 100 if parc_detours else None,
        # missed
        "mean_missed_passengers":        safe_mean(missed_pass),
        "mean_missed_parcels":           safe_mean(missed_parc),
    }

# ---------------------------------------------------------------------------
# Algorithm metrics from TensorBoard logs
# ---------------------------------------------------------------------------

def load_tb_metrics(scenario: str) -> dict:
    log_dir = f"logs/tensorboard/{scenario}_1"

    # find the most recent run folder
    if not os.path.exists(log_dir):
        # try without suffix
        base = f"logs/tensorboard"
        candidates = [d for d in os.listdir(base)
                      if d.startswith(scenario)] if os.path.exists(base) else []
        if not candidates:
            print(f"  [!] No TensorBoard logs found for {scenario}")
            return {}
        candidates.sort()
        log_dir = os.path.join(base, candidates[-1])

    try:
        ea = event_accumulator.EventAccumulator(log_dir)
        ea.Reload()

        def get_scalar(tag):
            if tag in ea.Tags().get("scalars", []):
                events = ea.Scalars(tag)
                return [e.value for e in events], [e.step for e in events]
            return [], []

        # reward curve
        rew_vals, rew_steps = get_scalar("rollout/ep_rew_mean")
        ep_len_vals, _      = get_scalar("rollout/ep_len_mean")
        entropy_vals, _     = get_scalar("train/entropy_loss")
        expl_var_vals, _    = get_scalar("train/explained_variance")
        kl_vals, _          = get_scalar("train/approx_kl")
        loss_vals, _        = get_scalar("train/loss")

        def last(lst):  return float(lst[-1])  if lst else None
        def first(lst): return float(lst[0])   if lst else None

        # steps to convergence: first step where reward > 90% of final reward
        converge_step = None
        if rew_vals:
            threshold = 0.90 * last(rew_vals)
            for val, step in zip(rew_vals, rew_steps):
                if val >= threshold:
                    converge_step = int(step)
                    break

        # area under reward curve (sample efficiency)
        auc = float(np.trapz(rew_vals, rew_steps)) if rew_vals else None

        return {
            "total_timesteps":          int(rew_steps[-1]) if rew_steps else None,
            "final_mean_reward_tb":     last(rew_vals),
            "initial_mean_reward_tb":   first(rew_vals),
            "final_ep_length_tb":       last(ep_len_vals),
            "final_entropy":            last(entropy_vals),
            "final_explained_variance": last(expl_var_vals),
            "final_approx_kl":          last(kl_vals),
            "final_loss":               last(loss_vals),
            "steps_to_convergence":     converge_step,
            "area_under_reward_curve":  auc,
        }

    except Exception as e:
        print(f"  [!] Could not load TensorBoard logs: {e}")
        return {}

# ---------------------------------------------------------------------------
# Save full metrics to JSON
# ---------------------------------------------------------------------------

def save_metrics(run_tag: str, scenario: str,
                 domain: dict, algorithm: dict,
                 random_baseline: dict, eval_summary: dict):

    run_data = {
        "run_tag":   run_tag,
        "scenario":  scenario,
        "timestamp": datetime.now().isoformat(),

        # full config snapshot
        "config": {
            "grid_size":                  config.GRID_SIZE,
            "num_passengers":             config.NUM_PASSENGERS,
            "num_parcels":                config.NUM_PARCELS,
            "max_steps":                  config.MAX_STEPS,
            "reward_step_empty":          config.REWARD_STEP_EMPTY,
            "reward_step_parcel_only":    config.REWARD_STEP_PARCEL_ONLY,
            "reward_step_passenger":      config.REWARD_STEP_PASSENGER,
            "reward_passenger_delivered": config.REWARD_PASSENGER_DELIVERED,
            "reward_parcel_delivered":    config.REWARD_PARCEL_DELIVERED,
            "reward_passenger_pickup":    config.REWARD_PASSENGER_PICKUP,
        },

        # evaluation summary
        "eval_summary": eval_summary,

        # random baseline
        "random_baseline": random_baseline,

        # domain metrics
        "domain_metrics": domain,

        # algorithm metrics
        "algorithm_metrics": algorithm,
    }

    fpath = f"results/metrics/{run_tag}.json"
    with open(fpath, "w") as f:
        json.dump(run_data, f, indent=2)

    print(f"  Saved metrics: {fpath}")
    return fpath

# ---------------------------------------------------------------------------
# Pretty print metrics to terminal
# ---------------------------------------------------------------------------

def print_metrics(domain: dict, algorithm: dict, random_baseline: dict,
                  eval_summary: dict):
    
    print("\n" + "="*55)
    print("  EVALUATION SUMMARY")
    print("="*55)
    print(f"  Mean reward (PPO):    {eval_summary['mean_reward']:>8.2f} "
          f"+/- {eval_summary['std_reward']:.2f}")
    print(f"  Mean reward (random): {random_baseline['mean_reward']:>8.2f} "
          f"+/- {random_baseline['std_reward']:.2f}")
    print(f"  Improvement:          {eval_summary['mean_reward'] - random_baseline['mean_reward']:>+8.2f}")

    print("\n  DOMAIN METRICS")
    print("-"*55)
    print(f"  Delivery rate — passengers: "
          f"{domain['delivery_rate_passengers']*100:.1f}%")
    print(f"  Delivery rate — parcels:    "
          f"{domain['delivery_rate_parcels']*100:.1f}%")
    print(f"  Delivery rate — combined:   "
          f"{domain['delivery_rate_combined']*100:.1f}%")
    print(f"  Mean episode length:        "
          f"{domain['mean_episode_length']:.1f} +/- "
          f"{domain['std_episode_length']:.1f} steps")
    print(f"  Empty driving ratio:        "
          f"{domain['mean_empty_driving_ratio']*100:.1f}%")
    print(f"  Passenger wait time:        "
          f"{domain['mean_passenger_wait_steps']:.1f} steps")
    pass_pct = domain['mean_passenger_detour_pct']
    parc_pct = domain['mean_parcel_detour_pct'] 
    print(f"  Passenger detour factor:    "
            f"{domain['mean_passenger_detour_factor']:.3f} "
            f"({'N/A' if pass_pct is None else f'{pass_pct:.1f}% extra'})")
    print(f"  Parcel detour factor:       "
          f"{domain['mean_parcel_detour_factor']:.3f} "
          f"({'N/A' if parc_pct is None else f'{parc_pct:.1f}% extra'})")
    print(f"  Missed passengers:          "
          f"{domain['mean_missed_passengers']*100:.1f}%")
    print(f"  Missed parcels:             "
          f"{domain['mean_missed_parcels']*100:.1f}%")

    if algorithm:
        print("\n  ALGORITHM METRICS")
        print("-"*55)
        if algorithm.get("total_timesteps"):
            print(f"  Total timesteps:            "
                  f"{algorithm['total_timesteps']:,}")
        if algorithm.get("steps_to_convergence"):
            print(f"  Steps to convergence (90%): "
                  f"{algorithm['steps_to_convergence']:,}")
        if algorithm.get("final_entropy") is not None:
            print(f"  Final entropy:              "
                  f"{algorithm['final_entropy']:.4f}")
        if algorithm.get("final_explained_variance") is not None:
            print(f"  Final explained variance:   "
                  f"{algorithm['final_explained_variance']:.4f}")
        if algorithm.get("final_approx_kl") is not None:
            print(f"  Final approx KL:            "
                  f"{algorithm['final_approx_kl']:.6f}")
        if algorithm.get("area_under_reward_curve") is not None:
            print(f"  Area under reward curve:    "
                  f"{algorithm['area_under_reward_curve']:.0f}")

    print("="*55)