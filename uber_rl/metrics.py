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

    # --- delivery rates (delivered / spawned, computed per-episode then averaged) ---
    # We only include episodes where at least one entity of that type spawned;
    # otherwise the rate is undefined (0/0). This is statistically cleaner than
    # forcing a 0 or 1 into the average.
    pass_rates = [h["passengers_delivered"] / h["passengers_spawned"]
                  for h in episode_histories
                  if h.get("passengers_spawned", 0) > 0]
    parc_rates = [h["parcels_delivered"] / h["parcels_spawned"]
                  for h in episode_histories
                  if h.get("parcels_spawned", 0) > 0]

    # --- throughput per shift (absolute counts, useful alongside the rate) ---
    pass_throughput = [h["passengers_delivered"] for h in episode_histories]
    parc_throughput = [h["parcels_delivered"]    for h in episode_histories]
    pass_demand     = [h.get("passengers_spawned", 0) for h in episode_histories]
    parc_demand     = [h.get("parcels_spawned", 0)    for h in episode_histories]

    # --- cancellation / expiry counts (always present; 0 when USE_PATIENCE is False) ---
    pass_cancelled = [h.get("passengers_cancelled", 0) for h in episode_histories]
    parc_expired   = [h.get("parcels_expired", 0)      for h in episode_histories]

    # Cancellation / expiry rates: of all that spawned, what fraction was lost?
    pass_cancel_rates = [h.get("passengers_cancelled", 0) / h["passengers_spawned"]
                         for h in episode_histories
                         if h.get("passengers_spawned", 0) > 0]
    parc_expire_rates = [h.get("parcels_expired", 0) / h["parcels_spawned"]
                         for h in episode_histories
                         if h.get("parcels_spawned", 0) > 0]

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

    # --- missed deliveries (proper rate now: 1 - delivery_rate, bounded in [0,1]) ---
    missed_pass = [1.0 - r for r in pass_rates]
    missed_parc = [1.0 - r for r in parc_rates]

    def safe_mean(lst): return float(np.mean(lst)) if lst else 0.0
    def safe_std(lst):  return float(np.std(lst))  if lst else 0.0

    return {
        # delivery rate (delivered / spawned, episodes with zero demand excluded)
        "delivery_rate_passengers":      safe_mean(pass_rates),
        "delivery_rate_parcels":         safe_mean(parc_rates),
        "delivery_rate_combined":        safe_mean([np.mean([p, par])
                                         for p, par in zip(pass_rates, parc_rates)]),
        "n_episodes_with_passenger_demand": len(pass_rates),
        "n_episodes_with_parcel_demand":    len(parc_rates),

        # throughput (absolute counts per shift)
        "mean_passengers_delivered_per_shift": safe_mean(pass_throughput),
        "std_passengers_delivered_per_shift":  safe_std(pass_throughput),
        "mean_parcels_delivered_per_shift":    safe_mean(parc_throughput),
        "std_parcels_delivered_per_shift":     safe_std(parc_throughput),

        # demand intensity (sanity check on spawn calibration)
        "mean_passengers_spawned_per_shift":   safe_mean(pass_demand),
        "mean_parcels_spawned_per_shift":      safe_mean(parc_demand),

        # patience / deadline outcomes (always reported; zero when patience is off)
        "mean_passengers_cancelled_per_shift": safe_mean(pass_cancelled),
        "mean_parcels_expired_per_shift":      safe_mean(parc_expired),
        "passenger_cancellation_rate":         safe_mean(pass_cancel_rates),
        "parcel_expiry_rate":                  safe_mean(parc_expire_rates),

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
        # missed (now bounded in [0,1])
        "mean_missed_passengers":        safe_mean(missed_pass),
        "mean_missed_parcels":           safe_mean(missed_parc),
    }

# ---------------------------------------------------------------------------
# Economic + efficiency metrics (reporting only — uses config fare model)
# ---------------------------------------------------------------------------

def compute_economic_metrics(episode_histories: list) -> dict:
    """
    Translate deliveries and distance travelled into revenue / cost / profit,
    plus distance-per-delivery and an emissions proxy (VKT = tiles moved).

    Uses the fare model in config.py. Applied post-hoc to evaluation rollouts,
    so it never affects training.

    Expects each history dict to contain:
        - num_moves                 (grid tiles moved = distance)
        - empty_steps, steps        (for utilisation)
        - passengers_delivered, parcels_delivered
        - passenger_trip_distances  (Manhattan o->d of delivered passengers)
    """
    revenues          = []
    operating_costs   = []
    profits           = []
    distances         = []          # VKT per shift (tiles)
    dist_per_delivery = []
    ticks_per_deliv   = []
    utilisations      = []
    total_delivs      = []

    for h in episode_histories:
        moves         = h.get("num_moves", 0)
        pass_dist     = h.get("passenger_trip_distances", [])
        n_parc        = h.get("parcels_delivered", 0)
        n_pass        = h.get("passengers_delivered", 0)
        ticks         = max(h.get("steps", 1), 1)
        empty         = h.get("empty_steps", 0)

        # --- revenue ---
        passenger_revenue = sum(config.PASSENGER_BASE_FARE
                                + config.PASSENGER_PER_KM_FARE * d
                                for d in pass_dist)
        parcel_revenue    = config.PARCEL_FLAT_FEE * n_parc
        revenue           = passenger_revenue + parcel_revenue

        # --- cost & profit ---
        op_cost = config.OPERATING_COST_PER_KM * moves
        profit  = revenue - op_cost

        # --- efficiency ---
        deliveries = n_pass + n_parc
        revenues.append(revenue)
        operating_costs.append(op_cost)
        profits.append(profit)
        distances.append(moves)
        total_delivs.append(deliveries)
        utilisations.append(1.0 - empty / ticks)

        if deliveries > 0:
            dist_per_delivery.append(moves / deliveries)
            ticks_per_deliv.append(ticks / deliveries)

    def safe_mean(lst): return float(np.mean(lst)) if lst else 0.0
    def safe_std(lst):  return float(np.std(lst))  if lst else 0.0

    return {
        # money (per shift)
        "mean_revenue_per_shift":        safe_mean(revenues),
        "std_revenue_per_shift":         safe_std(revenues),
        "mean_operating_cost_per_shift": safe_mean(operating_costs),
        "mean_profit_per_shift":         safe_mean(profits),
        "std_profit_per_shift":          safe_std(profits),
        # distance / emissions
        "mean_distance_per_shift":       safe_mean(distances),   # VKT (tiles)
        "mean_distance_per_delivery":    safe_mean(dist_per_delivery),
        "mean_ticks_per_delivery":       safe_mean(ticks_per_deliv),
        "mean_emissions_per_delivery":   safe_mean(dist_per_delivery),  # CO2 ∝ distance
        # utilisation
        "mean_utilisation_rate":         safe_mean(utilisations),
        "mean_total_deliveries_per_shift": safe_mean(total_delivs),
    }

# ---------------------------------------------------------------------------
# Algorithm metrics from TensorBoard logs
# ---------------------------------------------------------------------------

def load_tb_metrics(scenario: str, config_tag: str = None) -> dict:
    """
    Load TensorBoard metrics for a given scenario.
    Looks in logs/tensorboard/{config_tag}/ for the most recent run.
    """
    if config_tag is None:
        config_tag = (f"g{config.GRID_SIZE}_"
                      f"p{config.NUM_PASSENGERS}_"
                      f"par{config.NUM_PARCELS}")

    # look in the config-specific tensorboard folder first
    base = f"logs/tensorboard/{config_tag}"

    if not os.path.exists(base):
        # fallback to root tensorboard folder
        base = "logs/tensorboard"
        if not os.path.exists(base):
            print(f"  [!] No TensorBoard logs found at {base}")
            return {}

    # find all subdirectories that match this scenario
    try:
        candidates = []
        for d in os.listdir(base):
            full_path = os.path.join(base, d)
            if os.path.isdir(full_path) and d.startswith(scenario):
                # get modification time for true chronological sort
                mtime = os.path.getmtime(full_path)
                candidates.append((mtime, full_path))

        if not candidates:
            print(f"  [!] No TensorBoard logs found for scenario '{scenario}' in {base}")
            return {}

        # sort by modification time — most recent last
        candidates.sort(key=lambda x: x[0])
        log_dir = candidates[-1][1]
        print(f"  [TB] Loading logs from: {log_dir}")

    except Exception as e:
        print(f"  [!] Error finding TensorBoard logs: {e}")
        return {}

    try:
        ea = event_accumulator.EventAccumulator(log_dir)
        ea.Reload()

        def get_scalar(tag):
            if tag in ea.Tags().get("scalars", []):
                events = ea.Scalars(tag)
                return [e.value for e in events], [e.step for e in events]
            return [], []

        rew_vals, rew_steps = get_scalar("rollout/ep_rew_mean")
        ep_len_vals, _      = get_scalar("rollout/ep_len_mean")
        entropy_vals, _     = get_scalar("train/entropy_loss")
        expl_var_vals, _    = get_scalar("train/explained_variance")
        kl_vals, _          = get_scalar("train/approx_kl")
        loss_vals, _        = get_scalar("train/loss")

        def last(lst):  return float(lst[-1]) if lst else None
        def first(lst): return float(lst[0])  if lst else None

        converge_step = None
        if rew_vals:
            threshold = 0.90 * last(rew_vals)
            for val, step in zip(rew_vals, rew_steps):
                if val >= threshold:
                    converge_step = int(step)
                    break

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
            "log_dir_used":             log_dir,
        }

    except Exception as e:
        print(f"  [!] Could not load TensorBoard logs from {log_dir}: {e}")
        return {}

# ---------------------------------------------------------------------------
# Save full metrics to JSON
# ---------------------------------------------------------------------------

def save_metrics(run_tag: str, scenario: str,
                 domain: dict, algorithm: dict,
                 random_baseline: dict, eval_summary: dict,
                 economic: dict = None):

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
            "use_patience":               config.USE_PATIENCE,
            "patience_limit_passenger":   config.PATIENCE_LIMIT_PASSENGER,
            "patience_limit_parcel":      config.PATIENCE_LIMIT_PARCEL,
            "deadline_parcel_carry":      config.DEADLINE_PARCEL_CARRY,
            "reward_passenger_cancelled": config.REWARD_PASSENGER_CANCELLED,
            "reward_parcel_expired":      config.REWARD_PARCEL_EXPIRED,
            # economic model (reporting only)
            "passenger_base_fare":        config.PASSENGER_BASE_FARE,
            "passenger_per_km_fare":      config.PASSENGER_PER_KM_FARE,
            "parcel_flat_fee":            config.PARCEL_FLAT_FEE,
            "operating_cost_per_km":      config.OPERATING_COST_PER_KM,
        },

        # evaluation summary
        "eval_summary": eval_summary,

        # random baseline
        "random_baseline": random_baseline,

        # domain metrics
        "domain_metrics": domain,

        # economic metrics
        "economic_metrics": economic if economic is not None else {},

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
                  eval_summary: dict, economic: dict = None):
    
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
    print(f"  Demand per shift -- passengers spawned:  "
          f"{domain.get('mean_passengers_spawned_per_shift', 0):.2f}")
    print(f"  Demand per shift -- parcels spawned:     "
          f"{domain.get('mean_parcels_spawned_per_shift', 0):.2f}")
    print(f"  Throughput -- passengers delivered:      "
          f"{domain.get('mean_passengers_delivered_per_shift', 0):.2f}")
    print(f"  Throughput -- parcels delivered:         "
          f"{domain.get('mean_parcels_delivered_per_shift', 0):.2f}")
    print(f"  Delivery rate -- passengers (served/demand): "
          f"{domain['delivery_rate_passengers']*100:.1f}%  "
          f"(n={domain.get('n_episodes_with_passenger_demand', 0)} eps with demand)")
    print(f"  Delivery rate -- parcels (served/demand):    "
          f"{domain['delivery_rate_parcels']*100:.1f}%  "
          f"(n={domain.get('n_episodes_with_parcel_demand', 0)} eps with demand)")
    print(f"  Delivery rate -- combined:               "
          f"{domain['delivery_rate_combined']*100:.1f}%")
    print(f"  Mean episode length:                     "
          f"{domain['mean_episode_length']:.1f} +/- "
          f"{domain['std_episode_length']:.1f} steps")
    print(f"  Empty driving ratio:                     "
          f"{domain['mean_empty_driving_ratio']*100:.1f}%")
    print(f"  Passenger wait time:                     "
          f"{domain['mean_passenger_wait_steps']:.1f} steps")
    pass_pct = domain['mean_passenger_detour_pct']
    parc_pct = domain['mean_parcel_detour_pct'] 
    print(f"  Passenger detour factor:                 "
            f"{domain['mean_passenger_detour_factor']:.3f} "
            f"({'N/A' if pass_pct is None else f'{pass_pct:.1f}% extra'})")
    print(f"  Parcel detour factor:                    "
          f"{domain['mean_parcel_detour_factor']:.3f} "
          f"({'N/A' if parc_pct is None else f'{parc_pct:.1f}% extra'})")
    print(f"  Missed passengers:                       "
          f"{domain['mean_missed_passengers']*100:.1f}%")
    print(f"  Missed parcels:                          "
          f"{domain['mean_missed_parcels']*100:.1f}%")

    # Patience / deadline metrics — only show if anything actually expired
    pass_cancelled = domain.get('mean_passengers_cancelled_per_shift', 0)
    parc_expired   = domain.get('mean_parcels_expired_per_shift', 0)
    if pass_cancelled > 0 or parc_expired > 0:
        print(f"  ---")
        print(f"  Passengers cancelled per shift:          "
              f"{pass_cancelled:.2f}")
        print(f"  Passenger cancellation rate:             "
              f"{domain.get('passenger_cancellation_rate', 0)*100:.1f}%")
        print(f"  Parcels expired per shift:               "
              f"{parc_expired:.2f}")
        print(f"  Parcel expiry rate:                      "
              f"{domain.get('parcel_expiry_rate', 0)*100:.1f}%")

    # Economic + efficiency metrics
    if economic:
        print("\n  ECONOMIC & EFFICIENCY METRICS")
        print("-"*55)
        print(f"  Revenue per shift:                       "
              f"{economic.get('mean_revenue_per_shift', 0):.2f}")
        print(f"  Operating cost per shift:                "
              f"{economic.get('mean_operating_cost_per_shift', 0):.2f}")
        print(f"  Profit per shift:                        "
              f"{economic.get('mean_profit_per_shift', 0):.2f} +/- "
              f"{economic.get('std_profit_per_shift', 0):.2f}")
        print(f"  Total deliveries per shift:              "
              f"{economic.get('mean_total_deliveries_per_shift', 0):.2f}")
        print(f"  Distance per shift (VKT, tiles):         "
              f"{economic.get('mean_distance_per_shift', 0):.1f}")
        print(f"  Distance per delivery (tiles):           "
              f"{economic.get('mean_distance_per_delivery', 0):.2f}")
        print(f"  Emissions per delivery (VKT proxy):      "
              f"{economic.get('mean_emissions_per_delivery', 0):.2f}")
        print(f"  Vehicle utilisation (carrying cargo):    "
              f"{economic.get('mean_utilisation_rate', 0)*100:.1f}%")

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