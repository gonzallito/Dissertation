# config.py

GRID_SIZE = 10

# Phase 1
NUM_PASSENGERS = 2
NUM_PARCELS = 2

# Step penalties (applied per tick when MOVING)
REWARD_STEP_EMPTY = -0.40            # no one and nothing in the car
REWARD_STEP_PARCEL_ONLY = -0.20      # carrying parcels but no passenger
REWARD_STEP_PASSENGER = -0.10        # carrying a passenger (with or without parcels)

# ---------------------------------------------------------------------------
# Ablation: flat step penalty (same per-step cost regardless of cargo)
# ---------------------------------------------------------------------------
# When True, every move costs FLAT_STEP_PENALTY * traffic regardless of whether
# the vehicle is empty, carrying parcels, or carrying a passenger. Used to test
# whether the TIERED penalty structure is what causes co-transport bundling.
# Routes models/logs/metrics to a separate '_flat' tag (see get_config_tag)
# so it never overwrites the main tiered-penalty results.
USE_FLAT_PENALTY  = False
FLAT_STEP_PENALTY = -0.20            # single per-tick cost when USE_FLAT_PENALTY is True

# Delivery rewards
REWARD_PASSENGER_DELIVERED = 20
REWARD_PARCEL_DELIVERED = 15
REWARD_PASSENGER_PICKUP = 0

# Episode
MAX_STEPS = 300

# Scenarios
SCENARIO_PEOPLE  = "people"
SCENARIO_PARCELS = "parcels"
SCENARIO_MIXED   = "mixed"

# The probability (per tick) that an empty slot generates a new entity
SPAWN_PROB_PASSENGER = 0.02
SPAWN_PROB_PARCEL = 0.10

# ---------------------------------------------------------------------------
# Patience / Deadline mechanics
# ---------------------------------------------------------------------------
# Master toggle. When False the env behaves identically to the baseline
# (no expiry, no urgency observation). Set to True for patience ablation study.
USE_PATIENCE = False

PATIENCE_LIMIT_PASSENGER   = 30    # ticks; passenger cancels if not picked up by then
PATIENCE_LIMIT_PARCEL      = 0     # DISABLED — parcels wait at locker indefinitely
DEADLINE_PARCEL_CARRY      = 80    # ticks of carry time; parcel expires if held longer

REWARD_PASSENGER_CANCELLED = -10   # harsh — lost a high-value customer
REWARD_PARCEL_EXPIRED      = -5    # moderate — you picked it up and failed to deliver

# ---------------------------------------------------------------------------
# Economic model (REPORTING ONLY — does NOT affect the RL reward)
# ---------------------------------------------------------------------------
# Used by metrics.py to translate deliveries and distance travelled into a
# revenue / cost / profit picture, plus an emissions proxy. These values are
# illustrative and tunable; they are applied post-hoc to evaluation rollouts
# so changing them never requires retraining.
#
#   revenue        = sum(passenger fares) + sum(parcel fees)
#   passenger fare = PASSENGER_BASE_FARE + PASSENGER_PER_KM_FARE * trip_distance
#                    (trip_distance = Manhattan distance origin->destination, in tiles)
#   parcel fee     = PARCEL_FLAT_FEE (flat, smaller than a typical passenger trip)
#   operating cost = OPERATING_COST_PER_KM * total_tiles_moved
#   profit         = revenue - operating cost
#   emissions (proxy) = total_tiles_moved (VKT) — CO2 is proportional to distance
PASSENGER_BASE_FARE   = 5.0    # flat pickup charge per passenger
PASSENGER_PER_KM_FARE = 1.0    # per tile of trip distance (Manhattan origin->dest)
PARCEL_FLAT_FEE       = 6.0    # flat fee per parcel delivered (< a typical passenger)
OPERATING_COST_PER_KM = 0.3    # fuel / wear cost per tile moved


# ---------------------------------------------------------------------------
# Config tag — identifies the model/log/metrics namespace for a run
# ---------------------------------------------------------------------------
# Centralised so every module (train, evaluate, metrics, summarize) agrees.
# The '_flat' suffix keeps the flat-penalty ablation's models, tensorboard
# logs and metrics JSON completely separate from the main tiered results.

def get_config_tag() -> str:
    tag = f"g{GRID_SIZE}_p{NUM_PASSENGERS}_par{NUM_PARCELS}"
    if USE_FLAT_PENALTY:
        tag += "_flat"
    return tag