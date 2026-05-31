# config.py

GRID_SIZE = 10

# Phase 1
NUM_PASSENGERS = 2
NUM_PARCELS = 2

# Step penalties
REWARD_STEP_EMPTY = -0.40            # no one and nothing in the car
REWARD_STEP_PARCEL_ONLY = -0.20      # carrying parcels but no passenger
REWARD_STEP_PASSENGER = -0.10        # carrying a passenger (with or without parcels)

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
# (no expiry, no urgency observation). When True, two new mechanics are active:
#   1. Passenger patience (wait time):    cancel if not picked up within PATIENCE_LIMIT_PASSENGER ticks
#   2. Parcel carry-time deadline:        expire if not delivered within DEADLINE_PARCEL_CARRY ticks of pickup
USE_PATIENCE = False

PATIENCE_LIMIT_PASSENGER   = 30    # ticks; passenger cancels if not picked up by then
DEADLINE_PARCEL_CARRY      = 40    # ticks of carry time; parcel expires if held longer
REWARD_PASSENGER_CANCELLED = -10   # half of REWARD_PASSENGER_DELIVERED
REWARD_PARCEL_EXPIRED      = -8    # ~half of REWARD_PARCEL_DELIVERED