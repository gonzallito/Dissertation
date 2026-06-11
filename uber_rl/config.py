# config.py

GRID_SIZE = 10

# Phase 1
NUM_PASSENGERS = 2
NUM_PARCELS = 2

# Step penalties (applied per tick when MOVING)
REWARD_STEP_EMPTY = -0.40            # no one and nothing in the car
REWARD_STEP_PARCEL_ONLY = -0.20      # carrying parcels but no passenger
REWARD_STEP_PASSENGER = -0.10        # carrying a passenger (with or without parcels)
REWARD_STEP_STAY = -0.05             # idling — cheap but not free (opportunity cost)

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
# (no expiry, no urgency observation). When True, two mechanics are active:
#   1. Passenger patience (wait time):  cancel if not picked up within PATIENCE_LIMIT_PASSENGER ticks
#   2. Parcel carry-time deadline:      expire if not delivered within DEADLINE_PARCEL_CARRY ticks of pickup
# Parcels have NO locker patience — they sit at the locker indefinitely until
# picked up. This keeps parcel routing simple while adding realistic passenger urgency.
USE_PATIENCE = True

PATIENCE_LIMIT_PASSENGER   = 50    # ticks; passenger cancels if not picked up by then
PATIENCE_LIMIT_PARCEL      = 0     # DISABLED — parcels wait at locker indefinitely
DEADLINE_PARCEL_CARRY      = 80    # ticks of carry time; parcel expires if held longer

REWARD_PASSENGER_CANCELLED = -10   # harsh — lost a high-value customer
REWARD_PARCEL_EXPIRED      = -5    # moderate — you picked it up and failed to deliver