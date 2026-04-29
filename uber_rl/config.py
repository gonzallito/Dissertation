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
REWARD_PARCEL_DELIVERED = 10
REWARD_PASSENGER_PICKUP = 0

# Episode
MAX_STEPS = 300

# Scenarios
SCENARIO_PEOPLE  = "people"
SCENARIO_PARCELS = "parcels"
SCENARIO_MIXED   = "mixed"

# The probability (per tick) that an empty slot generates a new entity
SPAWN_PROB_PASSENGER = 0.05  # 5% chance per tick
SPAWN_PROB_PARCEL = 0.10     # 10% chance per tick (parcels spawn faster)