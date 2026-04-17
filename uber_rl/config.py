# config.py

GRID_SIZE = 10

# Phase 1
NUM_PASSENGERS = 2
NUM_PARCELS = 2

# Step penalties
REWARD_STEP_EMPTY = -0.6             # no one and nothing in the car
REWARD_STEP_PARCEL_ONLY = -0.35       # carrying parcels but no passenger
REWARD_STEP_PASSENGER = -0.25        # carrying a passenger (with or without parcels)

# Delivery rewards
REWARD_PASSENGER_DELIVERED = 20
REWARD_PARCEL_DELIVERED = 10
REWARD_PASSENGER_PICKUP = 0

# Episode
MAX_STEPS = 200

# Scenarios
SCENARIO_PEOPLE  = "people"
SCENARIO_PARCELS = "parcels"
SCENARIO_MIXED   = "mixed"
