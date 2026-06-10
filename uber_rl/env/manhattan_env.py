import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass
from typing import List
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Passenger:
    origin: np.ndarray = None       # where they spawn and wait
    destination: np.ndarray = None  # where they need to go
    is_active: bool = False         # MASK: True if waiting or onboard, False if slot is empty
    onboard: bool = False
    delivered: bool = False
    
    # --- Metrics Tracking ---
    spawn_tick: int = 0             # The exact tick the passenger appeared
    pickup_tick: int = 0            # The exact tick they were picked up
    wait_time: int = 0              # Passive tracker for how long they waited

@dataclass
class Parcel:
    origin: np.ndarray = None
    destination: np.ndarray = None
    is_active: bool = False         # MASK: True if waiting or onboard
    onboard: bool = False
    delivered: bool = False
    
    # --- Metrics Tracking ---
    spawn_tick: int = 0
    pickup_tick: int = 0
    wait_time: int = 0
    
# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class ManhattanEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, scenario: str = config.SCENARIO_MIXED):
        super().__init__()
        self.scenario = scenario
        self.grid_size = config.GRID_SIZE
        self.max_steps = config.MAX_STEPS

        # how many of each entity based on scenario
        self.num_passengers = config.NUM_PASSENGERS if scenario != config.SCENARIO_PARCELS else 0
        self.num_parcels    = config.NUM_PARCELS    if scenario != config.SCENARIO_PEOPLE  else 0

        # action space: 0=up, 1=down, 2=left, 3=right, 4=stay
        self.action_space = spaces.Discrete(5)

        # observation space
        obs_size = self._get_obs_size()
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0, # Everything is normalized between 0 and 1
            shape=(obs_size,),
            dtype=np.float32
        )

        # placeholders — reset() fills these
        self.uber_pos:      np.ndarray       = None
        self.passengers:    List[Passenger]  = []
        self.parcels:       List[Parcel]     = []
        self.traffic_grid:  np.ndarray       = None
        self.current_step:  int              = 0

    def _get_obs_size(self) -> int:
        # uber position: 2
        # per passenger: origin(2) + dest(2) + is_active(1) + onboard(1) + delivered(1) [+ wait_urgency(1) if USE_PATIENCE]
        # per parcel:    origin(2) + dest(2) + is_active(1) + onboard(1) + delivered(1) [+ carry_urgency(1) if USE_PATIENCE]
        # traffic grid:  grid_size * grid_size (flattened)
        per_slot = 8 if config.USE_PATIENCE else 7
        base_size = 2 + (self.num_passengers * per_slot) + (self.num_parcels * per_slot)
        traffic_size = self.grid_size * self.grid_size
        return base_size + traffic_size
    
    def _generate_traffic(self):
        """
        Generates a city traffic grid that scales with self.grid_size.
        1 = Clear road, 2 = Moderate traffic (Cross Streets), 3 = Heavy traffic (Main Avenues)

        Avenues / cross streets are placed every 5 cells starting at index 4,
        so the same template applies to 10x10, 20x20, etc.
        """
        traffic = np.ones((self.grid_size, self.grid_size), dtype=np.float32)

        # Indices: [4, 9, 14, 19, ...] capped to fit the grid
        avenue_idx = list(range(4, self.grid_size, 5))

        # Create Vertical "Main Avenues" (Heavy Traffic)
        for col in avenue_idx:
            traffic[:, col] = 3.0

        # Create Horizontal "Cross Streets" (Moderate Traffic)
        for row in avenue_idx:
            # Use np.maximum so we don't overwrite the heavy traffic intersections
            traffic[row, :] = np.maximum(traffic[row, :], 2.0)

        return traffic
    
    def _attempt_spawn(self):
        """Randomly spawns new entities into inactive slots based on probability."""
        # Helper to get a random position that isn't currently occupied
        def random_pos():
            return np.array([
                self.np_random.integers(0, self.grid_size),
                self.np_random.integers(0, self.grid_size)
            ], dtype=np.float32)

        # Try to spawn passengers
        for p in self.passengers:
            if not p.is_active:
                if self.np_random.random() < config.SPAWN_PROB_PASSENGER:
                    p.origin = random_pos()
                    p.destination = random_pos()
                    p.is_active = True
                    p.onboard = False
                    p.delivered = False
                    p.spawn_tick = self.current_step
                    p.wait_time = 0
                    self.total_passengers_spawned += 1

        # Try to spawn parcels
        for parcel in self.parcels:
            if not parcel.is_active:
                if self.np_random.random() < config.SPAWN_PROB_PARCEL:
                    parcel.origin = random_pos()
                    parcel.destination = random_pos()
                    parcel.is_active = True
                    parcel.onboard = False
                    parcel.delivered = False
                    parcel.spawn_tick = self.current_step
                    parcel.wait_time = 0
                    self.total_parcels_spawned += 1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Uber starts at a random position
        self.uber_pos = np.array([
            self.np_random.integers(0, self.grid_size),
            self.np_random.integers(0, self.grid_size)
        ], dtype=np.float32)

        # Initialize slots with INACTIVE placeholder entities
        self.passengers = [Passenger() for _ in range(self.num_passengers)]
        self.parcels = [Parcel() for _ in range(self.num_parcels)]
            
        # Initialize the traffic grid and clock
        self.traffic_grid = self._generate_traffic()
        self.current_step = 0

        # --- Demand counters (used for true delivery rates in metrics) ---
        # These count every entity that ever appeared during the shift,
        # regardless of whether it was eventually delivered or not.
        self.total_passengers_spawned = 0
        self.total_parcels_spawned = 0

        # --- Patience / deadline counters ---
        # Always present so downstream code (evaluate.py, metrics.py) doesn't
        # need to branch on USE_PATIENCE. They simply stay at 0 in baseline mode.
        self.total_passengers_cancelled = 0
        self.total_parcels_expired = 0

        # Roll the dice to see if anyone is waiting right at the start of the episode
        self._attempt_spawn()

        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        obs = []

        # Uber position normalized
        obs.extend(self.uber_pos / (self.grid_size - 1))

        # Per-slot dimensionality (8 if patience features active, else 7)
        slot_dims = 8 if config.USE_PATIENCE else 7

        # Passenger states
        for p in self.passengers:
            if p.is_active:
                obs.extend(p.origin / (self.grid_size - 1))
                obs.extend(p.destination / (self.grid_size - 1))
                obs.append(1.0)                 # is_active = True
                obs.append(float(p.onboard))
                obs.append(float(p.delivered))
                if config.USE_PATIENCE:
                    # Wait urgency: fraction of patience window already consumed.
                    # 0.0 once onboard (timer freezes on pickup).
                    if not p.onboard:
                        obs.append(min(p.wait_time / config.PATIENCE_LIMIT_PASSENGER, 1.0))
                    else:
                        obs.append(0.0)
            else:
                # Mask out inactive slots with zeros so the network ignores them
                obs.extend([0.0] * slot_dims)

        # Parcel states
        for parcel in self.parcels:
            if parcel.is_active:
                obs.extend(parcel.origin / (self.grid_size - 1))
                obs.extend(parcel.destination / (self.grid_size - 1))
                obs.append(1.0)                 # is_active = True
                obs.append(float(parcel.onboard))
                obs.append(float(parcel.delivered))
                if config.USE_PATIENCE:
                    # Urgency signal for parcels:
                    # - Onboard: carry-time fraction (how close to expiry)
                    # - At locker: locker wait fraction if PATIENCE_LIMIT_PARCEL > 0, else 0.0
                    if parcel.onboard:
                        carry_time = self.current_step - parcel.pickup_tick
                        obs.append(min(carry_time / config.DEADLINE_PARCEL_CARRY, 1.0))
                    elif config.PATIENCE_LIMIT_PARCEL > 0:
                        obs.append(min(parcel.wait_time / config.PATIENCE_LIMIT_PARCEL, 1.0))
                    else:
                        obs.append(0.0)  # no locker urgency when patience disabled
            else:
                # Mask out inactive slots
                obs.extend([0.0] * slot_dims)

        # Traffic states
        normalized_traffic = self.traffic_grid.flatten() / 3.0
        obs.extend(normalized_traffic)

        return np.array(obs, dtype=np.float32)
    
    def step(self, action: int):
        reward = 0.0

        # ---------------------------------------------------------------
        # 1. Movement (0=up, 1=down, 2=left, 3=right, 4=stay)
        # ---------------------------------------------------------------
        is_staying = (action == 4)

        if not is_staying:
            new_pos = self.uber_pos.copy()
            if action == 0:   new_pos[0] = max(0, self.uber_pos[0] - 1)
            elif action == 1: new_pos[0] = min(self.grid_size - 1, self.uber_pos[0] + 1)
            elif action == 2: new_pos[1] = max(0, self.uber_pos[1] - 1)
            elif action == 3: new_pos[1] = min(self.grid_size - 1, self.uber_pos[1] + 1)
            self.uber_pos = new_pos
        
        uber_y = int(self.uber_pos[0])
        uber_x = int(self.uber_pos[1])
        uber = (uber_y, uber_x)

        # ---------------------------------------------------------------
        # 2. Time (Tick) Calculation & Wait Time Tracking
        # ---------------------------------------------------------------
        # Staying = 1 tick (parked, no traffic). Moving = traffic_multiplier ticks.
        if is_staying:
            traffic_multiplier = 1
        else:
            traffic_multiplier = int(self.traffic_grid[uber_y, uber_x])
        self.current_step += traffic_multiplier

        # Actively increase the wait time for anyone waiting in the city
        for p in self.passengers:
            if p.is_active and not p.onboard:
                p.wait_time += traffic_multiplier
                
        for parcel in self.parcels:
            if parcel.is_active and not parcel.onboard:
                parcel.wait_time += traffic_multiplier

        # ---------------------------------------------------------------
        # 3. Auto interact (Pickups/Dropoffs)
        # ---------------------------------------------------------------
        # --- passenger pickup ---
        if self.scenario != config.SCENARIO_PARCELS:
            passenger_onboard = any(p.onboard for p in self.passengers if p.is_active)
            for p in self.passengers:
                if (p.is_active and not p.onboard 
                        and tuple(p.origin.astype(int)) == uber 
                        and not passenger_onboard):
                    p.onboard = True
                    p.pickup_tick = self.current_step
                    passenger_onboard = True
                    reward += config.REWARD_PASSENGER_PICKUP

        # --- parcel pickup ---
        if self.scenario != config.SCENARIO_PEOPLE:
            for parcel in self.parcels:
                if (parcel.is_active and not parcel.onboard 
                        and tuple(parcel.origin.astype(int)) == uber):
                    parcel.onboard = True
                    parcel.pickup_tick = self.current_step

        # --- passenger dropoff ---
        if self.scenario != config.SCENARIO_PARCELS:
            for p in self.passengers:
                if p.is_active and p.onboard and tuple(p.destination.astype(int)) == uber:
                    p.onboard = False
                    p.delivered = True
                    reward += config.REWARD_PASSENGER_DELIVERED
                    # SLOT RECYCLING: The ride is over, free up the slot for a new spawn!
                    p.is_active = False 

        # --- parcel dropoff ---
        if self.scenario != config.SCENARIO_PEOPLE:
            for parcel in self.parcels:
                if parcel.is_active and parcel.onboard and tuple(parcel.destination.astype(int)) == uber:
                    parcel.onboard = False
                    parcel.delivered = True
                    reward += config.REWARD_PARCEL_DELIVERED
                    # SLOT RECYCLING
                    parcel.is_active = False 

        # ---------------------------------------------------------------
        # 3b. Patience / Deadline expiry (only when USE_PATIENCE is True)
        # ---------------------------------------------------------------
        # Runs AFTER pickup/dropoff so an arrival in time still saves the request.
        if config.USE_PATIENCE:
            # Passenger patience: cancel any waiting passenger whose timer expired
            if self.scenario != config.SCENARIO_PARCELS:
                for p in self.passengers:
                    if (p.is_active and not p.onboard
                            and p.wait_time >= config.PATIENCE_LIMIT_PASSENGER):
                        p.is_active = False
                        self.total_passengers_cancelled += 1
                        reward += config.REWARD_PASSENGER_CANCELLED

            # Parcel locker patience: expire any parcel waiting too long at locker
            # Only active when PATIENCE_LIMIT_PARCEL > 0
            if self.scenario != config.SCENARIO_PEOPLE and config.PATIENCE_LIMIT_PARCEL > 0:
                for parcel in self.parcels:
                    if (parcel.is_active and not parcel.onboard
                            and parcel.wait_time >= config.PATIENCE_LIMIT_PARCEL):
                        parcel.is_active = False
                        self.total_parcels_expired += 1
                        reward += config.REWARD_PARCEL_EXPIRED

            # Parcel carry deadline: expire any onboard parcel held too long
            if self.scenario != config.SCENARIO_PEOPLE:
                for parcel in self.parcels:
                    if parcel.is_active and parcel.onboard:
                        carry_time = self.current_step - parcel.pickup_tick
                        if carry_time >= config.DEADLINE_PARCEL_CARRY:
                            parcel.is_active = False
                            parcel.onboard = False
                            self.total_parcels_expired += 1
                            reward += config.REWARD_PARCEL_EXPIRED

        # ---------------------------------------------------------------
        # 4. Step Penalty (stay = flat cheap cost; move = cargo-dependent × traffic)
        # ---------------------------------------------------------------
        if is_staying:
            # Staying is cheap regardless of cargo state — no movement, no fuel burn
            reward += config.REWARD_STEP_STAY
        else:
            if self.scenario != config.SCENARIO_PARCELS:
                passenger_onboard = any(p.onboard for p in self.passengers if p.is_active)
            else:
                passenger_onboard = False

            has_parcels = any(parcel.onboard for parcel in self.parcels if parcel.is_active)

            if passenger_onboard:
                base_penalty = config.REWARD_STEP_PASSENGER
            elif has_parcels:
                base_penalty = config.REWARD_STEP_PARCEL_ONLY
            else:
                base_penalty = config.REWARD_STEP_EMPTY

            reward += (base_penalty * traffic_multiplier)

        # ---------------------------------------------------------------
        # 5. Spawning & Termination
        # ---------------------------------------------------------------
        # Roll the dice to see if new demand appears in any newly empty slots
        self._attempt_spawn()

        # The episode is a continuous shift. It never "terminates" early from success.
        terminated = False
        
        # It only ends when the driver's shift (max_steps) is over.
        truncated = self.current_step >= self.max_steps

        return self._get_obs(), reward, terminated, truncated, {}
    
    def render(self):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        uber = tuple(self.uber_pos.astype(int))

        # mark parcel origins and destinations
        for i, parcel in enumerate(self.parcels):
            if parcel.is_active:
                if not parcel.delivered:
                    if not parcel.onboard:
                        r, c = parcel.origin.astype(int)
                        grid[r][c] = f"L"           # locker with parcel waiting
                    r, c = parcel.destination.astype(int)
                    grid[r][c] = f"D"               # dropoff locker

        # mark passengers
        for i, p in enumerate(self.passengers):
            if p.is_active:
                if not p.delivered:
                    if not p.onboard:
                        r, c = p.origin.astype(int)
                        grid[r][c] = "P"            # passenger waiting
                    r, c = p.destination.astype(int)
                    grid[r][c] = "X"               # passenger destination

        # mark uber (always on top)
        grid[uber[0]][uber[1]] = "U"

        # print
        print(f"\nTick: {self.current_step} / {self.max_steps}")
        print("+" + "---" * self.grid_size + "+")
        for r in range(self.grid_size):
            row_str = ""
            for c in range(self.grid_size):
                # Visualize traffic levels lightly in the background if empty
                if grid[r][c] == ".":
                    if self.traffic_grid[r, c] == 3:
                        row_str += ":::  " # Heavy
                    elif self.traffic_grid[r, c] == 2:
                        row_str += "::   " # Moderate
                    else:
                        row_str += ".    " # Clear
                else:
                    row_str += grid[r][c] + "    "
            print("| " + row_str + "|")
        print("+" + "---" * self.grid_size + "+")

        # legend
        passenger_onboard = any(p.onboard for p in self.passengers)
        parcels_onboard   = [i for i, parcel in enumerate(self.parcels) if parcel.onboard]
        print(f"U=uber  P=passenger waiting  X=passenger dest  L=locker  D=dropoff  :=traffic")
        print(f"Passenger onboard: {passenger_onboard}")
        print(f"Parcels onboard:   {parcels_onboard}")

if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    print("=" * 40)
    for scenario in [config.SCENARIO_PEOPLE, config.SCENARIO_PARCELS, config.SCENARIO_MIXED]:
        print(f"\nChecking scenario: {scenario}")
        env = ManhattanEnv(scenario=scenario)
        check_env(env, warn=True)
        print(f"check_env passed for: {scenario}")
    print("\n" + "=" * 40)

    # visual random rollout on mixed scenario
    print("\nRandom rollout — MIXED scenario:")
    env = ManhattanEnv(scenario=config.SCENARIO_MIXED)
    obs, _ = env.reset(seed=42)
    env.render()

    total_reward = 0
    for step_num in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        print(f"\nAction: {['up','down','left','right','stay'][action]}  |  reward: {reward:.2f}  |  total: {total_reward:.2f}")
        env.render()
        if terminated or truncated:
            print("\nEpisode finished!")
            break