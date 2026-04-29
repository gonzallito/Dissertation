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
    origin: np.ndarray          # where they spawn and wait
    destination: np.ndarray     # where they need to go
    onboard: bool = False
    delivered: bool = False

@dataclass
class Parcel:
    origin: np.ndarray          # pickup locker position
    destination: np.ndarray     # dropoff locker position
    onboard: bool = False
    delivered: bool = False
    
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

        # action space: 0=up, 1=down, 2=left, 3=right
        self.action_space = spaces.Discrete(4)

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
        # per passenger: origin(2) + destination(2) + onboard(1) + delivered(1) = 6
        # per parcel:    origin(2) + destination(2) + onboard(1) + delivered(1) = 6
        # traffic grid:  grid_size * grid_size (flattened)
        base_size = 2 + (self.num_passengers * 6) + (self.num_parcels * 6)
        traffic_size = self.grid_size * self.grid_size
        return base_size + traffic_size
    
    def _generate_traffic(self):
        """
        Generates a grid representing time-cost multipliers.
        1 = Clear road (1 tick), 2 = Moderate traffic, 3 = Heavy traffic.
        """
        traffic = np.ones((self.grid_size, self.grid_size), dtype=np.float32)
        
        # Create a vertical "Avenue" of heavy traffic in the middle
        mid = self.grid_size // 2
        traffic[:, mid] = 3.0 
        traffic[:, mid - 1] = 2.0
        
        return traffic

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        used_positions = set()

        def random_pos():
            while True:
                pos = tuple(self.np_random.integers(0, self.grid_size, size=2))
                if pos not in used_positions:
                    used_positions.add(pos)
                    return np.array(pos, dtype=np.float32)

        # uber starts at a random position
        self.uber_pos = random_pos()

        # spawn passengers
        self.passengers = []
        for _ in range(self.num_passengers):
            origin      = random_pos()
            destination = random_pos()
            self.passengers.append(Passenger(origin=origin, destination=destination))

        # spawn parcels
        self.parcels = []
        for _ in range(self.num_parcels):
            origin      = random_pos()
            destination = random_pos()
            self.parcels.append(Parcel(origin=origin, destination=destination))
            
        # Initialize the traffic grid for the episode
        self.traffic_grid = self._generate_traffic()
        
        # Global clock (Ticks)
        self.current_step = 0

        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        obs = []

        # uber position normalized to [0, 1]
        obs.extend(self.uber_pos / (self.grid_size - 1))

        # passenger states
        for p in self.passengers:
            obs.extend(p.origin      / (self.grid_size - 1))
            obs.extend(p.destination / (self.grid_size - 1))
            obs.append(float(p.onboard))
            obs.append(float(p.delivered))

        # parcel states
        for parcel in self.parcels:
            obs.extend(parcel.origin      / (self.grid_size - 1))
            obs.extend(parcel.destination / (self.grid_size - 1))
            obs.append(float(parcel.onboard))
            obs.append(float(parcel.delivered))

        # traffic states (flattened and normalized by the max traffic value of 3.0)
        normalized_traffic = self.traffic_grid.flatten() / 3.0
        obs.extend(normalized_traffic)

        return np.array(obs, dtype=np.float32)
    
    def step(self, action: int):
        reward = 0.0

        # ---------------------------------------------------------------
        # 1. Movement (0=up, 1=down, 2=left, 3=right)
        # ---------------------------------------------------------------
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
        # 2. Time (Tick) Calculation
        # ---------------------------------------------------------------
        traffic_multiplier = self.traffic_grid[uber_y, uber_x]
        self.current_step += int(traffic_multiplier)

        # ---------------------------------------------------------------
        # 3. Auto interact (Pickups/Dropoffs)
        # ---------------------------------------------------------------
        # --- passenger pickup ---
        if self.scenario != config.SCENARIO_PARCELS:
            passenger_onboard = any(p.onboard for p in self.passengers)
            for p in self.passengers:
                # Capacity Constraint: Can only pick up if no passenger is currently onboard
                if (not p.onboard and not p.delivered
                        and tuple(p.origin.astype(int)) == uber
                        and not passenger_onboard):
                    p.onboard = True
                    passenger_onboard = True
                    reward += config.REWARD_PASSENGER_PICKUP

        # --- parcel pickup ---
        if self.scenario != config.SCENARIO_PEOPLE:
            for parcel in self.parcels:
                # Infinite parcel capacity constraint applied here
                if (not parcel.onboard and not parcel.delivered
                        and tuple(parcel.origin.astype(int)) == uber):
                    parcel.onboard = True

        # --- passenger dropoff ---
        if self.scenario != config.SCENARIO_PARCELS:
            for p in self.passengers:
                if (p.onboard and tuple(p.destination.astype(int)) == uber):
                    p.onboard   = False
                    p.delivered = True
                    reward += config.REWARD_PASSENGER_DELIVERED

        # --- parcel dropoff ---
        if self.scenario != config.SCENARIO_PEOPLE:
            for parcel in self.parcels:
                if (parcel.onboard and tuple(parcel.destination.astype(int)) == uber):
                    parcel.onboard   = False
                    parcel.delivered = True
                    reward += config.REWARD_PARCEL_DELIVERED

        # ---------------------------------------------------------------
        # 4. Multiplicative Step Penalty
        # ---------------------------------------------------------------
        if self.scenario != config.SCENARIO_PARCELS:
            passenger_onboard = any(p.onboard for p in self.passengers)
        else:
            passenger_onboard = False

        has_parcels = any(parcel.onboard for parcel in self.parcels)

        if passenger_onboard:
            base_penalty = config.REWARD_STEP_PASSENGER
        elif has_parcels:
            base_penalty = config.REWARD_STEP_PARCEL_ONLY
        else:
            base_penalty = config.REWARD_STEP_EMPTY

        # Apply traffic impedance to the step penalty
        reward += (base_penalty * traffic_multiplier)

        # ---------------------------------------------------------------
        # 5. Termination
        # ---------------------------------------------------------------
        passengers_done = all(p.delivered for p in self.passengers)
        parcels_done    = all(parcel.delivered for parcel in self.parcels)
        terminated      = passengers_done and parcels_done
        
        # Truncate based on ticks burned, not physical steps taken
        truncated       = self.current_step >= self.max_steps

        return self._get_obs(), reward, terminated, truncated, {}
    
    def render(self):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        uber = tuple(self.uber_pos.astype(int))

        # mark parcel origins and destinations
        for i, parcel in enumerate(self.parcels):
            if not parcel.delivered:
                if not parcel.onboard:
                    r, c = parcel.origin.astype(int)
                    grid[r][c] = f"L"           # locker with parcel waiting
                r, c = parcel.destination.astype(int)
                grid[r][c] = f"D"               # dropoff locker

        # mark passengers
        for i, p in enumerate(self.passengers):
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
        print(f"\nAction: {['up','down','left','right'][action]}  |  reward: {reward:.2f}  |  total: {total_reward:.2f}")
        env.render()
        if terminated or truncated:
            print("\nEpisode finished!")
            break