"""
baselines.py — Non-RL baselines for the Manhattan delivery environment.

GreedyAgent: A nearest-task heuristic dispatcher that follows a fixed priority:
    1. Deliver onboard passenger (highest — never make a passenger wait in the car)
    2. Pickup waiting passenger (passengers are higher-reward + more urgent)
    3. Deliver onboard parcel (already invested in carrying it)
    4. Pickup waiting parcel (lowest — parcels are patient at the locker)

Within each tier: nearest target wins by Manhattan distance.
When no tasks exist (or already at target): moves randomly.
Patience-blind: ignores urgency observations, follows priority order only.

Usage:
    env = ManhattanEnv(scenario="mixed")
    greedy = GreedyAgent(env)
    action, _ = greedy.predict(obs, deterministic=True)
"""

import numpy as np


class GreedyAgent:
    """
    Greedy nearest-task baseline that mimics the SB3 model.predict() interface.

    Holds a reference to the environment so it can read entity state directly
    (positions, active/onboard flags) rather than decoding the normalized obs vector.
    """

    def __init__(self, env):
        self.env = env

    def predict(self, obs, deterministic=True):
        """
        Returns (action, None) to match the Stable-Baselines3 interface.

        Priority order:
            1. Deliver onboard passenger → drive to their destination
            2. Pickup waiting passenger  → drive to nearest waiting passenger origin
            3. Deliver onboard parcel    → drive to nearest onboard parcel destination
            4. Pickup waiting parcel     → drive to nearest waiting parcel origin
        
        If no active tasks exist, move randomly.
        """
        uber_pos = self.env.uber_pos.copy()
        target = None

        # --- Priority 1: Deliver onboard passenger ---
        for p in self.env.passengers:
            if p.is_active and p.onboard:
                target = p.destination
                break  # Only one passenger can be onboard at a time

        # --- Priority 2: Pickup waiting passenger ---
        if target is None:
            best_dist = float("inf")
            for p in self.env.passengers:
                if p.is_active and not p.onboard:
                    dist = self._manhattan(uber_pos, p.origin)
                    if dist < best_dist:
                        best_dist = dist
                        target = p.origin

        # --- Priority 3: Deliver onboard parcel ---
        if target is None:
            best_dist = float("inf")
            for parcel in self.env.parcels:
                if parcel.is_active and parcel.onboard:
                    dist = self._manhattan(uber_pos, parcel.destination)
                    if dist < best_dist:
                        best_dist = dist
                        target = parcel.destination

        # --- Priority 4: Pickup waiting parcel ---
        if target is None:
            best_dist = float("inf")
            for parcel in self.env.parcels:
                if parcel.is_active and not parcel.onboard:
                    dist = self._manhattan(uber_pos, parcel.origin)
                    if dist < best_dist:
                        best_dist = dist
                        target = parcel.origin

        # --- No active tasks: move randomly ---
        if target is None:
            action = self.env.action_space.sample()
            return action, None

        # --- Navigate toward target ---
        action = self._move_toward(uber_pos, target)
        return action, None

    def _manhattan(self, pos_a: np.ndarray, pos_b: np.ndarray) -> int:
        """Manhattan distance between two grid positions."""
        return int(abs(pos_a[0] - pos_b[0]) + abs(pos_a[1] - pos_b[1]))

    def _move_toward(self, current: np.ndarray, target: np.ndarray) -> int:
        """
        Pick the action that moves one step closer to target.
        Actions: 0=up (row-1), 1=down (row+1), 2=left (col-1), 3=right (col+1)

        Tie-breaking: prioritise the axis with the larger gap.
        If both axes are equal, prefer vertical movement (arbitrary but consistent).
        """
        dy = target[0] - current[0]  # row difference (positive = need to go down)
        dx = target[1] - current[1]  # col difference (positive = need to go right)

        # If already at target (shouldn't happen often), move randomly
        if dy == 0 and dx == 0:
            return self.env.action_space.sample()

        # Prioritise the axis with the larger absolute gap
        if abs(dy) >= abs(dx):
            # Move vertically
            return 1 if dy > 0 else 0  # down if positive, up if negative
        else:
            # Move horizontally
            return 3 if dx > 0 else 2  # right if positive, left if negative
