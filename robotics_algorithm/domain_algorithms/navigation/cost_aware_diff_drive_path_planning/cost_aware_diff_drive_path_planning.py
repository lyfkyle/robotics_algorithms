"""Cost-aware Hybrid A* planning for a differential-drive environment."""

import math
from collections import deque

import numpy as np

from robotics_algorithm.env.base_env import SpaceType
from robotics_algorithm.env.continuous_2d.diff_drive_2d_planning import DiffDrive2DPlanningWithCost
from robotics_algorithm.core_algorithms.planning.path_planning.hybrid_a_star import HybridAStar
from robotics_algorithm.utils import math_utils

OBST_CACHE_RES = 0.1


class CostAwareDiffDrivePlanner:
    """Combine the differential-drive cost map and heuristics with Hybrid A*."""

    def __init__(self, env: DiffDrive2DPlanningWithCost):
        if env.action_space.type != SpaceType.DISCRETE.value:
            raise ValueError('Cost-aware Hybrid A* requires discrete actions.')
        self.env = env

    def plan(self):
        """Plan from the reset environment's start to its goal.

        Returns the Hybrid A* result: success, action sequence, and reported cost.
        The action sequence and cost are None if no path is found.
        """
        env = self.env
        goal = env.goal_state
        obstacle_heuristic = self._precompute_obstacle_heuristic(goal)

        def heuristic(state, goal):
            x = math.floor(state[0] / OBST_CACHE_RES)
            y = math.floor(state[1] / OBST_CACHE_RES)
            distance = math.hypot(goal[0] - state[0], goal[1] - state[1])
            distance += 0.5 * math_utils.normalize_angle(state[2] - goal[2])
            return max(distance, obstacle_heuristic[x, y])

        planner = HybridAStar(env, heuristic, env.calc_state_key)
        return planner.run(env.start_state, goal)

    def _precompute_obstacle_heuristic(self, goal):
        env = self.env
        size = round(env.size / OBST_CACHE_RES)
        cache = np.full((size, size), -1.0, dtype=np.float32)
        gx = math.floor(goal[0] / OBST_CACHE_RES)
        gy = math.floor(goal[1] / OBST_CACHE_RES)
        cache[gx, gy] = 0
        queue = deque([(gx + 1, gy, 0), (gx - 1, gy, 0), (gx, gy + 1, 0), (gx, gy - 1, 0)])

        while queue:
            x, y, previous = queue.popleft()
            if x < 0 or x >= size or y < 0 or y >= size or cache[x, y] >= 0:
                continue

            state = (x * OBST_CACHE_RES, y * OBST_CACHE_RES, 0)
            if not env.is_state_valid(state):
                cache[x, y] = np.inf
                continue

            cost = OBST_CACHE_RES * (1.0 + env.cost_penalty * env.get_cost(state) / env.max_cost)
            value = previous + cost
            cache[x, y] = value
            queue.extend([(x + 1, y, value), (x - 1, y, value), (x, y + 1, value), (x, y - 1, value)])

        cache[cache < 0] = np.inf
        return cache
