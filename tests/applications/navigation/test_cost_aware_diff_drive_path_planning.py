import numpy as np

from robotics_algorithm.env.continuous_2d.diff_drive_2d_planning import DiffDrive2DPlanningWithCost
from robotics_algorithm.domain_algorithms.navigation.cost_aware_diff_drive_path_planning.cost_aware_diff_drive_path_planning import (
    CostAwareDiffDrivePlanner,
)


def test_cost_aware_planner_reaches_goal_without_collisions():
    env = DiffDrive2DPlanningWithCost(discrete_action=True)
    env.reset()
    env.cost_penalty = 3.0
    planner = CostAwareDiffDrivePlanner(env)

    success, actions, cost = planner.plan()

    assert success
    assert actions
    assert cost is not None and np.isfinite(cost)
    state = env.start_state.copy()
    for action in actions:
        state = env.state_transition_func(state, action)
        assert 0 < state[0] < env.size and 0 < state[1] < env.size
        assert env.is_state_valid(state)
    assert env.is_state_similar(state, env.goal_state)


def test_obstacle_heuristic_handles_obstacle_next_to_goal():
    env = DiffDrive2DPlanningWithCost(discrete_action=True)
    env.reset()
    env.obstacles = [[9.3, 9.0, 0.01]]
    planner = CostAwareDiffDrivePlanner(env)

    cache = planner._precompute_obstacle_heuristic(env.goal_state)

    assert cache[90, 90] == 0
    assert np.isinf(cache[91, 90])
