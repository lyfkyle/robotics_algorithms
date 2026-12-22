import time

from robotics_algorithm.env.continuous_2d.diff_drive_2d_planning import DiffDrive2DPlanningWithCost
from robotics_algorithm.domain_algorithms.navigation.cost_aware_diff_drive_path_planning.cost_aware_diff_drive_path_planning import (
    CostAwareDiffDrivePlanner,
)


def main():
    env = DiffDrive2DPlanningWithCost(discrete_action=True)
    env.reset()
    env.cost_penalty = 3.0
    env.render()

    planner = CostAwareDiffDrivePlanner(env)
    start_time = time.perf_counter()
    success, actions, cost = planner.plan()
    print(f'Planning took {time.perf_counter() - start_time:.2f} seconds.')

    if not success:
        raise RuntimeError('No path found.')

    print(f'Found a path with cost {cost}.')
    env.add_action_path(actions)
    env.render(title='path_with_cost_penalty')


if __name__ == '__main__':
    main()
