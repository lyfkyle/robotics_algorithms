import time
import matplotlib.pyplot as plt
import numpy as np

from robotics_algorithm.env.base_env import BaseEnv
from robotics_algorithm.env.continuous_2d.omni_2d_planning import OmniDrive2DPlanning
from robotics_algorithm.core_algorithms.planning.motion_planning.BRRT_star import BRRTStar

# Initialize environment
env = OmniDrive2DPlanning()

# -------- Settings ------------
FIX_MAZE = True


# -------- Helper Functions -------------
def sample_func(env: BaseEnv):
    random_state = env.random_state()
    return random_state


def is_state_valid(env: BaseEnv, state: np.ndarray):
    return env.is_state_valid(state)


def is_edge_valid(env: BaseEnv, state1: np.ndarray, state2: np.ndarray):
    return env.is_state_transition_valid(state1, None, state2)


def vertex_expand_func(env: BaseEnv, state1: np.ndarray, state2: np.ndarray):
    path = env.extend(np.array(state1), np.array(state2))  # TODO refactor.
    path_len = np.linalg.norm(np.array(path[-1]) - np.array(state1))
    return path[-1], path_len


def distance_func(env, state1, state2):
    return np.linalg.norm(np.array(state1) - np.array(state2))


# -------- Main Code ----------
# add default obstacles
env.reset(random_env=not FIX_MAZE)
env.render()

# initialize planner
planner = BRRTStar(env, sample_func, vertex_expand_func, is_edge_valid, distance_func, num_of_samples=1000)

# run path planner
start = env.start_state
goal = env.goal_state
start_time = time.time()
res, shortest_path, shortest_path_len = planner.run(start, goal)
end_time = time.time()
print('TestBRRTStar, online takes {} seconds'.format(end_time - start_time))

# visualize tree
tree = planner.get_tree()
for state in tree.nodes:
    if state != tuple(goal.tolist()) and state != tuple(start.tolist()):
        env.add_state_samples(state)

if not res:
    print('TestBRRTStar, no path is available!')
else:
    # visualize path
    env.add_state_path(shortest_path, interpolate=True)
    print('TestBRRTStar, found path of len {}'.format(shortest_path_len))

env.render()

# plot path cost found so far vs iteration
plt.plot(planner.cost_history)
plt.xlabel('iteration')
plt.ylabel('best path cost found so far')
plt.title('TestBRRTStar cost history')
plt.show()
