import numpy as np

from robotics_algorithm.env.inverted_pendulum import InvertedPendulumEnv
from robotics_algorithm.core_algorithms.control.optimal_control.convex_mpc import ConvexMPC

# discrete time model
env = InvertedPendulumEnv(mode='swing_up')
env.reset()
print('cur_state: ', env.cur_state)
env.render()

# initialize controller
controller = ConvexMPC(env, horizon=20)

# run controller
state = env.cur_state
path = [state]
while True:
    action = controller.run(state)
    next_state, reward, term, trunc, info = env.step(action)
    print(state, action, next_state, reward, term, trunc, info, env.step_cnt)
    env.render()

    state = next_state

    if term or trunc:
        break
