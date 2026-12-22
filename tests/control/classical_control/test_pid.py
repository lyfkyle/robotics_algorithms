from types import SimpleNamespace

import numpy as np

from robotics_algorithm.core_algorithms.control.classical_control.pid import PID
from robotics_algorithm.env.base_env import SpaceType


def test_pid_combines_proportional_integral_and_derivative_terms():
    continuous_space = SimpleNamespace(type=SpaceType.CONTINUOUS.value)
    env = SimpleNamespace(
        state_space=continuous_space,
        action_space=continuous_space,
        goal_state=np.array([1.0]),
    )
    controller = PID(env, Kp=2.0, Ki=0.5, Kd=1.0)

    np.testing.assert_allclose(controller.run(np.array([0.0])), np.array([3.5]))
    np.testing.assert_allclose(controller.run(np.array([0.5])), np.array([1.25]))
