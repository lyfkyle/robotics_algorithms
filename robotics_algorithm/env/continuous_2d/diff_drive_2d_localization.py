import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal
from typing_extensions import override

from robotics_algorithm import utils
from robotics_algorithm.env.base_env import (
    ContinuousSpace,
    DistributionType,
    PartiallyObservableEnv,
    StochasticEnv,
)
from robotics_algorithm.env.continuous_2d.diff_drive_2d_env_base import DiffDrive2DEnv
from robotics_algorithm.utils import math_utils


class DiffDrive2DLocalization(DiffDrive2DEnv, StochasticEnv, PartiallyObservableEnv):
    """A differential drive robot must reach goal state in a 2d maze with obstacles.
       Adds transition stochasticity and partial observability to the original DiffDrive2DEnv.

    State: [x, y, theta]
    Action: [lin_vel, ang_vel]

    Continuous state space.
    Continuous action space.
    Stochastic transition.
    Partially observable.

    By default, observations are noisy [x, y, theta] measurements. With use_landmarks=True,
    observations are [range_0, bearing_0, range_1, bearing_1] for two fixed landmarks.
    Landmarks are at (0, 0) and (size, 0); both are always visible. Bearings are relative
    to the robot's heading, and landmark_obs_noise_std contains range and bearing standard
    deviations, in distance units and radians respectively. Gaussian noise is unbounded.
    """

    def __init__(
        self,
        size=10,
        robot_radius=0.2,
        action_dt=1.0,
        ref_path=None,
        discrete_action=False,
        state_transition_noise_std=[0.01, 0.01, 0.01],
        obs_noise_std=[0.05, 0.05, 0.05],
        use_landmarks=False,
        landmark_obs_noise_std=(0.1, 0.05),
    ):
        # * MRO ensures DiffDrive2DEnv methods are always checked first. However, during init, we manually init
        # * DiffDrive2DEnv last.
        StochasticEnv.__init__(self)
        PartiallyObservableEnv.__init__(self)
        DiffDrive2DEnv.__init__(self, size, robot_radius, action_dt, ref_path, discrete_action)

        self.state_transition_dist_type = DistributionType.GAUSSIAN.value
        self.state_transition_noise_var = np.array(state_transition_noise_std) ** 2
        self.state_transition_cov_matrix = np.eye(self.state_space.state_size)
        np.fill_diagonal(self.state_transition_cov_matrix, self.state_transition_noise_var)

        self.use_landmarks = use_landmarks

        self.observation_dist_type = DistributionType.GAUSSIAN.value
        if self.use_landmarks:
            landmark_noise = np.asarray(landmark_obs_noise_std, dtype=float)
            if (
                landmark_noise.shape != (2,)
                or not np.all(np.isfinite(landmark_noise))
                or np.any(landmark_noise <= 0)
            ):
                raise ValueError(
                    'landmark_obs_noise_std must contain positive finite range and bearing deviations'
                )
            self.landmark_poss = np.array([[0.0, 0.0], [float(size), 0.0]])
            # Each landmark contributes an independent range and bearing measurement.
            # obs = [r1, b1, r2, b2, ...] where ri is the range and bi is the bearing to landmark i
            self.observation_space = ContinuousSpace(low=[-np.inf] * (2 * len(self.landmark_poss)), high=[np.inf] * (2 * len(self.landmark_poss)))
            self.observation_var = np.tile(landmark_noise**2, len(self.landmark_poss))
        else:
            self.observation_space = ContinuousSpace(low=[-size, -size, -np.pi], high=[size, size, np.pi])
            self.observation_var = np.array(obs_noise_std) ** 2
        self.obs_cov_matrix = np.diag(self.observation_var)

    @override
    def state_transition_func(self, state, action) -> tuple[np.ndarray, np.ndarray]:
        mean_new_state = DiffDrive2DEnv.state_transition_func(self, state, action)
        return mean_new_state, self.state_transition_noise_var

    @override
    def observation_func(self, state) -> tuple[np.ndarray, np.ndarray]:
        if self.use_landmarks:
            delta = self.landmark_poss - state[:2]
            ranges = np.linalg.norm(delta, axis=1)
            # Convert the world-frame landmark direction to a robot-relative bearing.
            bearings = math_utils.normalize_angle(np.arctan2(delta[:, 1], delta[:, 0]) - state[2])
            # obs = [r1, b1, r2, b2, ...] where ri is the range and bi is the bearing to landmark i
            return np.column_stack((ranges, bearings)).reshape(-1), self.observation_var

        return state, self.observation_var

    @override
    def reward_func(self, state, action=None, new_state=None):
        # Reward function is not defined in localization environment.
        return 0

    @override
    def observation_jacobian(self, state: np.ndarray, observation: np.ndarray) -> np.ndarray:
        """Return observation jacobian matrix."""
        if self.use_landmarks:
            # For each world-frame landmark (lx, ly) and robot pose (x, y, theta):
            # dx = lx - x, dy = ly - y, r = sqrt(dx**2 + dy**2).
            # b = atan2(dy, dx) - theta.
            # H = [dr1/dx, dr1/dy, dr1/dtheta; 
            #      db1/dx, db1/dy, db1/dtheta; 
            #      dr2/dx, dr2/dy, dr2/dtheta; 
            #      db2/dx, db2/dy, db2/dtheta] 
            # dr1/dx = dr1/d(dx) * d(dx)/dx = dx/r * (-1) = -dx/r
            # dr1/dy = dr1/d(dy) * d(dy)/dy = dy/r * (-1) = -dy/r
            # dr1/dtheta = 0
            # * d\dx atan2(y, x) = -y / (x^2 + y^2), d\dy atan2(y, x) = x / (x^2 + y^2)
            # db1/dx = d(atan2(dy, dx) - theta)/d(dx) * d(dx)/dx = -dy / (dx^2 + dy^2) * -1 = dy / r^2
            # db1/dy = d(atan2(dy, dx) - theta)/d(dy) * d(dy)/dy = dx / (dx^2 + dy^2) * -1 = -dx / r^2
            # db1/dtheta = -1
            # Repeat for each landmark to fill the observation jacobian matrix.

            delta = self.landmark_poss - state[:2]
            ranges = np.linalg.norm(delta, axis=1)
            obs_jacobian = np.zeros((2 * len(self.landmark_poss), 3))
            obs_jacobian[0::2, :2] = -delta / ranges[:, None]  # dr/dx and dr/dy
            obs_jacobian[1::2, 0] = delta[:, 1] / ranges**2.  # db/dx
            obs_jacobian[1::2, 1] = -delta[:, 0] / ranges**2  # db/dy
            obs_jacobian[1::2, 2] = -1

            self.H = obs_jacobian
        else:
            self.H = np.eye(3, dtype=np.float32)

        return self.H

    @override
    def get_state_transition_prob(
        self, state: np.ndarray, action: np.ndarray, new_state: np.ndarray
    ) -> float:
        # ! since the state is continuous, we can only returns the pdf value. It is up to the consumer to
        # ! normalize to get a probability.
        mean, var = self.state_transition_func(state, action)
        return multivariate_normal.pdf(new_state, mean=mean, cov=np.diag(var))

    @override
    def get_observation_prob(self, state: np.ndarray, observation: np.ndarray) -> float:
        # ! since the state is continuous, we can only returns the pdf value. It is up to the consumer to
        # ! normalize to get a probability.
        mean, var = self.observation_func(state)
        return multivariate_normal.pdf(observation, mean=mean, cov=np.diag(var))

    def state_box_plus(self, state: np.ndarray, delta_state: np.ndarray) -> np.ndarray:
        """Perform the box plus operation on the state."""
        new_state = state + delta_state
        new_state[2] = math_utils.normalize_angle(new_state[2])
        return new_state

    def state_box_minus(self, state: np.ndarray, other_state: np.ndarray) -> np.ndarray:
        """Perform the box minus operation on the state."""
        delta_state = state - other_state
        delta_state[2] = math_utils.normalize_angle(delta_state[2])  # Wrap angle to [-pi, pi]
        return delta_state

    def prior_to_current_error_jacobian(self, prior_state, delta_state):
        """Map error-coordinate changes against predicted prior state to error-coordinate changes 
        against a current state.

        Used to transform covariance in iterative or error-state Kalman filters.
        delta_x is state_box_minus(current_state, predicted_state). The mapping
        is locally identity for additive errors, away from angle branch cuts.
        """
        G = np.eye(3, dtype=np.float32)
        G[2, 2] = 1  # Additive angle errors have a local derivative of 1.
        return G

    def observation_box_minus(self, obs: np.ndarray, other_obs: np.ndarray) -> np.ndarray:
        """Perform the box minus operation on the observation."""
        delta_obs = obs - other_obs
        if self.use_landmarks:
            # Only bearing residuals wrap; ranges remain ordinary distances.
            delta_obs[1::2] = math_utils.normalize_angle(delta_obs[1::2])
        else:
            delta_obs[2] = math_utils.normalize_angle(delta_obs[2])
        return delta_obs

    def add_state_path(self, path, id=None, interpolate=False):
        """Add a path for visualization.

        Args:
            path (np.ndarray(np.ndarray)): the path.
        """
        if id is None:
            self.path = path
        else:
            self.path_dict[id] = path

    def render(self, draw_start=True, draw_goal=False):
        if self.interactive_viz:
            if not self._fig_created:
                plt.ion()
                plt.figure(figsize=(10, 10), dpi=100)
                self._fig_created = True
        else:
            plt.figure(figsize=(10, 10), dpi=100)

        plt.clf()
        s = 1000 / self.size / 2
        for obstacle in self.obstacles:
            x, y, r = obstacle
            plt.scatter(
                x,
                y,
                s=(s * r * 2) ** 2,
                c='black',
                marker='o',
            )
        if self.use_landmarks:
            plt.scatter(
                self.landmark_poss[:, 0],
                self.landmark_poss[:, 1],
                marker='*',
                c='purple',
                s=100,
                label='Landmarks',
                clip_on=False,
                zorder=3,
            )
        if draw_goal:
            plt.scatter(
                self.goal_state[0],
                self.goal_state[1],
                s=(s * self.robot_radius * 2) ** 2,
                c='red',
                marker='o',
            )
        if draw_start:
            plt.scatter(
                self.start_state[0],
                self.start_state[1],
                s=(s * self.robot_radius * 2) ** 2,
                c='yellow',
                marker='o',
            )
        if self.path is not None:
            plt.plot(
                [s[0] for s in self.path],
                [s[1] for s in self.path],
                # s=(s * self.robot_radius * 2) ** 2,
                ms=(s * 0.01 * 2),
                c='green',
                marker='o',
            )

        for key, path in self.path_dict.items():
            plt.plot(
                [s[0] for s in path],
                [s[1] for s in path],
                # s=(s * self.robot_radius * 2) ** 2,
                ms=(s * 0.01 * 2),
                marker='o',
                label=key,
            )

        plt.xlim(0, self.size)
        plt.xticks(np.arange(self.size))
        plt.ylim(0, self.size)
        plt.yticks(np.arange(self.size))
        plt.legend()

        if self.interactive_viz:
            plt.pause(0.01)
        else:
            plt.show()
