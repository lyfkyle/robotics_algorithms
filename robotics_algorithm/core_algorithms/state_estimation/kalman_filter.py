import math
import numpy as np

from robotics_algorithm.env.base_env import BaseEnv, EnvType, FunctionType, DistributionType


class KalmanFilter:
    """Linear Kalman filter for a Gaussian state-estimation environment."""

    def __init__(self, env: BaseEnv):
        """Initialize the filter for a linear Gaussian environment.

        The filter uses the models `s_next = A @ s + B @ a + sigma` and
        `obs = H @ s + delta`.

        Args:
            env (BaseEnv): Environment with linear state-transition and observation models
                and Gaussian noise.
        """
        # Validate the environment assumptions.
        assert env.state_transition_type == EnvType.STOCHASTIC.value
        assert env.observability == EnvType.PARTIALLY_OBSERVABLE.value
        assert env.state_transition_func_type == FunctionType.LINEAR.value
        assert env.observation_func_type == FunctionType.LINEAR.value
        assert env.state_transition_dist_type == DistributionType.GAUSSIAN.value
        assert env.observation_dist_type == DistributionType.GAUSSIAN.value

        self.env = env

        # Cache the linear transition and observation models.
        # state_transition_func: s_next = A @ s + B @ a + sigma
        self.A, self.B = env.state_transition_jacobian(
            None, None
        )  # As state transition is linear, A and B are constant
        self.R = env.state_transition_covariance_matrix

        # Observation model: obs = H @ s + delta
        self.H = env.observation_jacobian(None, None)  # As observation is linear, H are constant
        self.Q = env.observation_covariance_matrix

        self.state = np.array(env.cur_state)
        self.state_cov = np.eye(env.state_space.state_size)

    def set_initial_state(self, state: np.ndarray):
        """Set the filter's initial state.

        Args:
            state (np.ndarray): Initial state estimate.
        """
        self.state = np.array(state)

    def get_state(self) -> np.ndarray:
        """Return the current state estimate.

        Returns:
            np.ndarray: Current state estimate.
        """
        return self.state

    def run(self, action: np.ndarray, obs: np.ndarray):
        """Run one predict-and-update iteration of the filter.

        Args:
            action (np.ndarray): Action used for the state prediction.
            obs (np.ndarray): Observation used to update the estimate.
        """
        self.predict(action)
        self.update(obs)

    def predict(self, action: np.ndarray):
        """Predict the state estimate and covariance.

        Args:
            action (np.ndarray): Action applied during the state transition.
        """
        # Propagate the state estimate and covariance.
        new_state = self.env.state_box_plus(self.A @ self.state, self.B @ action)
        new_covariance = self.A @ self.state_cov @ self.A.transpose() + self.R

        self.pred_state = new_state
        self.state = new_state
        self.state_cov = new_covariance

    def update(self, obs: np.ndarray):
        """Update the predicted state estimate using an observation.

        Args:
            obs (np.ndarray): Observation used to correct the predicted estimate.
        """
        # Compute the Kalman gain and observation residual.
        K = self.state_cov @ self.H.transpose() @ np.linalg.inv(self.H @ self.state_cov @ self.H.transpose() + self.Q)
        residual = self.env.observation_box_minus(obs, self.H @ self.pred_state)

        # Correct the state estimate and covariance.
        new_state = self.env.state_box_plus(self.pred_state, K @ residual)
        tmp_matrix = K @ self.H
        new_state_cov = (np.eye(tmp_matrix.shape[0]) - tmp_matrix) @ self.state_cov

        self.state = new_state
        self.state_cov = new_state_cov
