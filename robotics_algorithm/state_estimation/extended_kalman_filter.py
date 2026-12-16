import numpy as np

from robotics_algorithm.env.base_env import BaseEnv, EnvType, FunctionType, DistributionType


class ExtendedKalmanFilter:
    """Extended Kalman filter for nonlinear Gaussian state-estimation environments."""

    def __init__(self, env: BaseEnv):
        """Initialize the filter for a nonlinear Gaussian environment.

        The filter uses the models `s_next = transition_func(s, a) + sigma` and
        `obs = observation_func(s) + delta`.

        Args:
            env (BaseEnv): Environment with nonlinear state-transition and observation
                functions and Gaussian noise.
        """
        # Validate the environment assumptions.
        assert env.state_transition_type == EnvType.STOCHASTIC.value
        assert env.observability == EnvType.PARTIALLY_OBSERVABLE.value
        assert env.state_transition_func_type == FunctionType.GENERAL.value
        assert env.observation_func_type == FunctionType.GENERAL.value
        assert env.state_transition_dist_type == DistributionType.GAUSSIAN.value
        assert env.observation_dist_type == DistributionType.GAUSSIAN.value

        self.env = env
        self.state = np.array(env.state_space.sample())
        self.pred_state = np.array(self.state)
        self.state_cov = np.eye(env.state_space.state_size)

    def set_initial_state(self, state: np.ndarray):
        """Set the filter's initial state.

        Args:
            state (np.ndarray): Initial state estimate.
        """
        self.state = np.array(state)
        self.pred_state = np.array(state)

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
        # Linearize the transition model and propagate the state.
        F, _ = self.env.state_transition_jacobian(self.state, action)
        mean_new_state, _ = self.env.state_transition_func(self.state, action)
        new_state_cov = F @ self.state_cov @ F.transpose() + self.env.state_transition_cov_matrix

        self.pred_state = np.array(mean_new_state)
        self.state = self.pred_state
        self.state_cov = new_state_cov

    def update(self, obs: np.ndarray):
        """Update the predicted state estimate using an observation.

        Args:
            obs (np.ndarray): Observation used to correct the predicted estimate.
        """
        # Linearize the observation model at the predicted state.
        expected_obs, _ = self.env.observation_func(self.pred_state)
        H = self.env.observation_jacobian(self.pred_state, obs)

        # Compute the Kalman gain and observation residual.
        K = (
            self.state_cov
            @ H.transpose()
            @ np.linalg.inv(H @ self.state_cov @ H.transpose() + self.env.obs_cov_matrix)
        )
        residual = self.env.observation_box_minus(obs, expected_obs)

        # Correct the state estimate and covariance.
        new_state = self.env.state_box_plus(self.pred_state, K @ residual)
        tmp_matrix = K @ H
        new_state_cov = (np.eye(tmp_matrix.shape[0]) - tmp_matrix) @ self.state_cov

        self.state = new_state
        self.state_cov = new_state_cov
