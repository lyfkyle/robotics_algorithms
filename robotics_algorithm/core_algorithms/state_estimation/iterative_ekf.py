import numpy as np
from typing import override

from robotics_algorithm.env.base_env import BaseEnv
from robotics_algorithm.core_algorithms.state_estimation.extended_kalman_filter import ExtendedKalmanFilter


class IEKF(ExtendedKalmanFilter):
    """Iterated extended Kalman filter."""

    def __init__(self, env: BaseEnv, tol: float = 1e-4, max_iter: int = 50):
        """Initialize the iterated filter.

        Args:
            env (BaseEnv): Environment with nonlinear state-transition and observation
                functions and Gaussian noise.
            tol (float): Convergence tolerance for successive state estimates.
            max_iter (int): Maximum number of state-estimation iterations.

        Raises:
            AssertionError: If the environment lacks the required error-frame Jacobian.
        """
        super().__init__(env)

        self.tol = tol
        self.max_iter = max_iter

        # Require the Jacobian used to transform prior errors.
        assert hasattr(env, "prior_to_current_error_jacobian"), "Environment must have prior_to_current_error_jacobian method"

    @override
    def update(self, obs: np.ndarray):
        """Update the state estimate by iteratively relinearizing the observation model.

        Args:
            obs (np.ndarray): Observation used to refine the predicted state estimate.
        """
        # ------- Iteratively refine the state estimate until convergence
        state_k = np.array(self.pred_state)

        for k in range(self.max_iter):
            # Re-linearize the observation model at the current estimate
            expected_obs, _ = self.env.observation_func(state_k)
            H_k = self.env.observation_jacobian(state_k, obs)
            residual = self.env.observation_box_minus(obs, expected_obs)

            # Express the prior covariance in the local frame of the current estimate
            delta_state = self.env.state_box_minus(state_k, self.pred_state)
            G = self.env.prior_to_current_error_jacobian(state_k, delta_state)
            P_k = G @ self.state_cov @ G.transpose()  # Expressed in state_k's frame

            # Compute the Kalman gain and apply the iterative state correction
            K_k = (
                P_k
                @ H_k.transpose()
                @ np.linalg.inv(H_k @ P_k @ H_k.transpose() + self.env.obs_cov_matrix)
            )
            state_step = K_k @ residual - (np.eye(K_k.shape[0]) - K_k @ H_k) @ G @ delta_state
            state_k_plus_1 = self.env.state_box_plus(state_k, state_step)

            # Stop iterating when the state change is below the convergence tolerance
            if np.linalg.norm(self.env.state_box_minus(state_k_plus_1, state_k)) < self.tol:
                state_k = state_k_plus_1
                break

            state_k = state_k_plus_1

        # Final update after convergence
        tmp_matrix = K_k @ H_k
        self.state = state_k
        self.state_cov = (np.eye(tmp_matrix.shape[0]) - tmp_matrix) @ P_k