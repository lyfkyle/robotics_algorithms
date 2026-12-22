import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from robotics_algorithm.env.navigation.diff_drive_loc import DiffDriveLocalization
from robotics_algorithm.utils.math_utils import skew_symmetric
from robotics_algorithm.utils.transformation import get_T_from_pos_quat, get_T_from_pos_R, transform_points

class LocalPointMap:
    def __init__(self):
        self.points = []
        self._points_array = None
        self._tree = None
        self.map_center = np.zeros(3) # in world frame
        self.map_radius = 10.0

    def get_closest_points(self, point, k=1):
        # Return the k closest points to the given point
        if len(self.points) == 0:
            return []

        if self._tree is None:
            self._points_array = np.array(self.points)
            self._tree = cKDTree(self._points_array)

        if k == 0:
            return self._points_array[:0]

        query_k = min(k, len(self._points_array)) if k > 0 else len(self._points_array)
        _, closest_indices = self._tree.query(point, k=query_k)
        closest_indices = np.atleast_1d(closest_indices)
        if k < 0:
            closest_indices = closest_indices[:k]
        return self._points_array[closest_indices]

    def update_map_center(self, new_center, lidar_points_world):
        # If robot has moved, remove points that are now far away
        self.map_center = new_center
        if len(self.points) > 0:
            points_array = np.array(self.points)
            distances = np.linalg.norm(points_array - new_center, axis=1)
            far_indices = np.where(distances > self.map_radius)[0]  # Remove points farther than map radius
            for idx in sorted(far_indices, reverse=True):
                self.points.pop(idx)

        # Add new lidar points to the map
        for point in lidar_points_world:
            if np.linalg.norm(point - new_center) <= self.map_radius:
                self.points.append(point)

        self._points_array = None
        self._tree = None

    def clear(self):
        self.points = []
        self._points_array = None
        self._tree = None
        self.map_center = np.zeros(3)
        self.map_radius = 10.0

class FastLIO:
    """Fast LIO odometry fusion class."""

    def __init__(
        self, env: DiffDriveLocalization, tol: float = 1e-4, max_iter: int = 50,
        accel_bias_noise_std: float = 0.0, gyro_bias_noise_std: float = 0.0,
    ):
        """Initialize the Fast LIO odometry fusion filter.
        Combines error state and iterative EKF approaches for robust state estimation.
        Works with robot with IMU prediction and Lidar observations.

        Args:
            env (DiffDriveLocalization): Environment with nonlinear state-transition and observation
                functions and Gaussian noise.
            tol (float): Convergence tolerance for successive state estimates.
            max_iter (int): Maximum number of state-estimation iterations.
            accel_bias_noise_std (float): Per-sample accelerometer bias driving-noise standard
                deviation, multiplied by dt in the noise Jacobian. Defaults to zero.
            gyro_bias_noise_std (float): Per-sample gyroscope bias driving-noise standard
                deviation, multiplied by dt in the noise Jacobian. Defaults to zero.

        Raises:
            ValueError: If a noise standard deviation is invalid.
        """

        noise_std = np.array([
            env.imu_accel_noise_std, env.imu_gyro_noise_std,
            accel_bias_noise_std, gyro_bias_noise_std,
        ])
        if not np.all(np.isfinite(noise_std)) or np.any(noise_std < 0):
            raise ValueError('Process noise standard deviations must be finite and nonnegative')
        if not np.isfinite(env.lidar_noise_std) or env.lidar_noise_std <= 0:
            raise ValueError('LiDAR noise standard deviation must be finite and positive')
        self.tol = tol
        self.max_iter = max_iter
        self.dt = env.action_dt
        self.R_body_to_lidar = env.R_body_to_lidar.copy()
        self.lidar_pos_body = env.lidar_pos_body.copy()
        self.T_body_to_lidar = get_T_from_pos_R(self.lidar_pos_body, self.R_body_to_lidar)

        # Construct nominal state
        # * pos, vel, orietation(quaternion), accel_bias, gyro_bias, gravity
        self.nominal_state = np.zeros(
            19
        )  # pos(3), vel(3), orientation(quaternion, 4), accel_bias(3), gyro_bias(3), gravity(3)
        self.nominal_state[6:10] = np.array(
            [1, 0, 0, 0]
        )  # Initialize orientation as quaternion [w, x, y, z]
        self.nominal_state[16:19] = env.gravity_world
        self.pred_nominal_state = self.nominal_state.copy()
        self.state = self.nominal_state.copy()

        # Construct error state, delta_orientation uses minimal representation (3 parameters for rotation vector)
        self.error_state = np.zeros(
            18
        )  # delta_pos(3), delta_vel(3), delta_theta(3), delta_accel_bias(3), delta_gyro_bias(3), delta_gravity(3)

        # F_noise maps twelve independent per-sample driving noises into the error state.
        self.Q = np.diag(np.repeat(noise_std**2, 3))
        # Approximate independent point-to-line residuals with the LiDAR range variance.
        self.R = env.lidar_noise_std**2
        self.error_state_cov = np.eye(18)

        # Initialize local point map. Fast-lio needs this for measurement
        self.local_map = LocalPointMap()

    def state_transition_func(self, action):
        # Rewrite state transition function with IMU measurement
        imu_acc = action[0:3]
        imu_gyro = action[3:6]
        nominal_state_R = R.from_quat(self.nominal_state[6:10], scalar_first=True).as_matrix()

        # --------- Nominal state ---------
        new_nominal_state = np.copy(self.nominal_state)

        # position
        new_nominal_state[:3] = (
            self.nominal_state[:3]
            + self.nominal_state[3:6] * self.dt
            + 0.5
            * (nominal_state_R @ (imu_acc - self.nominal_state[10:13]) + self.nominal_state[16:19])
            * self.dt**2
        )  # pos = pos + vel * dt + 0.5 * acc * dt^2

        # velocity
        new_nominal_state[3:6] = (
            self.nominal_state[3:6]
            + (nominal_state_R @ (imu_acc - self.nominal_state[10:13]) + self.nominal_state[16:19])
            * self.dt
        )  # vel = vel + acc * dt

        # Orientation
        delta_theta = (imu_gyro - self.nominal_state[13:16]) * self.dt
        delta_R = R.from_rotvec(delta_theta).as_matrix()
        new_nominal_state_R = nominal_state_R @ delta_R
        new_nominal_state[6:10] = R.from_matrix(new_nominal_state_R).as_quat(scalar_first=True)

        return new_nominal_state

    def state_box_plus(self, state, error_state):
        # Implement the box plus operation for the state
        new_state = np.copy(state)
        new_state[:3] += error_state[:3]  # delta_pos
        new_state[3:6] += error_state[3:6]  # delta_vel

        # From delta_theta to new quaternion
        delta_theta = error_state[6:9]
        delta_R = R.from_rotvec(delta_theta).as_matrix()
        nominal_state_R = R.from_quat(state[6:10], scalar_first=True).as_matrix()
        new_nominal_state_R = nominal_state_R @ delta_R
        new_state[6:10] = R.from_matrix(new_nominal_state_R).as_quat(scalar_first=True)

        new_state[10:13] += error_state[9:12]  # delta_accel_bias
        new_state[13:16] += error_state[12:15]  # delta_gyro_bias
        new_state[16:19] += error_state[15:18]  # delta_gravity
        return new_state

    def state_box_minus(self, new_state, old_state):
        # Implement the box minus operation for the state
        error_state = np.zeros(18)
        error_state[:3] = new_state[:3] - old_state[:3]  # delta_pos
        error_state[3:6] = new_state[3:6] - old_state[3:6]  # delta_vel

        # From quaternion difference to delta_theta
        nominal_state_R = R.from_quat(old_state[6:10], scalar_first=True).as_matrix()
        new_nominal_state_R = R.from_quat(new_state[6:10], scalar_first=True).as_matrix()
        delta_R = nominal_state_R.T @ new_nominal_state_R
        delta_theta = R.from_matrix(delta_R).as_rotvec()
        error_state[6:9] = delta_theta

        error_state[9:12] = new_state[10:13] - old_state[10:13]  # delta_accel_bias
        error_state[12:15] = new_state[13:16] - old_state[13:16]  # delta_gyro_bias
        error_state[15:18] = new_state[16:19] - old_state[16:19]  # delta_gravity
        return error_state

    def get_error_state_transition_jacobians(self, imu_acc: np.ndarray, imu_gyro: np.ndarray) -> np.ndarray:
        # ----- Error state transtion jacobian -----
        # * Detailed derivation can be found in https://arxiv.org/pdf/1711.02508
        nominal_acc_bias = self.nominal_state[10:13]
        nominal_gyro_bias = self.nominal_state[13:16]

        self.F = np.eye(18)

        # delta_pos
        self.F[0:3, 3:6] = np.eye(3) * self.dt  # delta_pos = delta_vel * dt

        # delta_vel
        nominal_state_R = R.from_quat(self.nominal_state[6:10], scalar_first=True).as_matrix()
        self.F[3:6, 6:9] = -nominal_state_R @ skew_symmetric(imu_acc - nominal_acc_bias) * self.dt
        self.F[3:6, 10:13] = (
            -nominal_state_R * self.dt
        )  # delta_vel affected by accel bias through rotation
        self.F[3:6, 15:18] = np.eye(3) * self.dt  # delta_vel affected by gravity through rotation

        # delta_theta
        self.F[6:9, 6:9] = R.from_rotvec(-(imu_gyro - nominal_gyro_bias) * self.dt).as_matrix()
        self.F[6:9, 13:16] = (
            -np.eye(3) * self.dt
        )  # delta_theta affected by gyro bias through rotation

        # ------ Error state noise jacobian ------
        self.F_noise = np.zeros((18, 12))
        self.F_noise[3:6, :3] = -nominal_state_R * self.dt
        self.F_noise[6:9, 3:6] = -np.eye(3) * self.dt
        self.F_noise[9:12, 6:9] = -np.eye(3) * self.dt
        self.F_noise[12:15, 9:12] = -np.eye(3) * self.dt

        return self.F, self.F_noise

    def get_error_state_measurement_jacobian(
        self,
        line_normal_world: np.ndarray, R_world_to_body: np.ndarray, point_body: np.ndarray
    ) -> np.ndarray:
        # H is the measurement Jacobian with respect to the error state
        H = np.zeros((1, 18))
        H[0, 0:3] = line_normal_world
        H[0, 6:9] = -(line_normal_world @ R_world_to_body @ skew_symmetric(point_body))
        return H

    def fit_line(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit a line to planar world-frame points using principal component analysis.

        Args:
            points_world (np.ndarray): At least two distinct points with shape (N, 3).

        Returns:
            tuple[np.ndarray, np.ndarray]: The line centroid and a unit normal in the world XY
                plane.

        Raises:
            ValueError: If the points are malformed, non-finite, or do not define a line.
        """
        points_world = np.asarray(points_world, dtype=float)
        if (
            points_world.ndim != 2
            or points_world.shape[1] != 3
            or len(points_world) < 2
            or not np.all(np.isfinite(points_world))
        ):
            raise ValueError('Line fitting requires at least two finite points with shape (N, 3)')

        line_point_world = np.mean(points_world, axis=0)
        centered_points_xy = points_world[:, :2] - line_point_world[:2]
        _, singular_values, right_vectors = np.linalg.svd(
            centered_points_xy, full_matrices=False
        )
        if singular_values[0] == 0:
            raise ValueError('Line fitting requires at least two distinct XY points')

        line_normal_world = np.zeros(3)
        line_normal_world[:2] = right_vectors[-1]
        return line_point_world, line_normal_world

    def error_state_to_state_diff_jacobian(self, state_diff) -> np.ndarray:
        """
        Get the jacobian of the state difference with respect to the error state.

        Args:
            state_diff (np.ndarray): The difference between the current state and the predicted state.

        Returns:
            np.ndarray: The Jacobian matrix of the state difference with respect to the error state.
        """
        G = np.eye(18)
        G[6:9, 6:9] = np.eye(3) - skew_symmetric(0.5 * state_diff[6:9])
        return G

    def predict(self, action):
        # ! In FAST-LIO, the prediction step uses IMU data to propagate the state.
        imu_acc = action[0:3]
        imu_gyro = action[3:6]

        # Linearize the transition model and propagate the state.
        F, F_noise = self.get_error_state_transition_jacobians(
            imu_acc, imu_gyro
        )  # Assuming action contains imu_acc and imu_gyro concatenated

        # Propogate state and its jacobian
        # ! No error state propogation because error state is reset to zero after each update.
        # ! Propogate zero gives zero.
        pred_nominal_state = self.state_transition_func(action)
        new_error_state_cov = (
            F @ self.error_state_cov @ F.transpose() + F_noise @ self.Q @ F_noise.T
        )

        self.pred_nominal_state = np.array(pred_nominal_state)
        self.nominal_state = self.pred_nominal_state.copy()
        self.state = self.pred_nominal_state.copy()
        self.error_state_cov = new_error_state_cov

    def update(self, observation):
        # Fast-LIO observation is a list of lidar points in lidar frame.
        # * we assume lidar points in observation is already transformed to the scan-end time.
        # * So we omit the frame transformation for now.
        all_points_lidar = np.asarray(observation, dtype=float).reshape(-1, 3)
        if len(all_points_lidar) == 0:
            self.nominal_state = self.pred_nominal_state.copy()
            self.state = self.pred_nominal_state.copy()
            return

        # Update map
        T_world_to_body = get_T_from_pos_quat(
            self.pred_nominal_state[0:3], self.pred_nominal_state[6:10], scalar_first=True
        )
        T_world_to_lidar = T_world_to_body @ self.T_body_to_lidar
        all_points_world = transform_points(T_world_to_lidar, all_points_lidar)
        self.local_map.update_map_center(self.pred_nominal_state[0:3], all_points_world)

        # Iteratively refine the nominal state using the LiDAR measurements.
        # * Fundamentally, fast-lio uses error state, so here we are actually updating
        # * error state iteratively with error state measurement. However, since error state
        # * ultimately is used to correct the nominal state and then gets reset to zero, we
        # * directly update nominal state. This makes implementation simpler, however, does
        # * make the error-state representation implicit (Note that self.error_state is not
        # * even used anywhere).
        nominal_state_k = self.pred_nominal_state.copy()
        for k in range(self.max_iter):
            R_world_to_body = R.from_quat(
                nominal_state_k[6:10], scalar_first=True
            ).as_matrix()

            # Get measurement and re-linearise
            error_H_k = np.empty((0, 18))
            r_k = np.empty((0, 1))
            for point_lidar in all_points_lidar:
                point_body = transform_points(self.T_body_to_lidar, point_lidar.reshape(1, 3))[0]
                point_world = R_world_to_body @ point_body + nominal_state_k[0:3]

                # Find the closest points
                closest_points_world = self.local_map.get_closest_points(point_world, k=5)
                if len(closest_points_world) < 2:
                    continue

                # fit a line
                line_point_world, line_normal_world = self.fit_line(closest_points_world)

                # Check distnace
                d = -line_normal_world @ (point_world - line_point_world)

                # Get the measurement Jacobian for this point
                H_lidar = self.get_error_state_measurement_jacobian(
                    line_normal_world, R_world_to_body, point_body
                )

                # Stack all lidar measurements and their corresponding Jacobians together
                error_H_k = np.vstack([error_H_k, H_lidar])
                r_k = np.vstack([r_k, d])

            # Express the prior covariance in the local frame of the current estimate
            diff_to_pred_state = self.state_box_minus(nominal_state_k, self.pred_nominal_state)
            G = self.error_state_to_state_diff_jacobian(
                diff_to_pred_state
            )  # d(state_diff)/d(error_state) evaluated as error_state = 0.
            error_P_k = G @ self.error_state_cov @ G.T  # Expressed in state_k's frame

            # Compute the Kalman gain and apply the iterative state correction
            # ! Fast-LIO inverts state matrix instead of measurement matrix
            R_inv = np.eye(len(r_k)) / self.R
            K_k = (
                np.linalg.inv(np.linalg.inv(error_P_k) + error_H_k.T @ R_inv @ error_H_k)
                @ error_H_k.T
                @ R_inv
            )
            state_step_k = (
                (K_k @ r_k).reshape(-1)
                - (np.eye(K_k.shape[0]) - K_k @ error_H_k) @ G @ diff_to_pred_state
            )
            nominal_state_k_plus_1 = self.state_box_plus(nominal_state_k, state_step_k)

            # Stop iterating when the state change is below the convergence tolerance
            if (
                np.linalg.norm(self.state_box_minus(nominal_state_k_plus_1, nominal_state_k))
                < self.tol
            ):
                nominal_state_k = nominal_state_k_plus_1
                break

            nominal_state_k = nominal_state_k_plus_1

        # Final update after convergence
        tmp_matrix = K_k @ error_H_k
        self.nominal_state = nominal_state_k.copy()
        self.state = nominal_state_k.copy()
        self.error_state_cov = (np.eye(tmp_matrix.shape[0]) - tmp_matrix) @ error_P_k

        # Error state jacobian reset
        # * Since nominal state is updated, error state mean is zero.
        # * Just need to express final covariance in the final updated state's frame.
        G_reset = self.error_state_to_state_diff_jacobian(state_step_k)
        self.error_state_cov = G_reset @ self.error_state_cov @ G_reset.T


if __name__ == '__main__':

    def spiral_velocity(spiral_radius, spiral_growth_rate, time, linear_velocity):
        """
        Calculate the linear velocity and angular velocity of a differential robot to drive in a spiral.

        Args:
            spiral_radius (float): The initial radius of the spiral.
            spiral_growth_rate (float): The rate at which the spiral's radius grows.
            time (float): The current time.
            linear_velocity (float): The desired linear velocity of the robot.

        Returns:
            tuple: The linear velocity and angular velocity of the robot.
        """
        # Calculate the current radius of the spiral
        current_radius = spiral_radius + spiral_growth_rate * time

        # Calculate the angular velocity
        angular_velocity = linear_velocity / current_radius

        return linear_velocity, angular_velocity

    import matplotlib.pyplot as plt

    lidar_pos_body = [0.0, 0.0, 0.0]
    lidar_quat_body = [0.0, 0.0, 0.0, 1.0]
    env = DiffDriveLocalization(lidar_pos_body=lidar_pos_body,
                                lidar_quat_body=lidar_quat_body)
    observation, info = env.reset(empty=True, random_env=False)
    fast_lio = FastLIO(env)
    fast_lio.nominal_state[:2] = env.cur_state[:2]
    fast_lio.nominal_state[6:10] = R.from_euler(
        'z', env.cur_state[2]
    ).as_quat(scalar_first=True)
    fast_lio.pred_nominal_state = fast_lio.nominal_state.copy()
    fast_lio.state = fast_lio.nominal_state.copy()

    true_positions = [env.cur_state[:2].copy()]
    estimated_positions = [fast_lio.nominal_state[:2].copy()]
    print('Plotting Fast-LIO IMU prediction and LiDAR updates.')

    # Command the robot to follow a spiral trajectory.
    for step in range(50):
        action = spiral_velocity(0.5, 0.02, step * env.action_dt, 0.15)
        observation, _, terminated, truncated, info = env.step(action)
        print(observation)
        fast_lio.predict(info['imu'])
        fast_lio.update(observation)

        true_positions.append(env.cur_state[:2].copy())
        estimated_positions.append(fast_lio.state[:2].copy())
        if terminated or truncated:
            print('Spiral stopped early due to termination or truncation.')
            break

    # Plot estimated position against true position.
    true_positions = np.array(true_positions)
    estimated_positions = np.array(estimated_positions)
    plt.plot(true_positions[:, 0], true_positions[:, 1], label='Ground truth')
    plt.plot(estimated_positions[:, 0], estimated_positions[:, 1], label='IMU prediction')
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.axis('equal')
    plt.legend()
    plt.show()
