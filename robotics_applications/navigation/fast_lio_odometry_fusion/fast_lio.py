import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from robotics_algorithm.env.navigation.diff_drive_loc import DiffDriveLocalization
from robotics_algorithm.utils.math_utils import skew_symmetric
from robotics_algorithm.utils.transformation import get_T_from_pos_quat, get_T_from_pos_R, transform_points

# TODO add liar undistortion to scan-end time

class LocalPointMap:
    def __init__(self, robot_pos, lidar_range):
        self.points = []
        self._points_array = None
        self._tree = None
        self.map_center = robot_pos.copy() # in world frame
        self.map_radius = lidar_range * 2 # map size must be larger than lidar radius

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

    def update_map_center(self, new_robot_pos, lidar_points_world):
        lidar_points_world = np.asarray(lidar_points_world).reshape(-1, 3)
        # Recenter before adding a scan that extends beyond the current map.
        if not self.points or np.any(
            np.linalg.norm(lidar_points_world - self.map_center, axis=1) > self.map_radius
        ):
            self.map_center = np.asarray(new_robot_pos).copy()
            self.points = [
                point for point in self.points
                if np.linalg.norm(point - self.map_center) <= self.map_radius
            ]

        # Now all lidar points should be within map radius. Add new lidar points to the map
        for point in lidar_points_world:
            assert np.linalg.norm(point - self.map_center) <= self.map_radius, "Lidar point outside map radius"
            self.points.append(point)

        self._points_array = None
        self._tree = None

    def clear(self):
        self.points = []
        self._points_array = None
        self._tree = None
        self.map_center = np.zeros(3)

class FastLIO:
    """Fast LIO odometry fusion class."""

    def __init__(
        self, env: DiffDriveLocalization, tol: float = 1e-3, max_iter: int = 10,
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
        self.local_map = LocalPointMap(np.r_[env.cur_state[:2], 0.0], env.lidar_range)
        self.last_scan_points_world = np.empty((0, 3))
        self.last_association_segments_world = np.empty((0, 2, 3))
        self.last_association_map_points_world = np.empty((0, 3))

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
        """Update the estimate and retain the last linearization for visualization.

        Args:
            observation (np.ndarray): LiDAR-frame points with shape (N, 3).

        The stored scan points, associated map points, and point-to-line segments
        are expressed in the world frame at the last linearization, before its state
        correction. The local map includes the predicted scan before association.
        """
        # Fast-LIO observation is a list of lidar points in lidar frame.
        # * we assume lidar points in observation is already transformed to the scan-end time.
        # * So we omit the frame transformation for now.
        all_points_lidar = np.asarray(observation, dtype=float).reshape(-1, 3)
        self.last_scan_points_world = np.empty((0, 3))
        self.last_association_segments_world = np.empty((0, 2, 3))
        self.last_association_map_points_world = np.empty((0, 3))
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
            scan_points_world = []
            association_segments_world = []
            association_map_points_world = []
            for point_lidar in all_points_lidar:
                point_body = transform_points(self.T_body_to_lidar, point_lidar.reshape(1, 3))[0]
                point_world = R_world_to_body @ point_body + nominal_state_k[0:3]
                scan_points_world.append(point_world)

                # Find the closest points
                closest_points_world = self.local_map.get_closest_points(point_world, k=5)
                if len(closest_points_world) < 2:
                    continue

                # fit a line
                line_point_world, line_normal_world = self.fit_line(closest_points_world)
                association_map_points_world.append(closest_points_world)

                # Check distnace
                d = -line_normal_world @ (point_world - line_point_world)
                association_segments_world.append(
                    [point_world, point_world + d * line_normal_world]
                )

                # Get the measurement Jacobian for this point
                H_lidar = self.get_error_state_measurement_jacobian(
                    line_normal_world, R_world_to_body, point_body
                )

                # Stack all lidar measurements and their corresponding Jacobians together
                error_H_k = np.vstack([error_H_k, H_lidar])
                r_k = np.vstack([r_k, d])

            self.last_scan_points_world = np.asarray(scan_points_world).reshape(-1, 3)
            self.last_association_segments_world = np.asarray(
                association_segments_world
            ).reshape(-1, 2, 3)
            self.last_association_map_points_world = (
                np.concatenate(association_map_points_world)
                if association_map_points_world else np.empty((0, 3))
            )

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
    from matplotlib.collections import LineCollection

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
    fast_lio.local_map.map_center = fast_lio.nominal_state[:3].copy()

    true_positions = [env.cur_state[:2].copy()]
    estimated_positions = [fast_lio.nominal_state[:2].copy()]
    print('Showing the last LiDAR linearization and point-to-line residuals.')

    plt.ion()
    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 2, width_ratios=(2, 1))
    env_ax = fig.add_subplot(grid[:, 0])
    map_ax = fig.add_subplot(grid[0, 1])
    association_ax = fig.add_subplot(grid[1, 1])
    env_ax.add_patch(
        plt.Rectangle((0, 0), env.size, env.size, fill=False, edgecolor='black', label='Walls')
    )
    for obstacle_x, obstacle_y, radius in env.obstacles:
        env_ax.add_patch(plt.Circle((obstacle_x, obstacle_y), radius, color='gray'))
    env_map = env_ax.scatter([], [], s=3, c='gray', alpha=0.4, label='Local map')
    env_scan = env_ax.scatter([], [], s=8, c='tab:orange', label='LiDAR scan')
    env_residuals = LineCollection(
        [], colors='tab:red', linewidths=1, label='Point-to-line residual'
    )
    env_ax.add_collection(env_residuals)
    truth_path, = env_ax.plot([], [], c='tab:blue', label='Ground truth')
    estimate_path, = env_ax.plot([], [], c='tab:green', label='Fast-LIO estimate')
    truth_position, = env_ax.plot([], [], 'o', c='tab:blue', markersize=8)
    estimate_position, = env_ax.plot([], [], 'x', c='tab:green', markersize=8)
    env_ax.set(xlim=(-0.5, env.size + 0.5), ylim=(-0.5, env.size + 0.5))
    env_ax.legend(loc='upper right')

    map_plots = []
    map_centers = []
    map_robots = []
    map_boundaries = []
    for ax in (map_ax, association_ax):
        map_plots.append(ax.scatter([], [], s=3, c='gray', alpha=0.4, label='Local map'))
        boundary = plt.Circle(
            (0, 0), fast_lio.local_map.map_radius, fill=False, edgecolor='black',
            linestyle='--', label='Map radius'
        )
        ax.add_patch(boundary)
        map_boundaries.append(boundary)
        center, = ax.plot([], [], '+', c='black', markersize=9, label='Map center')
        robot, = ax.plot([], [], 'x', c='tab:green', markersize=8, label='Estimate')
        map_centers.append(center)
        map_robots.append(robot)
    association_points = association_ax.scatter(
        [], [], s=10, c='tab:red', alpha=0.5, label='Map points used'
    )
    association_scan = association_ax.scatter(
        [], [], s=8, c='tab:orange', label='LiDAR scan'
    )
    association_residuals = LineCollection(
        [], colors='tab:red', linewidths=1, label='Point-to-line residual'
    )
    association_ax.add_collection(association_residuals)
    map_ax.set_title('Local map (world-aligned)')
    association_ax.set_title('LiDAR associations (last linearization)')
    map_ax.legend(loc='upper right', fontsize='small')
    association_ax.legend(loc='upper right', fontsize='small')
    for ax in (env_ax, map_ax, association_ax):
        ax.set(xlabel='x (m)', ylabel='y (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.set_autoscale_on(False)
    fig.tight_layout()

    def update_plot():
        """Refresh all panels using the current environment and filter state."""
        map_points = np.asarray(fast_lio.local_map.points).reshape(-1, 3)
        true_path = np.asarray(true_positions)
        estimated_path = np.asarray(estimated_positions)
        scan_points = fast_lio.last_scan_points_world
        segments = fast_lio.last_association_segments_world
        env_map.set_offsets(map_points[:, :2])
        env_scan.set_offsets(scan_points[:, :2])
        env_residuals.set_segments(segments[:, :, :2])
        truth_path.set_data(true_path[:, 0], true_path[:, 1])
        estimate_path.set_data(estimated_path[:, 0], estimated_path[:, 1])
        truth_position.set_data([true_path[-1, 0]], [true_path[-1, 1]])
        estimate_position.set_data([estimated_path[-1, 0]], [estimated_path[-1, 1]])
        env_ax.set_title(f'Environment and trajectories, t = {env.timestamp:.2f} s')

        center_x, center_y = fast_lio.local_map.map_center[:2]
        radius = fast_lio.local_map.map_radius
        for ax, map_plot, center, robot, boundary in zip(
            (map_ax, association_ax), map_plots, map_centers, map_robots, map_boundaries
        ):
            map_plot.set_offsets(map_points[:, :2])
            center.set_data([center_x], [center_y])
            robot.set_data([fast_lio.state[0]], [fast_lio.state[1]])
            boundary.center = (center_x, center_y)
            ax.set(
                xlim=(center_x - radius, center_x + radius),
                ylim=(center_y - radius, center_y + radius),
            )
        association_points.set_offsets(fast_lio.last_association_map_points_world[:, :2])
        association_scan.set_offsets(scan_points[:, :2])
        association_residuals.set_segments(segments[:, :, :2])
        fig.canvas.draw_idle()

    update_plot()
    plt.show(block=False)
    plt.pause(0.001)

    # Command the robot to follow a spiral trajectory.
    for step in range(50):
        if not plt.fignum_exists(fig.number):
            break
        action = spiral_velocity(0.5, 0.02, step * env.action_dt, 0.15)
        observation, _, terminated, truncated, info = env.step(action)
        fast_lio.predict(info['imu'])
        fast_lio.update(observation)

        true_positions.append(env.cur_state[:2].copy())
        estimated_positions.append(fast_lio.state[:2].copy())
        update_plot()
        plt.pause(0.001)
        if terminated or truncated:
            print('Spiral stopped early due to termination or truncation.')
            break

    plt.ioff()
    if plt.fignum_exists(fig.number):
        plt.show()
