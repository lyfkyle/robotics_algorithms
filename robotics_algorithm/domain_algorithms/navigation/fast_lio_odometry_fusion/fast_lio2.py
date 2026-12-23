from collections import deque

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from robotics_algorithm.env.navigation.diff_drive_loc import DiffDriveLocalization
from robotics_algorithm.utils.math_utils import skew_symmetric
from robotics_algorithm.utils.transformation import get_T_from_pos_quat, get_T_from_pos_R, transform_points

# TODO add liar undistortion to scan-end time

class LocalGridMap:
    """Local map represented by occupied world-frame XY grid cells.

    Each occupied cell is represented by its center, with z fixed at zero.
    """

    def __init__(self, robot_pos, lidar_range, angle_increment, lidar_noise_std):
        """Initialize the local map around the robot.

        Args:
            robot_pos (np.ndarray): Initial robot position in the world frame.
            lidar_range (float): Maximum lidar range in meters.
            angle_increment (float): Angular spacing between lidar rays in radians.
            lidar_noise_std (float): Lidar range noise standard deviation in meters.
        """
        self._grid_resolution = 0.025  # meters
        self._occupied_cells = set()
        self._points_array = None
        self._tree = None
        self._search_points = None
        self._half_angle_increment = min(angle_increment / 2, np.pi)
        self._range_tolerance = 3 * lidar_noise_std + np.sqrt(2) * self._grid_resolution / 2
        self.map_center = robot_pos.copy() # in world frame
        self.map_radius = lidar_range * 2 # map size must be larger than lidar radius

    def _grid_cell(self, point):
        """Return the world-frame XY grid cell containing a point."""
        return tuple(np.floor(point[:2] / self._grid_resolution).astype(int))

    @property
    def grid_resolution(self):
        """Return the XY grid cell width in meters."""
        return self._grid_resolution

    def get_points(self):
        """Return occupied cell centers in the world frame.

        Returns:
            np.ndarray: Cell centers with shape (N, 3) and zero z coordinates.
        """
        if self._points_array is None:
            cells = np.asarray(list(self._occupied_cells), dtype=float).reshape(-1, 2)
            centers_xy = (cells + 0.5) * self._grid_resolution
            self._points_array = np.column_stack((centers_xy, np.zeros(len(cells))))
        return self._points_array

    def get_closest_points(self, point, k=1):
        """Return the k closest map points by XY distance.

        When a visibility index has been prepared, search only its visible points.

        Args:
            point (np.ndarray): Query point in the world frame.
            k (int): Number of neighbors to return.

        Returns:
            np.ndarray or list: Neighboring cell centers, or an empty list for an empty map.
        """
        points = self.get_points() if self._search_points is None else self._search_points
        if len(points) == 0:
            return []

        if self._tree is None:
            self._tree = cKDTree(points[:, :2])

        if k == 0:
            return points[:0]

        query_k = min(k, len(points)) if k > 0 else len(points)
        _, closest_indices = self._tree.query(point[:2], k=query_k)
        closest_indices = np.atleast_1d(closest_indices)
        if k < 0:
            closest_indices = closest_indices[:k]
        return points[closest_indices]

    def prepare_visibility(self, lidar_pos_world, lidar_points_world):
        """Build a search index excluding map cells occluded by current lidar returns.

        A cell is occluded only when a return within half a beam spacing is nearer by more
        than the range tolerance. Directions without returns provide no visibility evidence.

        Args:
            lidar_pos_world (np.ndarray): Lidar origin in the world frame.
            lidar_points_world (np.ndarray): World-frame returns with shape (N, 3).
        """
        points = self.get_points()
        scan_offsets = np.asarray(lidar_points_world).reshape(-1, 3)[:, :2] - lidar_pos_world[:2]
        scan_ranges = np.linalg.norm(scan_offsets, axis=1)
        valid = scan_ranges > 0
        scan_offsets = scan_offsets[valid]
        scan_ranges = scan_ranges[valid]
        self._tree = None
        if len(points) == 0 or len(scan_ranges) == 0:
            self._search_points = points
            return

        scan_angles = np.arctan2(scan_offsets[:, 1], scan_offsets[:, 0])
        order = np.argsort(scan_angles)
        angles = scan_angles[order]
        ranges = scan_ranges[order]
        angles = np.concatenate((angles - 2 * np.pi, angles, angles + 2 * np.pi))
        ranges = np.tile(ranges, 3)

        offsets = points[:, :2] - lidar_pos_world[:2]
        map_ranges = np.linalg.norm(offsets, axis=1)
        map_angles = np.arctan2(offsets[:, 1], offsets[:, 0])
        left = np.searchsorted(angles, map_angles - self._half_angle_increment, side='left')
        right = np.searchsorted(angles, map_angles + self._half_angle_increment, side='right')
        occluded = np.zeros(len(points), dtype=bool)
        candidates = deque()
        next_return = 0
        # Sliding minimum handles overlapping beams and duplicate bearings, including at +/-pi.
        for i in np.argsort(map_angles):
            while next_return < right[i]:
                while candidates and ranges[candidates[-1]] >= ranges[next_return]:
                    candidates.pop()
                candidates.append(next_return)
                next_return += 1
            while candidates and candidates[0] < left[i]:
                candidates.popleft()
            if candidates:
                occluded[i] = map_ranges[i] > ranges[candidates[0]] + self._range_tolerance
        self._search_points = points[~occluded]

    def clear_free_space(self, lidar_pos_world, lidar_points_world):
        """Clear occupied cells crossed by observed rays before their return tolerance.

        Rays and ranges are projected into the world XY plane. Cells near or behind a
        return and directions without returns are left unchanged.

        Args:
            lidar_pos_world (np.ndarray): Lidar origin in the world frame.
            lidar_points_world (np.ndarray): World-frame returns with shape (N, 3).
        """
        origin = np.asarray(lidar_pos_world)[:2]
        for point in np.asarray(lidar_points_world).reshape(-1, 3):
            offset = point[:2] - origin
            distance = np.linalg.norm(offset)
            if distance <= self._range_tolerance:
                continue
            end = origin + offset * ((distance - self._range_tolerance) / distance)
            cell = np.floor(origin / self._grid_resolution).astype(int)
            end_cell = np.floor(end / self._grid_resolution).astype(int)
            direction = end - origin
            step = np.sign(direction).astype(int)
            next_boundary = (cell + (step > 0)) * self._grid_resolution
            crossing = np.full(2, np.inf)
            crossing_step = np.full(2, np.inf)
            moving = step != 0
            crossing[moving] = (next_boundary[moving] - origin[moving]) / direction[moving]
            crossing_step[moving] = self._grid_resolution / np.abs(direction[moving])

            while True:
                center = (cell + 0.5) * self._grid_resolution
                if np.linalg.norm(center - origin) < distance - self._range_tolerance:
                    self._occupied_cells.discard(tuple(cell))
                if np.array_equal(cell, end_cell):
                    break
                if crossing[0] == crossing[1] and np.all(cell != end_cell):
                    cell += step
                    crossing += crossing_step
                    continue
                if cell[0] == end_cell[0]:
                    axis = 1
                elif cell[1] == end_cell[1]:
                    axis = 0
                else:
                    axis = int(crossing[1] < crossing[0])
                cell[axis] += step[axis]
                crossing[axis] += crossing_step[axis]

        self._points_array = None
        self._tree = None
        self._search_points = None

    def update_map_center(self, new_robot_pos, lidar_points_world):
        """Recenter the XY map if needed and mark scan points' XY cells as occupied.

        Args:
            new_robot_pos (np.ndarray): Current robot position in the world frame.
            lidar_points_world (np.ndarray): World-frame scan points with shape (N, 3).
        """
        lidar_points_world = np.asarray(lidar_points_world).reshape(-1, 3)
        # Recenter before adding a scan that extends beyond the current map.
        if not self._occupied_cells or np.any(
            np.linalg.norm(lidar_points_world[:, :2] - self.map_center[:2], axis=1)
            > self.map_radius
        ):
            self.map_center = np.asarray(new_robot_pos).copy()
            self._occupied_cells = {
                cell for cell in self._occupied_cells
                if np.linalg.norm(
                    (np.asarray(cell) + 0.5) * self._grid_resolution - self.map_center[:2]
                ) <= self.map_radius
            }

        for point in lidar_points_world:
            assert np.linalg.norm(point[:2] - self.map_center[:2]) <= self.map_radius, (
                'Lidar point outside map radius'
            )
            self._occupied_cells.add(self._grid_cell(point))

        self._points_array = None
        self._tree = None
        self._search_points = None

    def clear(self):
        """Remove all map points and reset the center and spatial indexes."""
        self._occupied_cells.clear()
        self._points_array = None
        self._tree = None
        self._search_points = None
        self.map_center = np.zeros(3)

class FastLIO2:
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
        self.num_match_points = 5
        self.max_neighbor_distance_squared = 0.2  # m^2
        self.max_line_point_distance = 0.05  # m
        self.max_line_variance_ratio = 0.1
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
        # The initial state is assumed to be known accurately, so start with a small covariance.
        self.error_state_cov = 1e-4 * np.eye(18)

        # Initialize local point map. Fast-lio needs this for measurement
        self.local_map = LocalGridMap(
            self.nominal_state[:3], env.lidar_range, env.angle_increment, env.lidar_noise_std
        )
        self.last_scan_points_world = np.empty((0, 3))
        self.last_association_segments_world = np.empty((0, 2, 3))
        self.last_association_map_points_world = np.empty((0, 3))

    def set_initial_state(self, pos, quat):
        self.nominal_state[:3] = pos
        self.nominal_state[6:10] = quat
        self.pred_nominal_state = self.nominal_state.copy()
        self.state = self.nominal_state.copy()

        self.local_map.map_center = self.nominal_state[:3].copy()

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
        self.F[3:6, 9:12] = (
            -nominal_state_R * self.dt
        )  # delta_vel affected by accel bias through rotation
        self.F[3:6, 15:18] = np.eye(3) * self.dt  # delta_vel affected by gravity through rotation

        # delta_theta
        self.F[6:9, 6:9] = R.from_rotvec(-(imu_gyro - nominal_gyro_bias) * self.dt).as_matrix()
        self.F[6:9, 12:15] = (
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

        Correspondences use the FAST-LIO2 distance and residual checks, adapted to a
        line in the world XY plane, with visibility and PCA line-quality checks.
        The stored scan points, accepted map points, and point-to-line segments are
        expressed in the world frame at the last linearization.
        Ray clearing runs only after a LiDAR-corrected update, using the corrected pose.
        The scan is added to the local map after the state correction, so it never matches itself.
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

        all_points_body = transform_points(self.T_body_to_lidar, all_points_lidar)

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
            lidar_pos_world = (
                R_world_to_body @ self.lidar_pos_body + nominal_state_k[:3]
            )
            all_points_world = all_points_body @ R_world_to_body.T + nominal_state_k[:3]
            self.local_map.prepare_visibility(lidar_pos_world, all_points_world)

            # Get measurement and re-linearise
            error_H_k = np.empty((0, 18))
            r_k = np.empty((0, 1))
            association_segments_world = []
            association_map_points_world = []
            for point_lidar, point_body, point_world in zip(
                all_points_lidar, all_points_body, all_points_world
            ):
                # Retrieve the closest visible map points.
                closest_points_world = self.local_map.get_closest_points(
                    point_world, k=self.num_match_points
                )

                # Check 1: Require enough nearby map points to fit a reliable line.
                if len(closest_points_world) < self.num_match_points:
                    continue

                # Check 2: Neighbors are ordered by distance; reject a sparse neighborhood.
                farthest_offset = closest_points_world[-1, :2] - point_world[:2]
                if farthest_offset @ farthest_offset > self.max_neighbor_distance_squared:
                    continue

                # Check 3: Coincident XY points cannot define a line.
                if np.all(closest_points_world[:, :2] == closest_points_world[0, :2]):
                    continue

                # Fit a line
                line_point_world, line_normal_world = self.fit_line(closest_points_world)

                # PCA variance along the normal must be small relative to the tangent.
                centered = closest_points_world - line_point_world
                line_direction_world = np.array(
                    [-line_normal_world[1], line_normal_world[0], 0.0]
                )
                neighbor_residuals = centered @ line_normal_world
                tangent_offsets = centered @ line_direction_world
                if neighbor_residuals @ neighbor_residuals > self.max_line_variance_ratio * (
                    tangent_offsets @ tangent_offsets
                ):
                    continue

                # Check 4: Every neighbor must lie close to the fitted line in the world XY plane.
                if np.any(np.abs(neighbor_residuals) > self.max_line_point_distance):
                    continue

                # Calculate the point-to-line distance.
                d = -line_normal_world @ (point_world - line_point_world)
                
                # Check 5: FAST-LIO2's residual score requires |d| < sqrt(point range) / 9.
                if abs(d) >= np.sqrt(np.linalg.norm(point_lidar)) / 9.0:
                    continue

                association_map_points_world.append(closest_points_world)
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

            self.last_scan_points_world = all_points_world.copy()
            self.last_association_segments_world = np.asarray(
                association_segments_world
            ).reshape(-1, 2, 3)
            self.last_association_map_points_world = (
                np.concatenate(association_map_points_world)
                if association_map_points_world else np.empty((0, 3))
            )

            # Skip if no valid measurements were found in this scan
            if len(r_k) == 0:
                self.nominal_state = self.pred_nominal_state.copy()
                self.state = self.pred_nominal_state.copy()
                break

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

        if len(r_k) > 0:
            # Final update after convergence
            tmp_matrix = K_k @ error_H_k
            self.nominal_state = nominal_state_k.copy()
            self.state = nominal_state_k.copy()
            self.error_state_cov = (np.eye(tmp_matrix.shape[0]) - tmp_matrix) @ error_P_k

            # Express the covariance in the final updated state's frame.
            G_reset = self.error_state_to_state_diff_jacobian(state_step_k)
            self.error_state_cov = G_reset @ self.error_state_cov @ G_reset.T

        # Add the scan to the map only after the pose is corrected. Adding it earlier would let
        # every point match itself and make the LiDAR residuals meaningless.
        T_world_to_body = get_T_from_pos_quat(
            self.nominal_state[0:3], self.nominal_state[6:10], scalar_first=True
        )
        all_points_world = transform_points(
            T_world_to_body @ self.T_body_to_lidar, all_points_lidar
        )
        if len(r_k) > 0:
            lidar_pos_world = transform_points(
                T_world_to_body, self.lidar_pos_body.reshape(1, 3)
            )[0]
            self.local_map.clear_free_space(lidar_pos_world, all_points_world)
        self.local_map.update_map_center(self.nominal_state[0:3], all_points_world)


