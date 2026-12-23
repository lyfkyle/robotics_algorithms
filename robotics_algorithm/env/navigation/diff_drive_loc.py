import numpy as np
from typing import override
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from robotics_algorithm.env.base_env import (
    EnvType,
    DistributionType,
    PartiallyObservableEnv,
    StochasticEnv,
    ContinuousSpace,
)
from robotics_algorithm.env.continuous_2d.diff_drive_2d_env_base import (
    DEFAULT_GOAL,
    DEFAULT_OBSTACLES,
    DEFAULT_START,
)
from robotics_algorithm.robot.differential_drive import DiffDrive
from robotics_algorithm.utils import math_utils


class DiffDriveLocalization(StochasticEnv, PartiallyObservableEnv):
    """Planar differential drive with a 3D IMU and instantaneous planar lidar.

    The square room has a floor, ceiling, and vertical cylindrical obstacles.
    The upright robot body uses x forward, y left, and z up. The IMU can have a
    fixed position and orientation relative to the body. Motion is planar, not a
    full six-degree-of-freedom simulation.

    Reset and step return an (N, 3) point cloud in the sensor frame. Steps without
    a scheduled lidar scan return an empty (0, 3) array. The info dictionary
    contains ``imu`` (three-axis specific force then angular velocity, in the
    sensor frame), ``timestamp`` in seconds, and ``lidar_updated``. Scans are
    instantaneous and are sampled at the first step at or after their scheduled time.
    The IMU reports specific force derived from interval-average world
    acceleration and gravity, expressed in the end-of-step IMU frame; the
    initial IMU assumes rest. Velocity commands change instantaneously, so
    acceleration is a finite-difference approximation of those changes rather
    than a continuous dynamics model.

    The variable-size point cloud has no data association or measurement
    Jacobian and is not compatible with the fixed-size Gaussian EKF interface.
    Ray angles follow the ROS LaserScan convention in the lidar frame: zero is
    along x and positive angles turn counterclockwise about z. The scan plane
    may be tilted in the world. Observations are point clouds, not ROS
    LaserScan messages or fixed-size range arrays.
    """

    def __init__(
        self,
        size=10,
        robot_radius=0.2,
        action_dt=0.05,
        ceiling_height=3.0,
        lidar_pos_body=np.array([0.0, 0.0, 0.0]),
        lidar_quat_body=np.array([0.0, 0.0, 0.0, 1.0]),
        lidar_range=5.0,
        lidar_angle_min=-np.pi,
        lidar_angle_max=np.pi,
        lidar_angle_increment=np.pi / 180,
        lidar_noise_std=0.01,
        imu_accel_noise_std=0.02,
        imu_gyro_noise_std=0.001,
        imu_accel_bias=(0.0, 0.0, 0.0),
        imu_gyro_bias=(0.0, 0.0, 0.0),
        lidar_freq=None,
    ):
        """Initialize the environment and sensor models.

        Note: here we assume the IMU frame is exactly at robot base frame.

        Args:
            size (int): Side length of the room in meters.
            robot_radius (float): Robot collision radius in meters.
            action_dt (float): Time between sensor samples in seconds.
            ceiling_height (float): Ceiling height in meters.
            lidar_pos_body (sequence): Lidar position in the body frame as (x, y, z).
            lidar_quat_body (sequence): Lidar orientation in the body frame as (qx, qy, qz, qw).
                The quaternion expresses the lidar orientation in the body frame.
            lidar_range (float): Maximum lidar range in meters.
            lidar_angle_min (float): Angle of the first lidar-frame ray in radians.
            lidar_angle_max (float): Angle of the last lidar-frame ray in radians.
                Must be an integer number of increments from lidar_angle_min.
            lidar_angle_increment (float): Positive angle between rays in radians.
            lidar_noise_std (float): Range noise standard deviation in meters.
            imu_accel_noise_std (float): Accelerometer noise standard deviation in m/s^2.
            imu_gyro_noise_std (float): Gyroscope noise standard deviation in rad/s.
            imu_accel_bias (sequence): Constant IMU-frame accelerometer bias in m/s^2.
            imu_gyro_bias (sequence): Constant IMU-frame gyroscope bias in rad/s.
            lidar_freq (float, optional): Lidar scan frequency in Hz. Defaults to one scan
                per step. At most one scan can be returned per step.

        Raises:
            ValueError: If a sensor, room, or timing parameter is invalid.
        """
        # Sanity check.
        scalars = np.array(
            [size, robot_radius, action_dt, ceiling_height, lidar_range],
            dtype=float,
        )
        noises = np.array([lidar_noise_std, imu_accel_noise_std, imu_gyro_noise_std], dtype=float)
        angles = np.array([lidar_angle_min, lidar_angle_max, lidar_angle_increment], dtype=float)
        lidar_pos_body = np.asarray(lidar_pos_body, dtype=float)
        lidar_quat_body = np.asarray(lidar_quat_body, dtype=float)
        accel_bias = np.asarray(imu_accel_bias, dtype=float)
        gyro_bias = np.asarray(imu_gyro_bias, dtype=float)
        if (
            not isinstance(size, (int, np.integer))
            or isinstance(size, (bool, np.bool_))
            or not np.all(np.isfinite(scalars))
            or np.any(scalars <= 0)
            or 2 * robot_radius >= size
            or lidar_pos_body.shape != (3,)
            or not np.all(np.isfinite(lidar_pos_body))
            or lidar_quat_body.shape != (4,)
            or not np.all(np.isfinite(lidar_quat_body))
            or lidar_pos_body[2] >= ceiling_height
            or not np.all(np.isfinite(noises))
            or np.any(noises < 0)
            or not np.all(np.isfinite(angles))
            or lidar_angle_increment <= 0
            or lidar_angle_max < lidar_angle_min
            or accel_bias.shape != (3,)
            or gyro_bias.shape != (3,)
            or not np.all(np.isfinite(accel_bias))
            or not np.all(np.isfinite(gyro_bias))
        ):
            raise ValueError('Invalid room, timing, or sensor parameters')
        if lidar_freq is not None and (not np.isfinite(lidar_freq) or lidar_freq <= 0):
            raise ValueError('lidar_freq must be finite and positive')

        super().__init__()

        self.size = size
        self.ceiling_height = ceiling_height
        self.state_transition_type = EnvType.DETERMINISTIC.value
        self.state_transition_dist_type = DistributionType.NOT_APPLICABLE.value
        self.observability = EnvType.PARTIALLY_OBSERVABLE.value
        self.observation_dist_type = DistributionType.GENERAL.value
        self.timestamp = 0.0
        self.interactive_viz = False
        self._render_figure = None

        # Initialize robot
        self.robot_radius = robot_radius
        self.action_dt = action_dt
        self.robot_model = DiffDrive(wheel_radius=0.05, wheel_dist=0.2, dt=action_dt)
        self.state_space = ContinuousSpace(
            low=[0, 0, -np.pi], high=[size, size, np.pi]
        )
        self.action_space = ContinuousSpace(low=[-np.inf, -np.inf], high=[np.inf, np.inf])

        # Initialize IMU parameters
        self.imu_accel_noise_std = imu_accel_noise_std
        self.imu_gyro_noise_std = imu_gyro_noise_std
        self.imu_accel_bias = accel_bias.copy()
        self.imu_gyro_bias = gyro_bias.copy()
        self.gravity_world = np.array([0.0, 0.0, -9.81])
        self._last_imu_lin_vel_world = np.zeros(3)
        self._last_imu_sample = None
        self.imu_pos_body = np.array([0, 0, 0])
        self.R_body_to_imu = np.eye(3)

        # Initialize lidar parameters
        intervals = (lidar_angle_max - lidar_angle_min) / lidar_angle_increment
        if not np.isfinite(intervals) or not np.isclose(
            intervals, np.rint(intervals), rtol=1e-7, atol=1e-9
        ):
            raise ValueError('angle_max must be an integer number of increments from angle_min')
        ray_count = int(np.rint(intervals)) + 1

        self.observation_space = ContinuousSpace(
            low=[0] * ray_count, high=[lidar_range] * ray_count
        )
        self.lidar_range = lidar_range
        self.lidar_freq = 1.0 / action_dt if lidar_freq is None else float(lidar_freq)
        self._last_lidar_tick = 0
        self.angle_min = lidar_angle_min
        self.angle_max = lidar_angle_max
        self.angle_increment = lidar_angle_increment
        self.lidar_noise_std = lidar_noise_std
        self.lidar_pos_body = lidar_pos_body.copy()
        self.R_body_to_lidar = Rotation.from_quat(lidar_quat_body).as_matrix()
        azimuths = lidar_angle_min + lidar_angle_increment * np.arange(ray_count)
        self._lidar_directions = np.column_stack(
            (np.cos(azimuths), np.sin(azimuths), np.zeros_like(azimuths))
        )
        self._last_lidar_scan = None

    @override
    def reset(self, empty=False, random_env=True):
        """Reset the room and return an initial scan and stationary IMU sample.

        Args:
            empty (bool): Remove cylindrical obstacles if true; room boundaries remain.
            random_env (bool): Randomize obstacles and start and goal poses.

        Returns:
            tuple: An (N, 3) lidar-frame point cloud and an info dictionary with
                the six-element IMU-frame measurement, timestamp in seconds, and
                ``lidar_updated`` flag. The initial scan is sampled at time zero.

        Raises:
            ValueError: If the default start pose is invalid for the room.
            RuntimeError: If a valid random pose cannot be sampled.
        """
        self.timestamp = 0.0
        self.step_cnt = 0
        self._last_lidar_tick = 0
        self._last_imu_lin_vel_world = np.zeros(3)

        if random_env:
            if empty:
                self.obstacles = []
            else:
                self.obstacles = [
                    np.random.uniform([0, 0, 0.1], [self.size, self.size, 1]).tolist()
                    for _ in range(5)
                ]
            self.start_state = self._random_valid_state()
            self.goal_state = self._random_valid_state()
        else:
            self.obstacles = [] if empty else [obstacle.copy() for obstacle in DEFAULT_OBSTACLES]
            self.start_state = np.array(DEFAULT_START, dtype=float)
            self.goal_state = np.array(DEFAULT_GOAL, dtype=float)

        if not self.is_state_valid(self.start_state):
            raise ValueError('The initial pose is not valid for this room and robot radius')
        self.cur_state = self.start_state.copy()
        points = self.sample_observation(self.cur_state)
        self._last_lidar_scan = points.copy()

        info = {
            'imu': self._sample_imu(self.cur_state, np.zeros(2)),
            'timestamp': self.timestamp,
            'lidar_updated': True,
        }
        self._last_imu_sample = info['imu'].copy()
        return points, info

    def _random_valid_state(self):
        """Sample a collision-free pose.

        Returns:
            np.ndarray: Body pose [x, y, yaw] in the world frame.

        Raises:
            RuntimeError: If no valid pose is found in 1000 attempts.
        """
        for _ in range(1000):
            state = np.random.uniform(
                [self.robot_radius, self.robot_radius, -np.pi],
                [self.size - self.robot_radius, self.size - self.robot_radius, np.pi],
            )
            if self.is_state_valid(state):
                return state
            
        raise RuntimeError('Could not sample a valid robot pose in 1000 attempts')

    @override
    def state_transition_func(self, state, action):
        """Compute the proposed pose after applying an action for one interval.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.
            action (np.ndarray): Forward velocity in m/s and angular velocity in rad/s.

        Returns:
            np.ndarray: Proposed body pose [x, y, yaw] in the world frame.
        """
        return self.robot_model.control(state, action, dt=self.action_dt)

    @override
    def sample_state_transition(self, state, action):
        """Apply an action, rejecting the motion if the proposed pose collides.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.
            action (np.ndarray): Forward velocity in m/s and angular velocity in rad/s.

        Returns:
            tuple: The resulting pose, zero reward, collision termination flag,
                false truncation flag, and info dictionary with a collision flag.
        """
        new_state = self.state_transition_func(state, action)
        is_term = self.is_state_terminal(new_state)

        return state.copy() if is_term else new_state, 0.0, is_term, False, {'collision': is_term}

    @override
    def is_state_valid(self, state):
        """Check whether the robot is inside the room and clear of obstacles.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.

        Returns:
            bool: Whether the pose is collision-free.
        """
        x, y = state[:2]
        return (
            self.robot_radius < x < self.size - self.robot_radius
            and self.robot_radius < y < self.size - self.robot_radius
            and all(
                np.linalg.norm(state[:2] - np.asarray(obstacle[:2]))
                > obstacle[2] + self.robot_radius
                for obstacle in self.obstacles
            )
        )

    @override
    def is_state_terminal(self, state):
        """Check whether the pose collides with a wall or obstacle.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.

        Returns:
            bool: Whether the pose is terminal due to a collision.
        """
        return not self.is_state_valid(state)

    @override
    def reward_func(self, state, action=None, new_state=None):
        """Return zero because this environment is intended for odometry.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.
            action (np.ndarray, optional): Forward velocity and angular velocity.
            new_state (np.ndarray, optional): Resulting body pose in the world frame.

        Returns:
            float: Zero reward.
        """
        return 0.0

    @override
    def step(self, action):
        """Advance one interval using [linear velocity, angular velocity].

        Args:
            action (np.ndarray): Forward velocity in m/s and angular velocity in rad/s.

        Returns:
            tuple: An (N, 3) lidar-frame point cloud, zero reward, collision
                termination flag, time-limit truncation flag, and info dictionary
                containing IMU-frame measurement, timestamp, collision flag, and
                ``lidar_updated``. A step without a scan returns an empty (0, 3) array.
                A colliding motion is rejected and the robot stops for the interval.

        Raises:
            ValueError: If the action is not a finite two-element vector.
        """
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError('action must contain finite linear velocity and angular velocity')
        
        new_state, reward, terminated, _, info = self.sample_state_transition(
            self.cur_state, action
        )

        # Sample the IMU every step and lidar at its scheduled rate.
        imu_action = np.zeros(2) if terminated else action
        imu_data = self._sample_imu(new_state, imu_action)
        timestamp = (self.step_cnt + 1) * self.action_dt
        lidar_phase = timestamp * self.lidar_freq
        rounding_tolerance = 4 * np.finfo(float).eps * max(1.0, abs(lidar_phase))
        lidar_tick = int(np.floor(lidar_phase + rounding_tolerance))
        lidar_updated = lidar_tick > self._last_lidar_tick
        lidar_points = (
            self.sample_observation(new_state) if lidar_updated else np.empty((0, 3))
        )

        self.cur_state = new_state
        self.step_cnt += 1
        self.timestamp = timestamp
        if lidar_updated:
            self._last_lidar_tick = lidar_tick

        # IMU data enters info
        info.update(
            imu=imu_data,
            timestamp=self.timestamp,
            lidar_updated=lidar_updated,
        )
        
        self._last_lidar_scan = lidar_points.copy()
        self._last_imu_sample = imu_data.copy()

        return lidar_points, reward, terminated, self.step_cnt >= self.max_steps, info

    def _sample_imu(self, state, action):
        """Sample linear acceleration and angular velocity in the IMU frame.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.
            action (np.ndarray): Body forward velocity in m/s and angular velocity in rad/s.

        Returns:
            np.ndarray: Three-axis specific force in m/s^2 followed by three-axis
                angular velocity in rad/s, both in the IMU frame.
        """
        body_yaw_world = state[2]
        body_se2_lin_vel, body_se2_ang_vel = action
        cos_yaw, sin_yaw = np.cos(body_yaw_world), np.sin(body_yaw_world)

        # Prepare variables 
        R_world_to_body = np.array(
            [[cos_yaw, -sin_yaw, 0], [sin_yaw, cos_yaw, 0], [0, 0, 1]]
        )
        R_world_to_imu = R_world_to_body @ self.R_body_to_imu
        body_ang_vel = np.array([0.0, 0.0, body_se2_ang_vel])
        body_lin_vel = np.array([body_se2_lin_vel, 0.0, 0.0])

        # --------- Calculate IMU linear acceleration ---------
        # * A rigid offset r has velocity v_imu = v_body + omega x r.
        # * Differencing this world-frame velocity also captures tangential and
        # * centripetal acceleration at the IMU over each sampling interval:

        # IMU velocity in body frame
        imu_lin_vel_body = (
            body_lin_vel
            + np.cross(body_ang_vel, self.imu_pos_body)
        )

        # IMU velocity in world frame
        imu_lin_vel_world = R_world_to_body @ imu_lin_vel_body

        # IMU acceleration in world frame
        imu_lin_acc_world = (
            imu_lin_vel_world - self._last_imu_lin_vel_world
        ) / self.action_dt
        self._last_imu_lin_vel_world = imu_lin_vel_world.copy()

        # Minus gravity to get proper accelerometer reading
        #* An accelerometer measures R_world_to_imu.T @ (a_imu_world - g_world);
        #* at rest, an upright IMU reports +9.81 m/s^2 along z.
        imu_lin_acc_world -= self.gravity_world

        # Transform back to IMU frame
        imu_lin_acc = R_world_to_imu.T @ imu_lin_acc_world

        # --------- Calculate IMU ang velocity ---------
        # Angular velocity in the IMU frame.
        imu_ang_vel = self.R_body_to_imu.T @ body_ang_vel

        # Add bias and noise
        imu_lin_acc_noisy = (
            imu_lin_acc
            + self.imu_accel_bias
            + np.random.normal(0.0, self.imu_accel_noise_std, 3)
        )
        imu_ang_vel_noisy = (
            imu_ang_vel
            + self.imu_gyro_bias
            + np.random.normal(0.0, self.imu_gyro_noise_std, 3)
        )
        return np.concatenate((imu_lin_acc_noisy, imu_ang_vel_noisy))

    def _lidar_pose_world(self, state):
        """Return the lidar origin and orientation in the world frame.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.

        Returns:
            tuple: Lidar position in the world frame and rotation matrix mapping
                lidar-frame vectors to the world frame.
        """
        yaw = state[2]
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        R_world_to_body = np.array(
            [[cos_yaw, -sin_yaw, 0], [sin_yaw, cos_yaw, 0], [0, 0, 1]]
        )
        lidar_pos_world = np.array([state[0], state[1], 0.0]) + (
            R_world_to_body @ self.lidar_pos_body
        )
        return lidar_pos_world, R_world_to_body @ self.R_body_to_lidar

    @override
    def observation_func(self, state):
        """Compute noiseless planar lidar returns.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.

        Returns:
            np.ndarray: An (N, 3) array of lidar-frame points within sensor range.
        """
        lidar_pos_world, R_world_to_lidar = self._lidar_pose_world(state)
        rays_world = self._lidar_directions @ R_world_to_lidar.T
        ranges = np.full(len(rays_world), np.inf)
        bounds = np.array([self.size, self.size, self.ceiling_height])

        # A tilted planar scan can hit the floor and ceiling as well as walls.
        for axis in range(3):
            for boundary in (0.0, bounds[axis]):
                distance = np.zeros(len(rays_world))
                nonparallel = np.abs(rays_world[:, axis]) > 1e-12
                np.divide(
                    boundary - lidar_pos_world[axis],
                    rays_world[:, axis],
                    out=distance,
                    where=nonparallel,
                )
                points_world = lidar_pos_world + distance[:, None] * rays_world
                valid = (
                    nonparallel
                    & (distance > 1e-9)
                    & np.all(points_world >= -1e-9, axis=1)
                    & np.all(points_world <= bounds + 1e-9, axis=1)
                )
                ranges = np.minimum(ranges, np.where(valid, distance, np.inf))

        # Solve |offset + distance * ray_xy|^2 = radius^2 for cylinder sides.
        for x, y, radius in self.obstacles:
            offset = lidar_pos_world[:2] - np.array([x, y])
            horizontal = rays_world[:, :2]
            a = np.sum(horizontal**2, axis=1)
            b = 2 * (horizontal @ offset)
            c = offset @ offset - radius**2
            discriminant = b**2 - 4 * a * c
            valid = (a > 1e-12) & (discriminant >= 0)
            root = np.sqrt(np.maximum(discriminant, 0))
            for sign in (-1, 1):
                distance = np.zeros(len(rays_world))
                np.divide(-b + sign * root, 2 * a, out=distance, where=valid)
                points_world = lidar_pos_world + distance[:, None] * rays_world
                hit = (
                    valid
                    & (distance > 1e-9)
                    & np.all(points_world >= -1e-9, axis=1)
                    & np.all(points_world <= bounds + 1e-9, axis=1)
                )
                ranges = np.minimum(ranges, np.where(hit, distance, np.inf))

        hit = ranges <= self.lidar_range
        return self._lidar_directions[hit] * ranges[hit, None]

    @override
    def sample_observation(self, state):
        """Sample a lidar scan with independent Gaussian range noise.

        This samples on demand; only ``step`` applies the lidar frequency.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.

        Returns:
            np.ndarray: An (N, 3) array of noisy lidar-frame points. Rays with no
                return or nonpositive noisy range are omitted.
        """
        points = self.observation_func(state)
        ranges = np.linalg.norm(points, axis=1)
        noisy_ranges = np.clip(
            ranges + np.random.normal(0.0, self.lidar_noise_std, len(ranges)),
            0.0,
            self.lidar_range,
        )
        valid = noisy_ranges > 0
        return points[valid] * (noisy_ranges[valid] / ranges[valid])[:, None]

    @override
    def observation_jacobian(self, state, observation):
        """Reject the fixed-size Gaussian observation model used by the EKF.

        Args:
            state (np.ndarray): Body pose [x, y, yaw] in the world frame.
            observation (np.ndarray): Lidar-frame point cloud.

        Raises:
            NotImplementedError: Lidar point clouds require data association and
                a measurement model.
        """
        raise NotImplementedError(
            'Lidar point clouds require data association and a measurement model'
        )
    
    @override
    def render(self):
        """Display the room, latest lidar scan, and IMU-frame readings.

        Set ``interactive_viz`` to true before calling repeatedly to animate the
        simulation. Otherwise, the figure blocks until closed.

        Raises:
            RuntimeError: If the environment has not been reset.
        """
        if self._last_lidar_scan is None:
            raise RuntimeError('Reset the environment before rendering')

        if self._render_figure is None or not plt.fignum_exists(self._render_figure.number):
            if self.interactive_viz:
                plt.ion()
            self._render_figure = plt.figure(figsize=(13, 6))
            self._render_map = self._render_figure.add_subplot(121)
            self._render_cloud = self._render_figure.add_subplot(122, projection='3d')

        ax = self._render_map
        cloud_ax = self._render_cloud
        ax.clear()
        cloud_ax.clear()

        x, y, yaw = self.cur_state
        lidar_pos_world, R_world_to_lidar = self._lidar_pose_world(self.cur_state)
        points = self._last_lidar_scan
        points_world = points @ R_world_to_lidar.T + lidar_pos_world

        for obstacle_x, obstacle_y, radius in self.obstacles:
            ax.add_patch(plt.Circle((obstacle_x, obstacle_y), radius, color='gray'))
            angles = np.linspace(0, 2 * np.pi, 30)
            heights = np.array([0, self.ceiling_height])
            angle_grid, height_grid = np.meshgrid(angles, heights)
            cloud_ax.plot_surface(
                obstacle_x + radius * np.cos(angle_grid),
                obstacle_y + radius * np.sin(angle_grid),
                height_grid,
                color='gray',
                alpha=0.3,
                linewidth=0,
            )

        ax.add_patch(
            plt.Rectangle((0, 0), self.size, self.size, fill=False, edgecolor='black', linewidth=2)
        )
        ax.scatter(points_world[:, 0], points_world[:, 1], c='tab:orange', s=3, label='Lidar')
        ax.add_patch(plt.Circle((x, y), self.robot_radius, color='tab:blue', label='Robot'))
        ax.arrow(
            x,
            y,
            self.robot_radius * np.cos(yaw),
            self.robot_radius * np.sin(yaw),
            color='white',
            head_width=self.robot_radius * 0.4,
        )
        ax.set(xlim=(0, self.size), ylim=(0, self.size), xlabel='x (m)', ylabel='y (m)')
        ax.set_aspect('equal')
        ax.set_title(f'Top view, t = {self.timestamp:.2f} s')
        ax.legend(loc='upper right')
        accel = ', '.join(f'{value:+.2f}' for value in self._last_imu_sample[:3])
        gyro = ', '.join(f'{value:+.2f}' for value in self._last_imu_sample[3:])
        ax.text(
            0.02,
            0.98,
            f'IMU frame (x, y, z)\nAccel (m/s^2): {accel}\nGyro (rad/s): {gyro}',
            transform=ax.transAxes,
            va='top',
            bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none'},
        )

        cloud_ax.scatter(
            points_world[:, 0],
            points_world[:, 1],
            points_world[:, 2],
            c='tab:orange',
            s=3,
            depthshade=False,
        )
        cloud_ax.scatter(*lidar_pos_world[:, None], c='tab:blue', s=30)
        cloud_ax.set(
            xlim=(0, self.size),
            ylim=(0, self.size),
            zlim=(0, self.ceiling_height),
            xlabel='x (m)',
            ylabel='y (m)',
            zlabel='z (m)',
            title='Planar lidar scan',
        )
        cloud_ax.set_box_aspect((self.size, self.size, self.ceiling_height))
        self._render_figure.tight_layout()
        if self.interactive_viz:
            plt.show(block=False)
            plt.pause(0.01)
        else:
            plt.show()

if __name__ == "__main__":
    env = DiffDriveLocalization(
        action_dt=0.1,
        lidar_angle_min=-np.pi / 2,
        lidar_angle_max=np.pi / 2,
        lidar_angle_increment=np.pi / 180,
    )
    env.interactive_viz = True
    points, info = env.reset(random_env=False)
    print(f't={info["timestamp"]:.1f}s: {len(points)} lidar points, IMU {info["imu"]}')
    env.render()

    for i in range(100):
        points, _, terminated, truncated, info = env.step(np.array([0.2, 0.1]))
        env.render()

        if terminated or truncated:
            break

    print(f't={info["timestamp"]:.1f}s: {len(points)} lidar points, IMU {info["imu"]}')
    plt.ioff()
    plt.show()