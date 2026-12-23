import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from scipy.spatial.transform import Rotation as R
import numpy as np

from robotics_algorithm.domain_algorithms.navigation.fast_lio_odometry_fusion.fast_lio2 import FastLIO2
from robotics_algorithm.env.navigation.diff_drive_loc import DiffDriveLocalization
from robotics_algorithm.utils.transformation import se2_to_pos_quat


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

def create_plot(env, fast_lio):
    """Create the visualization and an update function for one run.

    Robot poses and trajectories refresh every step; scans, maps, and the state
    table refresh when a scan arrives.

    Args:
        env (DiffDriveLocalization): The reset environment for the run.
        fast_lio (FastLIO2): The filter being visualized.

    Returns:
        tuple: The figure and a function accepting position histories and a lidar scan.
    """
    plt.ion()
    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.8, 1, 1.05))
    env_ax = fig.add_subplot(grid[:, 0])
    map_ax = fig.add_subplot(grid[0, 1])
    association_ax = fig.add_subplot(grid[1, 1])
    state_ax = fig.add_subplot(grid[:, 2])
    env_ax.add_patch(
        plt.Rectangle((0, 0), env.size, env.size, fill=False, edgecolor='black', label='Walls')
    )
    for obstacle_x, obstacle_y, radius in env.obstacles:
        env_ax.add_patch(plt.Circle((obstacle_x, obstacle_y), radius, color='gray'))
    env_map = env_ax.scatter([], [], s=3, c='gray', alpha=0.4, label='Estimated local map')
    env_scan = env_ax.scatter(
        [], [], s=8, c='tab:orange', label='LiDAR scan (ground-truth pose)'
    )
    env_residuals = LineCollection(
        [], colors='tab:red', linewidths=1, label='Estimated point-to-line residual'
    )
    env_ax.add_collection(env_residuals)
    truth_path, = env_ax.plot([], [], c='tab:blue', label='Ground truth')
    estimate_path, = env_ax.plot([], [], c='tab:green', label='Fast-LIO estimate')
    truth_position, = env_ax.plot([], [], 'o', c='tab:blue', markersize=8)
    estimate_position, = env_ax.plot([], [], 'x', c='tab:green', markersize=8)
    truth_heading = FancyArrowPatch(
        (0, 0), (0, 0), arrowstyle='-|>', mutation_scale=15,
        color='tab:blue', linewidth=3, zorder=5,
    )
    estimate_heading = FancyArrowPatch(
        (0, 0), (0, 0), arrowstyle='-|>', mutation_scale=10,
        color='tab:green', linewidth=1.5, zorder=6,
    )
    env_ax.add_patch(truth_heading)
    env_ax.add_patch(estimate_heading)
    env_ax.set(xlim=(-0.5, env.size + 0.5), ylim=(-0.5, env.size + 0.5))
    env_legend = env_ax.legend(loc='upper right')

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
        [], [], s=8, c='tab:orange', label='LiDAR scan (estimated pose)'
    )
    association_residuals = LineCollection(
        [], colors='tab:red', linewidths=1, label='Point-to-line residual'
    )
    association_ax.add_collection(association_residuals)
    map_ax.set_title('Local map (world-aligned)')
    association_ax.set_title('LiDAR associations (last linearization)')
    map_legend = map_ax.legend(loc='upper right', fontsize='small')
    association_legend = association_ax.legend(loc='upper right', fontsize='small')
    for ax in (env_ax, map_ax, association_ax):
        ax.set(xlabel='x (m)', ylabel='y (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.set_autoscale_on(False)
    state_ax.set_axis_off()
    state_ax.set_title('State (IMU biases)', loc='left', fontsize='medium')
    state_text = state_ax.text(
        0, 0.98, '', transform=state_ax.transAxes, va='top', family='monospace', fontsize=9
    )
    env_title = env_ax.set_title('Environment and trajectories')
    fig.tight_layout()

    scan_artists = [
        env_map, env_scan, env_residuals, *map_plots, *map_centers, *map_boundaries,
        association_points, association_scan, association_residuals, state_text,
    ]
    motion_artists = [
        truth_path, estimate_path, truth_position, estimate_position, truth_heading,
        estimate_heading, *map_robots, env_title,
    ]
    legends = (env_legend, map_legend, association_legend)
    scan_artists.sort(key=lambda artist: artist.get_zorder())
    motion_artists.sort(key=lambda artist: artist.get_zorder())
    use_blit = fig.canvas.supports_blit
    background = None
    scan_background = None
    legend_backgrounds = []
    map_view = None

    if use_blit:
        for artist in scan_artists + motion_artists:
            artist.set_animated(True)

    def draw_artists(artists):
        """Draw animated artists onto the current canvas."""
        for artist in artists:
            artist.axes.draw_artist(artist)

    def refresh_scan_background():
        """Cache the latest scan and map over the static figure background."""
        nonlocal scan_background
        fig.canvas.restore_region(background)
        draw_artists(scan_artists)
        for region in legend_backgrounds:
            fig.canvas.restore_region(region)
        scan_background = fig.canvas.copy_from_bbox(fig.bbox)

    def on_draw(event):
        """Refresh cached backgrounds after a full draw or resize."""
        nonlocal background, legend_backgrounds
        if not use_blit or event.canvas.is_saving():
            return
        background = fig.canvas.copy_from_bbox(fig.bbox)
        # Restore static legend pixels after animated artists to preserve their layering.
        legend_backgrounds = [
            fig.canvas.copy_from_bbox(legend.get_window_extent()) for legend in legends
        ]
        refresh_scan_background()
        draw_artists(motion_artists)
        for region in legend_backgrounds:
            fig.canvas.restore_region(region)

    if use_blit:
        fig.canvas.mpl_connect('draw_event', on_draw)

    def fit_state_text(event=None):
        """Fit state values within their panel after updates and window resizes."""
        if not state_text.get_text():
            return
        state_text.set_fontsize(9)
        text_bounds = state_text.get_window_extent()
        panel_bounds = state_ax.get_window_extent()
        scale = min(
            1.0,
            panel_bounds.width / text_bounds.width,
            (text_bounds.y1 - panel_bounds.y0) / text_bounds.height,
        )
        state_text.set_fontsize(max(1.0, 9 * scale * 0.97))
        if event is not None:
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect('resize_event', fit_state_text)

    def update_plot(true_positions, estimated_positions, observation, scan_updated=True):
        """Refresh all panels using the current environment, filter, and position histories.

        Args:
            true_positions (list): Ground-truth positions.
            estimated_positions (list): Estimated positions.
            observation (np.ndarray): Current lidar-frame scan with shape (N, 3).
            scan_updated (bool): Whether the observation is a newly sampled lidar scan.
        """
        nonlocal map_view
        true_path = np.asarray(true_positions)
        estimated_path = np.asarray(estimated_positions)
        if scan_updated:
            map_points = fast_lio.local_map.get_points()
            lidar_pos_world, R_lidar_to_world = env._lidar_pose_world(env.cur_state)
            true_scan_points = np.asarray(observation).reshape(-1, 3) @ R_lidar_to_world.T
            true_scan_points += lidar_pos_world
            env_map.set_offsets(map_points[:, :2])
            env_scan.set_offsets(true_scan_points[:, :2])
            env_residuals.set_segments(fast_lio.last_association_segments_world[:, :, :2])
            for map_plot in map_plots:
                map_plot.set_offsets(map_points[:, :2])
            association_points.set_offsets(fast_lio.last_association_map_points_world[:, :2])
            association_scan.set_offsets(fast_lio.last_scan_points_world[:, :2])
            association_residuals.set_segments(
                fast_lio.last_association_segments_world[:, :, :2]
            )
        truth_path.set_data(true_path[:, 0], true_path[:, 1])
        estimate_path.set_data(estimated_path[:, 0], estimated_path[:, 1])
        truth_position.set_data([true_path[-1, 0]], [true_path[-1, 1]])
        estimate_position.set_data([estimated_path[-1, 0]], [estimated_path[-1, 1]])
        estimated_rpy = R.from_quat(
            fast_lio.state[6:10], scalar_first=True
        ).as_euler('xyz', degrees=True)
        for heading, position, yaw in (
            (truth_heading, true_path[-1], env.cur_state[2]),
            (estimate_heading, estimated_path[-1], np.radians(estimated_rpy[2])),
        ):
            direction = np.array([np.cos(yaw), np.sin(yaw)])
            heading.set_positions(position, position + max(0.5, 3 * env.robot_radius) * direction)
        env_title.set_text(f'Environment and trajectories, t = {env.timestamp:.2f} s')

        center_x, center_y = fast_lio.local_map.map_center[:2]
        radius = fast_lio.local_map.map_radius
        new_map_view = (center_x, center_y, radius)
        view_changed = new_map_view != map_view
        for center, robot, boundary in zip(map_centers, map_robots, map_boundaries):
            center.set_data([center_x], [center_y])
            robot.set_data([fast_lio.state[0]], [fast_lio.state[1]])
            boundary.center = (center_x, center_y)
        if view_changed:
            for ax in (map_ax, association_ax):
                ax.set(
                    xlim=(center_x - radius, center_x + radius),
                    ylim=(center_y - radius, center_y + radius),
                )
            map_view = new_map_view

        if scan_updated:
            true_state = np.concatenate((
                env.cur_state[:2], [0.0], env._last_imu_lin_vel_world,
                [0.0, 0.0, np.degrees(env.cur_state[2])],
                env.imu_accel_bias, env.imu_gyro_bias, env.gravity_world,
            ))
            estimated_state = np.concatenate((
                fast_lio.state[:6], estimated_rpy,
                fast_lio.state[10:19],
            ))
            state_labels = (
                'x (m)', 'y (m)', 'z (m)',
                'vx (m/s)', 'vy (m/s)', 'vz (m/s)',
                'roll (deg)', 'pitch (deg)', 'yaw (deg)',
                'b_ax (m/s2)', 'b_ay (m/s2)', 'b_az (m/s2)',
                'b_gx (rad/s)', 'b_gy (rad/s)', 'b_gz (rad/s)',
                'gx (m/s2)', 'gy (m/s2)', 'gz (m/s2)',
            )
            state_rows = [
                f'{label:<13}{true_value:>10.3f}{estimated_value:>10.3f}'
                for label, true_value, estimated_value in zip(
                    state_labels, true_state, estimated_state
                )
            ]
            state_text.set_text(
                f'{"":<13}{"Truth":>10}{"Estimate":>10}\n' + '\n'.join(state_rows)
            )
            fit_state_text()
        if use_blit:
            if background is None or view_changed:
                fig.canvas.draw()
            elif scan_updated:
                refresh_scan_background()
            fig.canvas.restore_region(scan_background)
            draw_artists(motion_artists)
            for region in legend_backgrounds:
                fig.canvas.restore_region(region)
            fig.canvas.blit(fig.bbox)
        else:
            fig.canvas.draw_idle()

    return fig, update_plot

# Init env and algorithm
lidar_pos_body = np.array([0.0, 0.0, 0.0])
lidar_quat_body = np.array([0.0, 0.0, 0.0, 1.0])
env = DiffDriveLocalization(lidar_pos_body=lidar_pos_body,
                            lidar_quat_body=lidar_quat_body, action_dt=0.02, lidar_freq=5)
fast_lio = FastLIO2(env)

# Test 1: empty environment, spiral trajectory, robot start at (5,5)
observation, info = env.reset(empty=True, random_env=False)
env.cur_state[:2] = np.array([5.0, 5.0])
observation = env.sample_observation(env.cur_state)

initial_pos, initial_quat = se2_to_pos_quat(env.cur_state[:3], scalar_first=True)
fast_lio.set_initial_state(initial_pos,initial_quat)

true_positions = [env.cur_state[:2].copy()]
estimated_positions = [fast_lio.nominal_state[:2].copy()]
print('Showing the last LiDAR linearization and point-to-line residuals.')

fig, update_plot = create_plot(env, fast_lio)
update_plot(true_positions, estimated_positions, observation, info['lidar_updated'])
plt.show(block=False)
plt.pause(0.001)

# Command the robot to follow a spiral trajectory.
for step in range(5000):
    if not plt.fignum_exists(fig.number):
        break

    action = spiral_velocity(0.5, 0.02, step * env.action_dt, 0.15)
    observation, _, terminated, truncated, info = env.step(action)

    # IMU prediction happens at action_dt, 50Hz
    fast_lio.predict(info['imu'])

    # lidar measurement happens at much slower rate, 5Hz
    if info['lidar_updated']:
        fast_lio.update(observation)

    true_positions.append(env.cur_state[:2].copy())
    estimated_positions.append(fast_lio.state[:2].copy())
    update_plot(true_positions, estimated_positions, observation, info['lidar_updated'])
    plt.pause(0.001)

    if terminated or truncated:
        print('Spiral stopped early due to termination or truncation.')
        break

plt.ioff()
if plt.fignum_exists(fig.number):
    plt.show()

# TODO Test 2: Env with obstacles, follows a predefined trajectory
# env.reset()
# fast_lio.reset()

# TODO Test 3: Add dynamic obstacles, with collisions that lead to noisy IMU readings

# TODO Test 4: Add threshold climbing, leading to tilt and roll.