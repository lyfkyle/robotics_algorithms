import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial.transform import Rotation as R
import numpy as np

from robotics_algorithm.domain_algorithms.navigation.fast_lio_odometry_fusion.fast_lio2 import FastLIO2
from robotics_algorithm.env.navigation.diff_drive_loc import DiffDriveLocalization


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

    Args:
        env (DiffDriveLocalization): The reset environment for the run.
        fast_lio (FastLIO2): The filter being visualized.

    Returns:
        tuple: The figure and a function accepting true and estimated position histories.
    """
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

    def update_plot(true_positions, estimated_positions):
        """Refresh all panels using the current environment, filter, and position histories.

        Args:
            true_positions (list): Ground-truth positions.
            estimated_positions (list): Estimated positions.
        """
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

    return fig, update_plot


lidar_pos_body = [0.0, 0.0, 0.0]
lidar_quat_body = [0.0, 0.0, 0.0, 1.0]
env = DiffDriveLocalization(lidar_pos_body=lidar_pos_body,
                            lidar_quat_body=lidar_quat_body)
fast_lio = FastLIO2(env)

# Test 1: empty environment, spiral trajectory, robot start at (5,5)
observation, info = env.reset(empty=True, random_env=False)
env.cur_state[:2] = np.array([5.0, 5.0])

fast_lio.set_initial_state(env.cur_state[:3], R.from_euler('z', env.cur_state[2]).as_quat(scalar_first=True))

true_positions = [env.cur_state[:2].copy()]
estimated_positions = [fast_lio.nominal_state[:2].copy()]
print('Showing the last LiDAR linearization and point-to-line residuals.')

fig, update_plot = create_plot(env, fast_lio)
update_plot(true_positions, estimated_positions)
plt.show(block=False)
plt.pause(0.001)

# Command the robot to follow a spiral trajectory.
for step in range(500):
    if not plt.fignum_exists(fig.number):
        break
    action = spiral_velocity(0.5, 0.02, step * env.action_dt, 0.15)
    observation, _, terminated, truncated, info = env.step(action)
    fast_lio.predict(info['imu'])
    fast_lio.update(observation)

    true_positions.append(env.cur_state[:2].copy())
    estimated_positions.append(fast_lio.state[:2].copy())
    update_plot(true_positions, estimated_positions)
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