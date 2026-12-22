"""Compare EKF and IEKF; pass --animate to watch the simulation live."""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

from robotics_algorithm.env.continuous_2d.diff_drive_2d_localization import DiffDrive2DLocalization
from robotics_algorithm.core_algorithms.state_estimation.extended_kalman_filter import ExtendedKalmanFilter
from robotics_algorithm.core_algorithms.state_estimation.iterative_ekf import IEKF
from robotics_algorithm.utils.ui_utils import LiveLocalizationPlot


MEASUREMENT_INTERVAL_STEPS = 20

def main(animate=False):
    # Use the same reproducible measurement sequence for both filters.
    np.random.seed(42)
    # Position noise accumulates between measurements; keep heading noise small enough
    # for the open-loop controls to produce a recognizable spiral.
    env = DiffDrive2DLocalization(
        action_dt=0.1, use_landmarks=True, state_transition_noise_std=[0.01, 0.01, 0.01]
    )
    env.reset(empty=True, random_env=False)
    env.start_state = np.array([5.0, 5.0, 0.0])
    env.cur_state = env.start_state.copy()

    # Both filters start with the same uncertain, deliberately inaccurate pose.
    filters = {'EKF': ExtendedKalmanFilter(env), 'IEKF': IEKF(env)}
    for estimator in filters.values():
        estimator.set_initial_state(np.array([2.0, 3.0, 0.5]))

    # Run the simulation and collect true states and filter estimates.
    true_states = [env.cur_state.copy()]
    estimates = {name: [estimator.get_state().copy()] for name, estimator in filters.items()}
    position_covariances = {
        name: [np.trace(estimator.state_cov[:2, :2])] for name, estimator in filters.items()
    }
    measurement_indices = []
    num_steps = 500
    live_plot = LiveLocalizationPlot(env, filters) if animate else None
    print(
        f'Prediction: {1 / env.action_dt:g} Hz; '
        f'landmark measurements: {1 / (MEASUREMENT_INTERVAL_STEPS * env.action_dt):g} Hz'
    )
    for step in range(num_steps):
        step_start = time.monotonic() if live_plot is not None else 0.0
        # Match the EKF example: v = 0.2 and omega = v / (1 + 0.01 * t).
        action = np.array([0.2, 0.2 / (1.0 + 0.01 * step * env.action_dt)])
        # The environment samples an observation every step; only use it at the sensor rate.
        observation, _, terminated, truncated, _ = env.step(action)
        true_states.append(env.cur_state.copy())
        has_measurement = (step + 1) % MEASUREMENT_INTERVAL_STEPS == 0
        if has_measurement:
            measurement_indices.append(step + 1)
        for name, estimator in filters.items():
            estimator.predict(action)
            if has_measurement:
                estimator.update(observation)

            estimates[name].append(estimator.state.copy())
            position_covariances[name].append(np.trace(estimator.state_cov[:2, :2]))
        if live_plot is not None:
            live_plot.update(
                env, filters, observation if has_measurement else None, step + 1,
                env.action_dt - (time.monotonic() - step_start),
                true_states, estimates,
            )
        if terminated or truncated:
            break

    if live_plot is not None:
        plt.close(live_plot.fig)

    # Render the paths as in the EKF example. Landmark observations are ranges and
    # bearings, not Cartesian poses, so they cannot be plotted as a state path.
    true_states = np.asarray(true_states)
    env.add_state_path(true_states, id='groundtruth')
    position_errors = {}
    for name, states in estimates.items():
        states = np.asarray(states)
        # State residuals use the environment's wrapped heading difference.
        state_errors = np.asarray([
            env.state_box_minus(state, truth) for state, truth in zip(states, true_states)
        ])

        position_errors[name] = np.linalg.norm(state_errors[:, :2], axis=1)
        update_errors = position_errors[name][measurement_indices]
        if len(update_errors):
            first_measurement = measurement_indices[0]
            after_first = state_errors[first_measurement:]
            after_first_rmse = np.sqrt(np.mean(after_first**2, axis=0))
            print(
                f'{name} state RMSE (from first measurement, x/y/theta; '
                f'position units/radians): {after_first_rmse[0]:.3f}, '
                f'{after_first_rmse[1]:.3f}, {after_first_rmse[2]:.3f}'
            )
        else:
            print(f'{name} RMSE from first measurement: unavailable (no measurements received)')
        env.add_state_path(states, id=name)
    env.render()

    # Compare errors and positional uncertainty between measurement updates.
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    times = np.arange(len(true_states)) * env.action_dt
    for name, error in position_errors.items():
        plt.plot(times, error, label=name)
        plt.scatter(times[measurement_indices], error[measurement_indices], s=15)
    plt.xlabel('Time (s)')
    plt.ylabel('Position error')
    plt.title('Dots: measurement updates')
    plt.legend()

    plt.subplot(1, 2, 2)
    for name, covariance in position_covariances.items():
        plt.plot(times, covariance, label=name)
    plt.xlabel('Time (s)')
    plt.ylabel('Position covariance trace (distance squared)')
    plt.title('Position uncertainty')
    plt.yscale('log')
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare EKF and IEKF landmark localization.')
    parser.add_argument('--animate', action='store_true', help='Show the simulation live.')
    main(animate=parser.parse_args().animate)
