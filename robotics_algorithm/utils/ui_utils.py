import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

class LiveLocalizationPlot:
    """Display trajectories, robot poses and headings, 2-sigma ellipses, and measurements."""

    def __init__(self, env, filters):
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.ax.scatter(
            env.landmark_poss[:, 0], env.landmark_poss[:, 1],
            marker='*', c='purple', s=100, label='Landmarks',
        )
        self.ax.set(xlim=(-1, env.size + 1), ylim=(-1, env.size + 1), xlabel='x', ylabel='y')
        self.ax.set_aspect('equal')
        self.ax.grid()
        self.truth, = self.ax.plot([], [], 'o', color='tab:blue', label='Ground truth')
        self.truth_path, = self.ax.plot([], [], '-', color='tab:blue', alpha=0.7)
        self.truth_heading = self.ax.arrow(
            0, 0, 0, 0, head_width=0.1, head_length=0.2, color='tab:blue', zorder=3,
        )
        self.estimates = {}
        self.estimate_paths = {}
        self.estimate_headings = {}
        self.ellipses = {}
        for name, color in zip(filters, ('tab:orange', 'tab:green')):
            self.estimates[name], = self.ax.plot([], [], 'o', color=color, label=name)
            self.estimate_paths[name], = self.ax.plot([], [], '-', color=color, alpha=0.7)
            self.estimate_headings[name] = self.ax.arrow(
                0, 0, 0, 0, head_width=0.1, head_length=0.2, color=color, zorder=3,
            )
            ellipse = Ellipse((0, 0), 0, 0, fill=False, color=color, linewidth=1.5)
            self.ax.add_patch(ellipse)
            self.ellipses[name] = ellipse
        self.measurements = [
            self.ax.plot([], [], '--x', color='gray', alpha=0.7,
                         label='Noisy measurements (truth frame)' if i == 0 else None)[0]
            for i in range(len(env.landmark_poss))
        ]
        self.ax.legend()
        plt.show(block=False)

    @staticmethod
    def _update_heading(arrow, state, robot_radius):
        length = robot_radius * 1.5
        arrow.set_data(
            x=state[0], y=state[1],
            dx=length * np.cos(state[2]), dy=length * np.sin(state[2]),
        )

    def update(self, env, filters, observation, step, delay, true_states, estimates):
        if not plt.fignum_exists(self.fig.number):
            return
        self.truth.set_data([env.cur_state[0]], [env.cur_state[1]])
        self._update_heading(self.truth_heading, env.cur_state, env.robot_radius)
        trajectory = np.asarray(true_states)
        self.truth_path.set_data(trajectory[:, 0], trajectory[:, 1])
        for name, estimator in filters.items():
            state = estimator.get_state()
            self.estimates[name].set_data([state[0]], [state[1]])
            self._update_heading(self.estimate_headings[name], state, env.robot_radius)
            trajectory = np.asarray(estimates[name])
            self.estimate_paths[name].set_data(trajectory[:, 0], trajectory[:, 1])
            covariance = estimator.state_cov[:2, :2]
            # P = V diag(lambda) V.T: the ellipse's 2-sigma semi-axes are 2*sqrt(lambda).
            eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
            if eigenvalues[0] < -1e-10:
                raise ValueError(f'{name} position covariance is not positive semidefinite')
            eigenvalues = np.maximum(eigenvalues, 0)
            major_axis = eigenvectors[:, 1]
            ellipse = self.ellipses[name]
            ellipse.center = state[:2]
            ellipse.width, ellipse.height = 4 * np.sqrt(eigenvalues[::-1])
            ellipse.angle = np.degrees(np.arctan2(major_axis[1], major_axis[0]))

        for index, line in enumerate(self.measurements):
            if observation is None:
                line.set_data([], [])
            else:
                distance, bearing = observation[2 * index : 2 * index + 2]
                angle = env.cur_state[2] + bearing
                endpoint = env.cur_state[:2] + distance * np.array([np.cos(angle), np.sin(angle)])
                line.set_data([env.cur_state[0], endpoint[0]], [env.cur_state[1], endpoint[1]])
        self.ax.set_title(f'Time: {step * env.action_dt:.1f} s (ellipses: 2-sigma)')
        self.fig.canvas.draw_idle()
        plt.pause(max(0.001, delay))