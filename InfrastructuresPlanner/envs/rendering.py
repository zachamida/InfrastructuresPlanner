"""Plotting of the deterioration state (estimate, uncertainty, inspections and true state) over time."""
import numpy as np


def plot_state(ST, mu, var, y, R, years, plot_type, ax1, ax2, mu_cond=None, color_std='b'):
    """Plot the condition (``ax1``) or the speed (``ax2``) on the original scale.

    ``mu``/``var`` are the estimated mean/variance on the transformed scale, ``y``/``R`` the inspections and
    their error variances, ``mu_cond`` the estimated condition (needed to back-transform the speed)."""
    if plot_type == 'condition':
        mu_cond_original = ST.transformed_to_original(mu)
        y_original = ST.transformed_to_original(y)
        r_above = ST.transformed_to_original(y + 2 * np.sqrt(R)) - y_original
        r_under = y_original - ST.transformed_to_original(y - 2 * np.sqrt(R))
        std = np.sqrt(var)
        ax1.plot(years, mu_cond_original, label='Estimate')
        ax1.plot(years, y_original, 'bo')
        if years.size > 1 and not np.all(np.isnan(y_original)):
            ax1.errorbar(years, y_original, np.array([r_under, r_above]), linestyle='dotted')
        for k in (1, 2):
            ax1.fill_between(years, ST.transformed_to_original(mu - k * std),
                             ST.transformed_to_original(mu + k * std), color=color_std, alpha=.1)
    elif plot_type == 'speed':
        mu_dot, std_dot_1p, std_dot_1n, std_dot_2p, std_dot_2n = ST.transformed_to_original_speed(mu_cond, mu, var)
        ax2.plot(years, mu_dot)
        ax2.fill_between(years, std_dot_1n, std_dot_1p, color=color_std, alpha=.1)
        ax2.fill_between(years, std_dot_2n, std_dot_2p, color=color_std, alpha=.1)


class Renderer:
    """Keeps the last ``window`` years of the controlled entity's state and draws them."""

    FIELDS = ('Ex', 'var', 'Ex_dot', 'var_dot', 'y', 'R', 'true_c', 'true_s', 'goal', 't')

    def __init__(self, ST, render_mode, goal_scale=1.0, deterministic=False, window=20):
        self.ST = ST
        self.render_mode = render_mode
        self.goal_scale = goal_scale     # goals are displayed as 75 * goal / goal_scale + 25
        self.deterministic = deterministic
        self.window = window
        self._fig = None
        self.reset()

    def reset(self):
        self.history = {name: [] for name in self.FIELDS}

    def record(self, year, goal, ex, var, true, y=np.nan, R=np.nan):
        values = dict(Ex=ex[0], var=var[0, 0], Ex_dot=ex[1], var_dot=var[1, 1], y=y, R=R,
                      true_c=true[0], true_s=true[1], goal=float(goal), t=year)
        for name, value in values.items():
            self.history[name] = (self.history[name] + [value])[-self.window:]

    def render(self):
        if self.render_mode == "human":
            import matplotlib.pyplot as plt
            if self._fig is None or not plt.fignum_exists(self._fig.number):
                self._fig = plt.figure(figsize=(10, 4))
            self._fig.clf()
            self.draw(self._fig)
            plt.show(block=False)
            plt.pause(0.01)
            return None
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(10, 4))
        canvas = FigureCanvasAgg(fig)
        self.draw(fig)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()

    def draw(self, fig):
        ax1, ax2 = fig.subplots(1, 2)
        h = {name: np.array(values) for name, values in self.history.items()}
        if h['t'].size == 0:
            return
        if not self.deterministic:
            plot_state(self.ST, h['Ex'], h['var'], h['y'], h['R'], h['t'], 'condition', ax1, ax2)
            plot_state(self.ST, h['Ex_dot'], h['var_dot'], h['y'], h['R'], h['t'], 'speed', ax1, ax2, mu_cond=h['Ex'])
        true_speed = self.ST.transformed_to_original_speed(h['true_c'], h['true_s'], np.ones(h['true_s'].size))[0]
        ax1.plot(h['t'], self.ST.transformed_to_original(h['true_c']), 'k', label='True')
        ax2.plot(h['t'], true_speed, 'k')
        ax1.legend(loc="lower left")
        ax1.bar(h['t'], 75 * h['goal'] / self.goal_scale + 25)
        ax1.set(xlabel='Time (Year)', ylabel='Deterioration Condition')
        ax1.set_ylim([25, 100])
        ax2.set(xlabel='Time (Year)', ylabel='Deterioration Speed')
        fig.tight_layout()

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None
