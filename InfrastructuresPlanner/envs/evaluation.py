"""Evaluation of the built-in expert decision makers."""
import os

import numpy as np

from InfrastructuresPlanner.envs.rendering import plot_state

COMPATIBILITY_KEY = {'element': 'e_compatibility', 'category': 'c_compatibility',
                     'bridge': 'b_compatibility', 'network': 'n_compatibility'}


def evaluate_expert(env, episodes_num, plot=True, save_dir='.', discount=0.97, reward_scale=20):
    """Run the expert decision maker of ``env`` for ``episodes_num`` episodes (episode ``i`` is seeded with
    ``i``) and return the discounted cost and performance metrics. Optionally saves a summary figure."""
    years = np.arange(0, env.total_years - 1)
    n_years = years.size
    total_reward_vec = np.zeros(episodes_num)
    compat_vec = np.zeros(episodes_num)
    crit_vec = np.zeros(episodes_num)
    cond_mean, cond_std, speed_mean, speed_std = [], [], [], []
    q_vals = []
    state_action, state_noaction = [], []
    interval_vec = np.zeros(n_years)
    level = env.level
    det = env.deterioration
    for ep in range(episodes_num):
        state, _ = env.reset(seed=ep)
        mu_vec = np.zeros([3, n_years])
        var_vec = np.zeros([3, 3, n_years])
        mu_true = np.zeros([3, n_years])
        obs, R = np.full(n_years, np.nan), np.full(n_years, np.nan)
        reward_vec = np.zeros(n_years)
        act_vec = np.zeros(n_years)
        cond_vec, speed_vec = np.zeros(n_years), np.zeros(n_years)
        goal_years = []
        episode_reward = 0.0
        info = {}
        for k in range(n_years):
            prev_state = state.copy()
            goal = env.expert_action(state)
            if k == 0 and env.pretrained_agents and level == 'element' and not env.discrete_actions:
                q_vals.append(env.experts.evaluate_agent_Qval(state, env.cc))
            state, reward, _, truncated, info = env.step(goal)
            episode_reward += (reward / reward_scale) * discount ** k
            reward_vec[k] = episode_reward
            act_vec[k] = goal
            if goal > 0:
                goal_years.append(k)
                state_action.append(prev_state[0])
            else:
                state_noaction.append(prev_state[0])
            cond_vec[k], speed_vec[k] = state[0], state[1]
            if episodes_num == 1:
                mu_vec[:, k], var_vec[:, :, k], mu_true[:, k] = det.level_state(
                    level, env.deterministic_model, env.cb, env.cc, env.ci)
                if level == 'element':
                    y, r = env.inspections.observation(env.cc, env.ci)
                    if not np.isnan(y):
                        obs[k], R[k] = y, r
        total_reward_vec[ep] = episode_reward
        compat_vec[ep] = info[COMPATIBILITY_KEY[level]]
        crit_vec[ep] = info['e_criticality']
        cond_mean.append(np.mean(cond_vec)); cond_std.append(np.std(cond_vec))
        speed_mean.append(np.mean(speed_vec)); speed_std.append(np.std(speed_vec))
        intervals = np.diff(np.insert(np.array(goal_years, dtype=int), 0, 0)).astype(int)
        np.add.at(interval_vec, intervals[intervals < n_years], 1)

    results = {'mean_cost': float(np.mean(total_reward_vec)), 'std_cost': float(np.std(total_reward_vec)),
               'compatibility': float(np.mean(compat_vec)), 'criticality': float(np.mean(crit_vec)),
               'condition': (float(np.mean(cond_mean)), float(np.mean(cond_std))),
               'speed': (float(np.mean(speed_mean)), float(np.mean(speed_std)))}
    if q_vals:
        results['q_estimate'] = (float(np.mean(q_vals)), float(np.std(q_vals)))
    msg = (f"> Avg. cost: {results['mean_cost']:.3f}, Std. cost: {results['std_cost']:.3f}, "
           f"Avg. compatibility: {100 * results['compatibility']:.1f}%")
    if level == 'element':
        msg += f", Avg. criticality: {100 * results['criticality']:.1f}%"
    print(msg)

    if plot:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(15, 14))
        if episodes_num == 1:
            ax1, ax2, ax3, ax4 = fig.subplots(4, 1)
            plot_state(det.ST, mu_vec[0], var_vec[0, 0], obs, R, years, 'condition', ax1, ax2)
            plot_state(det.ST, mu_vec[1], var_vec[1, 1], obs, R, years, 'speed', ax1, ax2, mu_cond=mu_vec[0])
            if not env.deterministic_model:
                ax1.plot(years, det.ST.transformed_to_original(mu_true[0]), 'k', label='True')
            ax1.set(ylabel='Condition')
            ax1.legend(loc='lower left')
            ax2.set(ylabel='Speed')
            ax3.plot(years, reward_vec)
            ax3.set(xlabel='Time (Year)', ylabel='Cumulative Cost')
            ax4.bar(years, act_vec)
            ax4.set(xlabel='Time (Year)', ylabel='Goals')
            path = os.path.join(save_dir, 'test_policy_single.png')
        else:
            ax1, ax2, ax3 = fig.subplots(3, 1)
            ax1.hist(state_action, density=True)
            ax1.set(xlabel='Condition with action', ylabel='Probability')
            ax2.hist(state_noaction, density=True)
            ax2.set(xlabel='Condition without action', ylabel='Probability')
            ax3.bar(years, interval_vec)
            ax3.set(xlabel='Interval between interventions (years)', ylabel='Count')
            path = os.path.join(save_dir, 'test_policy_multi.png')
        fig.tight_layout()
        fig.savefig(path)
        results['figure'] = path
    return results
