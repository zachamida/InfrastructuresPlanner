"""Expert (rule-based) and optional pre-trained decision makers used inside the hierarchy.

Observation layouts expected by the rules (v2):
    element  : [condition, speed, ...]
    category : [condition, speed, variability, ...]
    bridge   : [condition, speed, variability, ...]
When the budget is included, the last entry of the state is the available budget.
"""
import os

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "pretrained")
# Beams | Front Wall | Slabs | Guardrail | Wing Wall | Pavement
ELEMENT_MODEL_FILES = ["beams.pt", "frontwall.pt", "slabs.pt", "guardrail.pt", "wingwall.pt", "pavement.pt"]
BRIDGE_MODEL_FILE = "bridge.pt"


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class decision_maker:
    def __init__(self, int_Ex, include_budget, shutdown_cond, discrete_actions, b_min_functional,
                 pretrained_agents=False):
        self.int_Ex = int_Ex
        self.include_budget = include_budget
        self.shutdown_cond = shutdown_cond
        self.discrete_actions = discrete_actions
        self.bridge_min_functional = b_min_functional
        self.pretrained = bool(pretrained_agents)
        if self.pretrained:
            if not torch_available():
                raise ImportError("pretrained_agents=True requires PyTorch: pip install 'InfrastructuresPlanner[torch]'")
            self._load_agents()

    # ------------------------------------------------------------------ pre-trained agents
    def _load_agents(self):
        import torch
        from InfrastructuresPlanner.envs.policy_networks import policy_net, dueling_policy_net
        self._torch = torch
        self.device = torch.device("cpu")
        self.element_nets = []
        for fname in ELEMENT_MODEL_FILES:
            net = policy_net(action_size=5, input_size=2).to(self.device)
            net.load_state_dict(torch.load(os.path.join(MODEL_DIR, fname), map_location=self.device, weights_only=True))
            net.eval()
            self.element_nets.append(net)
        self.bridge_net = dueling_policy_net(action_size=2, input_size=3).to(self.device)
        self.bridge_net.load_state_dict(torch.load(os.path.join(MODEL_DIR, BRIDGE_MODEL_FILE), map_location=self.device, weights_only=True))
        self.bridge_net.eval()

    def _q_values(self, net, state, n_inputs):
        with self._torch.no_grad():
            return net(np.asarray(state, dtype=np.float32)[:n_inputs]).cpu().numpy()[0]

    def evaluate_agent(self, state, cc):
        return int(np.argmax(self._q_values(self.element_nets[cc], state, 2)))

    def evaluate_agent_Qval(self, state, cc):
        return float(np.max(self._q_values(self.element_nets[cc], state, 2)))

    def evaluate_agent_bridge(self, state):
        return int(np.argmax(self._q_values(self.bridge_net, state, 3)))

    def _budget_exhausted(self, state):
        return self.include_budget and state[-1] < 0

    # ------------------------------------------------------------------ element level
    def agent_element_lvl_discrete(self, state, cc=0):
        if self.pretrained:
            return self.evaluate_agent(state, cc)
        goal = 0 if (state[0] > 60 and state[1] > -1.2) else 1
        return 0 if self._budget_exhausted(state) else goal

    def agent_one_element_lvl(self, state, cc=0):
        """Returns a goal (condition improvement / 75) for one element."""
        if state[0] <= self.shutdown_cond:
            goal = (100 - state[0]) / 75
        elif state[0] < 55:
            goal = self.int_Ex[cc][2][0] / 75
        elif state[0] < 70:
            goal = self.int_Ex[cc][1][0] / 75
        elif self.discrete_actions or state[1] < -1.5:
            goal = self.int_Ex[cc][0][0] / 75
        else:
            goal = 0
        if not self.discrete_actions and self._budget_exhausted(state):
            goal = 0
        return goal

    def agent_element_lvl(self, state, cc=0):
        """Returns an action index in {0,...,4} for one element."""
        if self.pretrained:
            return self.evaluate_agent(state, cc)
        if state[0] <= self.shutdown_cond:
            action = 4
        elif state[0] < 55:
            action = 3
        elif state[0] < 70:
            action = 2
        elif state[1] < -1.5:
            action = 1
        else:
            action = 0
        return 0 if self._budget_exhausted(state) else action

    # ------------------------------------------------------------------ category / bridge level
    def agent_high_lvl_discrete(self, state):
        if self.pretrained:
            return self.evaluate_agent_bridge(state)
        goal = 0 if (state[0] > 60 and state[1] > -1.5 and state[2] < 10) else 1
        return 0 if self._budget_exhausted(state) else goal

    def agent_high_lvl(self, state, cc=0):
        """Category-level goal. state = [condition, speed, variability, ...]."""
        if self.discrete_actions:
            if state[0] <= self.shutdown_cond:
                return (100 - state[0]) / 75
            if state[0] < 55 or state[2] > 15:
                return self.int_Ex[cc][2][0] / 75
            if state[0] < 70 or state[2] > 10:
                return self.int_Ex[cc][1][0] / 75
            return self.int_Ex[cc][0][0] / 75
        return self._continuous_high_goal(state, cc)

    def agent_high_lvl_bridge(self, state):
        """Bridge-level goal. state = [condition, speed, variability, ...]."""
        if self.discrete_actions:
            if state[0] <= self.shutdown_cond:
                return 1
            if state[0] < self.bridge_min_functional[0] or state[2] > self.bridge_min_functional[1]:
                return (self.bridge_min_functional[0] - state[0]) / 75
            return (100 - state[0]) / 75
        return self._continuous_high_goal(state, 0)

    def _continuous_high_goal(self, state, cc):
        if state[0] <= self.shutdown_cond:
            goal = (100 - state[0]) / 75
        elif state[0] < 55 or state[2] > 30:
            goal = self.int_Ex[cc][2][0] / 75
        elif state[0] < 70 or state[2] > 15:
            goal = self.int_Ex[cc][1][0] / 75
        elif state[1] < -1.5:
            goal = self.int_Ex[cc][0][0] / 75
        else:
            goal = 0
        return 0 if self._budget_exhausted(state) else goal

    # ------------------------------------------------------------------ plotting
    def plot_policy(self, cc=5, save_path=None):
        """Plot the action map of the pre-trained element agent for category ``cc``."""
        if not self.pretrained:
            raise RuntimeError("plot_policy requires pretrained_agents=True")
        import matplotlib.pyplot as plt
        x = np.arange(25, 100, 0.1)
        y = np.arange(0, -3, -0.05)
        x_, y_ = np.meshgrid(x, y)
        grid = np.stack([x_.ravel(), y_.ravel()], axis=1).astype(np.float32)
        with self._torch.no_grad():
            action_map = self.element_nets[cc](grid).argmax(dim=1).cpu().numpy().reshape(x_.shape)
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        ax.set_xlabel(r'Condition $\tilde{x}_t$')
        ax.set_ylabel(r'Speed $\tilde{\dot{x}}_t$')
        ax.pcolor(x_, y_, action_map, zorder=1)
        ax.plot([55, 100], [-1.5, -1.5], zorder=2, label='Critical Speed', color='r', linewidth=2)
        ax.plot([55, 55], [-1.5, 0], zorder=3, label='Critical Condition', color='r', linewidth=2)
        ax.set_xlim([25, 100])
        ax.set_ylim([-2.99, 0])
        if save_path:
            fig.savefig(save_path, bbox_inches='tight')
        else:
            plt.show()
        return fig
