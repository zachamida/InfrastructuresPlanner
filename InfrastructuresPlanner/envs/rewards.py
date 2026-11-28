"""Reward and budget models.

Rewards are negative costs:

* element: cost of the intervention (relative to the element condition) plus a once-per-year shutdown
  cost for the most expensive action applied, and a penalty when the element is critical, an action is
  repeated too often, or the budget is exhausted;
* structural category / bridge: penalty when the category / bridge reaches the shutdown state.
"""
import numpy as np


class RewardModel:
    def __init__(self, params, include_budget):
        self.include_budget = include_budget
        self.shutdown_cond = params.shutdown_cond
        self.shutdown_speed = params.shutdown_speed
        self.critical_state = params.critical_state
        self.action_costs = np.asarray(params.action_costs)
        self.action_costs_fixed = np.asarray(params.action_costs_fixed)
        self.action_costs_const = np.asarray(params.action_costs_const)

    def reset(self):
        self.shutdown_cost = 1   # the shutdown cost has not been charged yet this year
        self.prev_action = 0     # most expensive action applied so far this year

    def new_year(self):
        self.shutdown_cost = 1

    def element_reward(self, c, action, cond, speed, budget_exhausted, limit_exceeded):
        """Reward of applying ``action`` to an element of category ``c`` with (transformed) state
        ``cond``/``speed``."""
        sc_act = 0
        if self.shutdown_cost:
            if action > 0:
                sc_act = self.action_costs_fixed[c][action] + self.action_costs[c][action]
            self.shutdown_cost = 0
            self.prev_action = action
        elif self.prev_action < action:
            sc_act = -1 + (self.action_costs[c][action] - self.action_costs[c][self.prev_action])
            self.prev_action = action

        if action == 4:
            elem_cost = sc_act
        elif action > 0:
            elem_cost = self.action_costs[c][action] * self.action_costs_const[c] / cond + sc_act
        else:
            elem_cost = 0

        critical_cond, critical_speed = self.critical_state[c]
        budget_penalty = self.include_budget and budget_exhausted and action > 0
        if cond < critical_cond or speed < critical_speed or budget_penalty or limit_exceeded:
            elem_cost = -1 + elem_cost + self.action_costs[c][3]
        return elem_cost

    def shutdown_penalty(self, c, state, replacement=True):
        """Penalty when a structural category / bridge in ``state`` = [condition, speed, ...] reaches the
        shutdown state; the penalty includes the cost of a replacement (action 4) or of action 3."""
        if state[0] <= self.shutdown_cond or state[1] <= self.shutdown_speed:
            return -1 + self.action_costs[c][4 if replacement else 3]
        return 0


class BudgetModel:
    """Available budget x = [budget, cost, income]: budget_{t+1} = budget_t + cost_t + income_t, where the
    income budget * priority is granted in the years the bridge is prioritised for funding."""

    A = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def __init__(self, total_years):
        self.total_years = total_years

    def reset(self, rng, budget):
        self.budget = budget
        self.x = np.array([0.0, 0.0, 0.0])
        self.priority = rng.uniform(0.1, 0.3)                    # bridge priority index
        self.fund_priority = rng.random(self.total_years + 1)    # yearly funding priority draws
        self.x[0] = budget

    @property
    def available(self):
        return self.x[0]

    def update(self, year, cost):
        fund_pr = self.fund_priority[year]
        self.x[2] = self.budget * self.priority if fund_pr < self.priority else 0.0
        self.x[1] = cost
        self.x = self.A @ self.x
