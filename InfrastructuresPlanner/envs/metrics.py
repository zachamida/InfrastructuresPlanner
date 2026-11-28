"""Performance metrics reported in ``info``.

* compatibility: share of decisions that are compatible with engineering judgement (e.g. no replacement
  of an element in good condition, no "do nothing" for a structure below the shutdown condition);
* criticality: share of years in which the controlled element is below its critical condition.
"""


class PerformanceMetrics:
    LEVELS = ('element', 'category', 'bridge', 'network')

    def __init__(self, params):
        self.functional_cond = params.functional_cond
        self.shutdown_cond = params.shutdown_cond
        self.critical_state = params.critical_state

    def reset(self):
        self.incompatible = {level: 0 for level in self.LEVELS}
        self.criticality = 0

    def check_action(self, c, cond, speed, action):
        """Element action compatibility, checked before the action is applied."""
        if (cond > 50 and action == 4) or (cond > 80 and action > 2) or (cond < 30 and action < 3) \
                or (speed > -0.1 and action == 1):
            self.incompatible['element'] += 1

    def check_criticality(self, c, cond):
        """Element criticality, checked after the action is applied."""
        if cond < self.critical_state[c][0]:
            self.criticality += 1

    def check_goal(self, level, cond, goal, max_cond):
        """Goal compatibility of a category / bridge / network goal."""
        if (cond > self.functional_cond and goal > 0.9 * (1 - self.functional_cond / max_cond)) or \
                (cond < self.shutdown_cond and goal <= 0):
            self.incompatible[level] += 1

    def info(self, current_year):
        years = max(current_year, 1)
        return {'e_compatibility': 1 - self.incompatible['element'] / years,
                'e_criticality': self.criticality / years,
                'c_compatibility': 1 - self.incompatible['category'] / years,
                'b_compatibility': 1 - self.incompatible['bridge'] / years,
                'n_compatibility': 1 - self.incompatible['network'] / years}
