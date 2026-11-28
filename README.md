
<p align="center">
<img src="/InfrastructuresPlanner/envs/etc/infraplanner_logo.png" height="160">

<p align="center">
Open-Source RL Environment for Planning Interventions on Transportation Infrastructure
</p>

InfraPlanner is an open-source Python RL environment that follows the [Gymnasium](https://gymnasium.farama.org/) API. It emulates the visual inspection process and produces probabilistic estimates of the deterioration condition and speed. The deterioration state can be obtained at the element level, the structural category level, and the bridge level.

Paper presentation: [YouTube](https://youtu.be/4jnUAYb9kkI).

## How to cite

*Hierarchical reinforcement learning for transportation infrastructure maintenance planning* <br/>[Hamida, Z.](https://zachamida.github.io) and [Goulet, J.-A.](http://profs.polymtl.ca/jagoulet/Site/Goulet_web_page_MAIN.html)<br/>Reliability Engineering \& System Safety
 [[DOI](https://doi.org/10.1016/j.ress.2023.109214)]

## Versions

| Version | API | Notes |
|---------|-----|-------|
| **2.x** (current) | Gymnasium (`reset -> (obs, info)`, `step -> (obs, reward, terminated, truncated, info)`) | Bug fixes and new options, see [CHANGELOG.md](CHANGELOG.md). Results are not comparable with v1. |
| **1.0.0** | gym 0.23 | Original environment used in the paper. Git tag `v1.0.0`. |

To reproduce results obtained with the original environment, install v1:

```bash
pip install "git+https://github.com/CivML-PolyMtl/InfrastructuresPlanner-gym.git@v1.0.0"
```

## Prerequisites

- Python >= 3.9
- PyTorch (optional): only needed to use the pre-trained agents (`pretrained_agents=True`).

## Getting Started

Clone the repo and install the package:

```bash
git clone https://github.com/CivML-PolyMtl/InfrastructuresPlanner-gym.git
cd InfrastructuresPlanner-gym
pip install -e .            # or: pip install -e ".[torch,test]"
```

Create an environment:

```python
import gymnasium as gym
import InfrastructuresPlanner  # registers the environments

env = gym.make("InfraPlanner-Bridge-v2")
obs, info = env.reset(seed=0)
terminated = truncated = False
while not (terminated or truncated):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Or instantiate the class directly to pass options:

```python
from InfrastructuresPlanner.envs import InfraPlannerEnv

env = InfraPlannerEnv(infra_lvl=0, selected_cat=5, include_budget=True, extended_obs=True)
```

### Environment IDs

| ID | Level |
|----|-------|
| `InfraPlanner-v2`, `InfraPlanner-Element-v2` | element (`infra_lvl=0`) |
| `InfraPlanner-Category-v2` | structural category (`infra_lvl=1`) |
| `InfraPlanner-Bridge-v2` | bridge (`infra_lvl=2`) |

Extra options can be passed through `gym.make(id, **kwargs)`.

### Options

| Argument | Default | Description |
|----------|---------|-------------|
| `infra_lvl` | `0` | `0` element, `1` structural category, `2` bridge |
| `fixed_seed` | `False` | every `reset()` without a seed replays the same episode |
| `discrete_actions` | `False` | binary actions: `0` do nothing, `1` the built-in expert chooses the intervention |
| `include_budget` | `False` | append `[bridge priority, available budget]` to the observation |
| `deterministic_model` | `False` | observe the true state instead of the Kalman filter estimate |
| `selected_cat` | `0` | element-level category: 0 Beams, 1 Front Wall, 2 Slabs, 3 Guardrail, 4 Wing Wall, 5 Pavement |
| `fixed_start` | `False` | deterministic initial deterioration state |
| `total_years` | `100` | episode horizon (years) |
| `extended_obs` | `False` | element level only: append condition std, years since the last intervention, years remaining |
| `pretrained_agents` | `False` | use the pre-trained element agents inside the hierarchy (requires PyTorch) |
| `render_mode` | `None` | `"human"` or `"rgb_array"` |

### Spaces

| Level | Observation | Action |
|-------|-------------|--------|
| element | `[condition, speed]` | `Discrete(5)`: 0 do nothing, 1-3 maintenance (increasing intensity), 4 replace |
| category | `[condition, speed, variability]` | `Box(0, 1, (1,))`: target improvement as a fraction of 75 condition points |
| bridge | `[condition, speed, variability]` | `Box(0, 1, (1,))`: target improvement as a fraction of 75 condition points |

With `discrete_actions=True` every level uses `Discrete(2)`. Rewards are negative costs: intervention costs, plus penalties
for critical states, repeated interventions and spending with an exhausted budget. Episodes are truncated after
`total_years` years.

### Evaluating the built-in expert

```bash
python examples/run_expert.py --level 2 --episodes 10
```

### Running the tests

```bash
pip install -e ".[test]"
pytest
```

## Remarks

The InfraPlanner package was originally developed from the inspection and interventions database of the Transportation Ministry of Quebec (MTQ).

## Contributing

Please read [CONTRIBUTING.md](https://gist.github.com/PurpleBooth/b24679402957c63ec426) for details on the process for submitting pull requests.

## Authors

* **Zachary Hamida** - *Methodology & code development* - [webpage](https://zachamida.github.io)
* **James-A. Goulet** - *Methodology review & development* - [webpage](http://profs.polymtl.ca/jagoulet/Site/Goulet_web_page_MAIN.html)

## Acknowledgments

- The funding for this project is provided by the Transportation Ministry of Quebec Province (MTQ), Canada.
