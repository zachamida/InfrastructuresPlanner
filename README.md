
<p align="center">
<img src="/InfrastructuresPlanner/envs/etc/infraplanner_logo.png" height="160">

<p align="center">
Open-Source RL Environment for Planning Interventions on Transportation Infrastructure
</p>

InfraPlanner is an open-source Python RL environment that follows the [Gymnasium](https://gymnasium.farama.org/) API. It emulates the visual inspection process and produces probabilistic estimates of the deterioration condition and speed. Decisions can be made at the element level, the structural category level, the bridge level, and the level of a network of bridges.

Paper presentation: [YouTube](https://youtu.be/4jnUAYb9kkI).

## How to cite

*Hierarchical reinforcement learning for transportation infrastructure maintenance planning* <br/>[Hamida, Z.](https://zachamida.github.io) and [Goulet, J.-A.](http://profs.polymtl.ca/jagoulet/Site/Goulet_web_page_MAIN.html)<br/>Reliability Engineering \& System Safety
 [[DOI](https://doi.org/10.1016/j.ress.2023.109214)]

## Versions

| Version | API | Notes |
|---------|-----|-------|
| **2.0.1** (latest release) | Gymnasium | Configurable inspections (`InfraParameters.inspection_interval`, `n_inspectors`, `inspector_error_std`); same dynamics and environment IDs (`InfraPlanner-*-v2`) as 2.0.0. Git tag `v2.0.1`. |
| **2.0.0** | Gymnasium (`reset -> (obs, info)`, `step -> (obs, reward, terminated, truncated, info)`) | Fixes to the simulation, the intervention model, the state estimator and the sharing of goals; network level; bridge health visualization and layered heatmap, including bridges with hundreds of elements; environment IDs `InfraPlanner-*-v2`. Results are not comparable with v1. Git tag `v2.0.0`. |
| **1.0.0** | gym 0.23 | Original environment used in the paper. Git tag `v1.0.0`. |

The `release` branch holds the latest release and `dev` the ongoing development.

To reproduce results obtained with an earlier version, install its tag, e.g. the original environment:

```bash
pip install "git+https://github.com/zachamida/InfrastructuresPlanner.git@v1.0.0"
```

## Prerequisites

- Python >= 3.9
- PyTorch (optional): only needed to use the pre-trained agents (`pretrained_agents=True`).

## Getting Started

Install the latest release:

```bash
pip install "git+https://github.com/zachamida/InfrastructuresPlanner.git@v2.0.1"
```

Or clone the repo and install the package in editable mode:

```bash
git clone https://github.com/zachamida/InfrastructuresPlanner.git
cd InfrastructuresPlanner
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
| `InfraPlanner-Network-v2` | network of bridges (`infra_lvl=3`) |

Extra options can be passed through `gym.make(id, **kwargs)`.

### Options

| Argument | Default | Description |
|----------|---------|-------------|
| `infra_lvl` | `0` | `0` element, `1` structural category, `2` bridge, `3` network of bridges |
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
| `params` | `None` | model parameters (`InfraParameters`), e.g. a custom network topology |

### Spaces

| Level | Observation | Action |
|-------|-------------|--------|
| element | `[condition, speed]` | `Discrete(5)`: 0 do nothing, 1-3 maintenance (increasing intensity), 4 replace |
| category | `[condition, speed, variability]` | `Box(0, 1, (1,))`: target improvement as a fraction of 75 condition points |
| bridge | `[condition, speed, variability]` | `Box(0, 1, (1,))`: target improvement as a fraction of 75 condition points |
| network | `[condition, speed, variability, condition_1, speed_1, ..., condition_B, speed_B]` | `Box(0, 1, (1,))`: target average improvement as a fraction of 75 condition points |

Variability is the spread of the conditions of the sub-structures (elements, categories or bridges). A goal set at
a level is passed down the hierarchy network → bridges → structural categories → elements. Sub-structures are
visited from the worst to the best condition, and each gets a share of the goal until the goal is met.
With `discrete_actions=True` every level uses `Discrete(2)`. Rewards are negative costs: intervention costs, plus penalties
for critical states, repeated interventions and spending with an exhausted budget. Episodes are truncated after
`total_years` years.

### Custom network

The network topology (number of bridges and number of elements per structural category) and all other model
parameters are defined in `InfraParameters`:

```python
from InfrastructuresPlanner.envs import InfraParameters, InfraPlannerEnv

# 3 bridges; columns: Beams, Front Wall, Slabs, Guardrail, Wing Wall, Pavement
params = InfraParameters(network=[[2, 2, 3, 2, 4, 3],
                                  [2, 2, 2, 2, 2, 2],
                                  [1, 1, 1, 1, 1, 1]])
env = InfraPlannerEnv(infra_lvl=3, params=params)
```

### Inspections

Every bridge is inspected in the first year and then every 3 years, each campaign by one inspector drawn from
a pool of 223 synthetic inspectors whose error standard deviations are spread over [1, 6] (on the transformed
condition scale). All three are parameters:

```python
params = InfraParameters(inspection_interval=5)                      # every 5 years
params = InfraParameters(inspection_interval=(2, 6))                 # each bridge draws 2 to 6 years at reset
params = InfraParameters(n_inspectors=50, inspector_error_std=(1, 3))  # fewer, more precise inspectors
```

### Visualizing the health of the bridges

Wrap the environment with `RecordBridgeHealth` to record, every year, the state of every structural element
(estimated and true condition, uncertainty, inspections and interventions). To switch it off, remove the
wrapper (or set `env.enabled = False`). Recording is cheap (~20 µs per year for the default network); only
drawing costs time (~0.5 s per figure), and figures are only drawn on request.

```python
from InfrastructuresPlanner.envs import InfraPlannerEnv, RecordBridgeHealth

env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=3))
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated

env.plot(bridge=0).savefig("bridge-1.png", dpi=150)     # dashboard of one bridge
env.plot(bridge=1, quantity="speed")                    # deterioration speed instead of condition
env.plot_network().savefig("network.png", dpi=150)      # heatmap of every element of every bridge
env.history.save("episode.npz")                         # reload with HealthHistory.load(...)
```

The bridge dashboard shows the bridge against its structural categories, the interventions per year, and one
panel per structural category with each element's estimated condition, its 95% interval, the true
condition, the inspections and the interventions. Only the structures simulated at the chosen level are
shown (one element, one category, one bridge, or every bridge at the network level).

Large networks are trimmed to the worst structures. The network overview (and the dashboards saved at the
end of an episode) cover the **10 worst bridges**, and each bridge shows its **10 worst elements**. Worst
means the lowest mean condition over the episode. Change this with `max_bridges`, `max_elements`
(`None` shows everything) and `rank_by` (`"mean"`, `"final"` or `"min"` condition):

```python
env = RecordBridgeHealth(env, max_bridges=5, max_elements=8, rank_by="min")
env.plot(bridge=3, max_elements=None)          # every element of bridge 4
env.history.worst_bridges()                    # ranking, worst first
```

During training, record and save the figures of only some episodes:

```python
env = RecordBridgeHealth(env, save_dir="figures", episode_trigger=lambda episode: episode % 100 == 0)
```

`python examples/visualize_bridges.py --level 3` saves the figures of an episode run by the built-in expert
(add `--animate` for the layered heatmap GIFs, `--live` to watch it live).

### Bridge layers and element IDs

Each bridge is seen as a stack of layers, one per structural category; from the top: guardrail, pavement,
slabs, beams, front walls and wing walls (change it with `InfraParameters(layer_order=...)`). Every element
has a location in its layer (the part of the bridge length it covers and a lane, for elements side by side)
and an ID that tells where it is: `SL-02` is the second slab from the start of the bridge. By default the
elements of a layer split the bridge length into equal parts; give your own IDs and locations with
`element_layout`:

```python
from InfrastructuresPlanner.envs import InfraParameters, InfraPlannerEnv

params = InfraParameters(network=[[4, 2, 3, 2, 4, 3]], element_layout={
    "Beams": [("BM-G1", 0, 1, 0), ("BM-G2", 0, 1, 1), ("BM-G3", 0, 1, 2), ("BM-G4", 0, 1, 3)],  # id, start, end, lane
    "Front Wall": [("FW-N", 0.0, 0.1), ("FW-S", 0.9, 1.0)],                                     # id, start, end
    "Slabs": ["SL-A", "SL-B", "SL-C"],                                                          # IDs only
})
env = InfraPlannerEnv(infra_lvl=2, params=params)
env.layout.id(0, 0, 1)        # 'BM-G2'
env.layout.find("FW-S")       # (category, element) = (1, 1)
```

The IDs label the elements in every figure, and the **layered health heatmap** shows the condition of every
element of a bridge, layer by layer, as it changes over time:

![Layered health heatmap of a bridge over 100 years: one band per layer, one cell per element, coloured by condition, with the interventions of each year and the condition of the whole bridge below](docs/images/bridge-layers.gif)

*A bridge managed by the built-in expert for 100 years (red: deteriorated, blue: healthy; triangles:
maintenance, stars: replacements). Regenerate it with `python docs/make_readme_gif.py`.*

```python
env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2), live=True)   # live window while the agent acts
# ... run an episode ...
env.plot_layers(bridge=0, year=40)                   # one year
env.animate_layers(bridge=0, save_path="bridge-1.gif")  # replay (.gif, .html; .mp4 needs ffmpeg)
```

The live window needs an interactive matplotlib backend (a desktop session, or `%matplotlib widget` in
Jupyter); it costs about 25 ms per refresh and can be thinned with `live_every`. In a notebook,
`HTML(env.animate_layers(0).to_jshtml())` shows an interactive player.

### Bridges with hundreds of elements

Every level runs with large structures. The simulation time grows linearly with the number of elements:
on a laptop, a bridge with 806 elements takes about 0.07 s per simulated year (7 s for a 100-year episode).
Write large layouts in code, e.g. a viaduct with 100 spans, four girder lines and guardrails on both sides:

```python
spans = 100
layout = {
    "Beams": [(f"BM-S{s + 1:03d}-G{g + 1}", s / spans, (s + 1) / spans, g)          # lane g: girder line g
              for g in range(4) for s in range(spans)],
    "Guardrail": [(f"GR-{side}{s + 1:03d}", s / spans, (s + 1) / spans, lane)
                  for lane, side in enumerate("LR") for s in range(spans)],
}
params = InfraParameters(network=[[400, 2, 100, 200, 4, 100]], element_layout=layout)
```

The figures stay readable. The dashboards and the network heatmap show the 10 worst elements and bridges.
When a lane of the layered heatmap has more elements than fit (65 at the default width, `max_cells`), its
consecutive elements are grouped into cells that each show their worst element. In the layers whose elements
cannot all be labelled, the worst element is outlined and named, with its condition, next to the layer
(`mark_worst`):

![Layered health heatmap of a viaduct with 806 elements: girders in four lanes and guardrails in two, grouped two elements per cell, with the worst element of each layer outlined and named next to the layer](docs/images/large-bridge-layers.png)

*Regenerate it with `python docs/make_large_bridge_figure.py`.*

### Code structure

| Module (`InfrastructuresPlanner/envs/`) | Content |
|--------|---------|
| `infra_planner.py` | `InfraPlannerEnv`: Gymnasium interface, hierarchy of decisions, observations |
| `parameters.py` | `InfraParameters`: network topology, intervention effects, costs and thresholds |
| `deterioration.py` | `DeteriorationModel`: kinematic deterioration model, Kalman filter, aggregation of states |
| `interventions.py` | `InterventionModel`: true and estimated intervention effects, effectiveness decay, action history |
| `inspections.py` | `InspectionModel`: inspectors and inspection data |
| `rewards.py` | `RewardModel` (costs and penalties) and `BudgetModel` |
| `metrics.py` | compatibility and criticality metrics reported in `info` |
| `decision_makers.py`, `policy_networks.py` | rule-based experts and the pre-trained agents |
| `layout.py` | `BridgeLayout`: structural categories as layers, element locations and IDs |
| `visualization.py` | `RecordBridgeHealth` wrapper, `HealthHistory` and the per-bridge / network health plots |
| `bridge_layers.py` | layered health heatmap of a bridge: static, animated or live |
| `rendering.py`, `evaluation.py` | live rendering of the controlled structure and evaluation of the experts |
| `utils.py` | numerical tools (condition-space transformation, Gaussian mixtures, PDF truncation) |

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
