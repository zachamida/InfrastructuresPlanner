# Changelog

All notable changes to InfraPlanner are documented here. The project follows [semantic versioning](https://semver.org/).

## [4.0.0] - 2026-11-29

Version 4 fixes how a structural category's goal is shared among its elements. The fix changes the simulated
dynamics at the bridge and network levels, so results are **not comparable** with 3.x. Use `v3.2.0` to
reproduce results produced with version 3.

### Breaking changes
- Environment IDs are now `InfraPlanner-v4`, `InfraPlanner-Element-v4`, `InfraPlanner-Category-v4`,
  `InfraPlanner-Bridge-v4` and `InfraPlanner-Network-v4`. The `-v3` IDs belong to the 3.x dynamics. The element
  level is unchanged, since it does not use category goals; its IDs move to `-v4` with the others.

### Fixed
- **Goal of a structural category.** A category goal is a target for the mean condition of its elements: the
  condition at the start of the year plus `goal x 75`. The elements are maintained from the worst to the best
  until the target is reached. The remaining goal was measured from the state after the previous element,
  instead of from the start of the year, so only the improvement of the last maintained element counted.
  One element moves the mean of a large category very little, so these categories never reached their goal,
  and every element was maintained once the category received a goal (805 of 806 elements in one year). The
  remaining goal is now measured from the start of the year, as at the bridge and network levels.

  With the built-in expert at the bridge level (100 years, 2 to 4 seeds), the maintenance rate stays between
  0.05 and 0.07 interventions per element and year from 16 to 806 elements; it was 0.13 with 206 elements.
  The return per element improves on large bridges (206 elements: -6.13 instead of -7.09). Small bridges
  change little (16 elements: 0.059 instead of 0.058 maintenance actions per element and year, mean condition
  73.4 instead of 74.0). Category-level runs on categories of two elements are unchanged, and the pre-trained
  element-level agents are not affected.
- The README images are regenerated with the 4.0.0 dynamics.

## [3.2.0] - 2026-11-29

Bridges with hundreds of elements. The simulated dynamics are unchanged, so the environment IDs stay `-v3`.

### Fixed
- **Layered heatmap of dense layers.** The cells had a fixed gap and outline, so layers with more than about
  100 elements were drawn as thin stripes, or empty: the cells of a 400-element layer had a negative width.
  Gaps and outlines now scale with the width of the cells.

### Added
- **Layered heatmap of bridges with hundreds of elements.** A lane with more elements than fit (65 at the
  default width; `max_cells`) groups its consecutive elements into balanced cells, each showing the worst of
  its elements, and the subtitle gives the number of elements per cell. In the layers whose elements cannot
  all be labelled with their ID, the worst element is outlined and named next to the layer with its condition
  (`mark_worst`), and the layer name gives its number of elements. Bridges whose elements all fit are drawn
  exactly as in 3.1.0.
- The README shows a viaduct with 806 elements (`docs/images/large-bridge-layers.png`, regenerated with
  `python docs/make_large_bridge_figure.py`) and how to write large layouts in code.
- `DeteriorationModel.max_cond_transformed()`, and `DeteriorationModel.category_state(..., variability=False)`.

### Performance
- About 2.5x faster simulation: a bridge with 806 elements takes 71 ms per simulated year instead of 149 ms,
  and one with 206 elements 14 ms instead of 41 ms.
  - The PDF truncation of the speed computes the truncated-normal moments in closed form (erf / erfcx)
    instead of with `scipy.stats.truncnorm`. It is about 300x faster per call and more accurate in the tails:
    against a 60-digit reference, the largest relative error of the variance is 5e-6, against 8e-4 for scipy.
  - Constant matrices are built once, the transformed maximum condition is cached, and the check of an
    element at the lowest condition no longer scans its whole category.

  Results are unchanged up to floating-point rounding. Across the 48 reference trajectories (16
  configurations x 3 seeds), observations, decisions and metrics are identical, rewards differ by at most
  9e-15 and states by at most 3e-13.

## [3.1.0] - 2026-11-28

Adds bridge layers, element IDs and the layered health heatmap. The simulation is unchanged (trajectories are
identical to 3.0.0), so the environment IDs stay `-v3`.

### Added
- **Bridge layers.** Structural categories are treated as the layers of a bridge, by default from the top:
  guardrail, pavement, slabs, beams, front walls and wing walls (`InfraParameters.layer_order`).
- **Element locations and IDs** (`layout.py`, `env.layout`). Each element has a location in its layer: the part
  of the bridge length it covers and a lane, for elements side by side. Its ID encodes the layer and the
  position (`SL-02`: second slab from the start of the bridge). Locations are assigned automatically (equal
  parts of the bridge length) unless given in `InfraParameters.element_layout`, as IDs only or as IDs with
  positions and lanes. The layout is validated: counts, ranges, unique IDs, and no overlap within a lane.
- **Layered health heatmap** (`bridge_layers.py`): a side view of a bridge with one band per layer and one cell
  per element at its location, coloured by condition, with the interventions of the year and a timeline of
  the whole bridge. It can be shown for one year (`plot_bridge_layers`), replayed (`animate_bridge_layers`:
  GIF, HTML player, MP4 with ffmpeg) or watched live while the agent acts
  (`RecordBridgeHealth(live=True, live_every=...)`, about 25 ms per refresh). `save_animations=True` saves
  the replay of each saved bridge at the end of recorded episodes.
- `HealthHistory.condition_at(year, bridge)`, and an `element_id` column in `HealthHistory.to_columns()`.
- The README shows the layered heatmap of a 100-year episode (`docs/images/bridge-layers.gif`, regenerated
  with `python docs/make_readme_gif.py`).

### Changed
- Figures label the elements with their IDs (instead of `E1`, `E2`, ...). Category panels and heatmap rows
  follow the layer order, and elements are ordered along the bridge.
- Saved histories include the layout; histories saved earlier load with the automatic layout.

## [3.0.0] - 2026-11-28

Version 3 fixes the intervention model and the state estimator. These fixes change the simulated dynamics,
so results are **not comparable** with 2.0.0. Use `v2.0.0` to reproduce results produced with version 2.

### Breaking changes
- Environment IDs are now `InfraPlanner-v3`, `InfraPlanner-Element-v3`, `InfraPlanner-Category-v3`,
  `InfraPlanner-Bridge-v3` and `InfraPlanner-Network-v3`. The `-v2` IDs belong to the 2.0.0 dynamics.
- `InterventionModel.sample_true_effect(rng, c, action, alpha)` and `estimated_effect(c, action, alpha)` take
  the effectiveness explicitly, computed by the new `InterventionModel.effectiveness(b, c, e, action)`.
  The `alpha1` and `alpha2` attributes are removed.

### Fixed
- **Effectiveness of repeated maintenance.** The service-life curves were indexed by twice the calendar year
  of the last application instead of the time elapsed since it. Repeating an action a few years later
  therefore still had its full effect: a median effectiveness of 1.00 after a median of 3 years. The index
  now uses the years elapsed since the last application, counting the current year.
- **Effectiveness reused across elements.** The effectiveness factor was not reset when an element received
  an action for the first time. The estimator then used a factor left over from another element (63% of
  first applications under the built-in expert). The same factor now scales the true and the estimated
  effect of each intervention, and a first application has full effect.
- **Covariance of the estimated intervention effect.** The estimator used a row of the first covariance
  matrix as the variances, which included a negative variance. It now uses the covariance matrix of the
  applied action (symmetrised), scaled by the effectiveness.
- **Deterministic mode.** The intervention history was only updated when the state was estimated, so
  effectiveness decay never applied with `deterministic_model=True`. The history is now updated in both
  modes; `deterministic_model` only changes what the agent observes.
- **Speed constraint shared between elements.** After a maintenance action, the lower bound of the speed
  truncation (the element's previous speed) was stored on a constraint object shared by every element and
  never reset. 41% of the filter updates ran under another element's bound, and 3% of the speed variances
  collapsed to near zero. The bound now applies only to the maintained element, in that update.
- Figure titles no longer trigger a matplotlib font warning (semibold is not available in the default font).

With the built-in expert at the bridge level (40 episodes), the share of years in which the true speed lies
inside the estimate's 95% interval rises from 63% to 92%, and from 75% to 86% for the condition.

### Added
- `InfraParameters.service_life_step`: years between two points of the service-life curves (0.5, the value
  assumed since version 1).

## [2.0.0] - 2026-11-28

Version 2 is a breaking release: it moves to the Gymnasium API and fixes simulation bugs, so results are
**not comparable** with v1. Use `v1.0.0` to reproduce results produced with the original environment.

### Breaking changes
- **Gymnasium API** (replaces the unmaintained `gym==0.23.1`):
  - `reset(seed=None, options=None)` returns `(observation, info)`.
  - `step(action)` returns `(observation, reward, terminated, truncated, info)`.
  - Episodes end with `truncated=True` after `total_years`. The environment no longer resets itself silently
    at the horizon. Calling `step()` after truncation raises an error until `reset()` is called.
- **Environment IDs**: `InfraPlanner-v0` is replaced by `InfraPlanner-v2` (element level), plus
  `InfraPlanner-Element-v2`, `InfraPlanner-Category-v2`, `InfraPlanner-Bridge-v2` and `InfraPlanner-Network-v2`.
- **Constructor options**: every option is now a keyword argument of `InfraPlannerEnv(...)` (`discrete_actions`,
  `include_budget`, `deterministic_model`, `selected_cat`, `fixed_start`, `total_years`, `extended_obs`,
  `pretrained_agents`, `render_mode`). In v1 these were hard-coded attributes. `fixed_seed` and `infra_lvl` keep their
  v1 positions.
- **Action space** at the category and bridge levels is `Box(0, 1, (1,))`, the goal as a fraction of the
  75-point condition scale. In v1 it was `Discrete(5)`, which allowed goals of up to 4 (300 condition points).
- **Category-level observation** is 3-dimensional `[condition, speed, variability]`. v1 declared 4 dimensions but
  returned 3.
- **Rendering** uses `render_mode="human" | "rgb_array"` instead of the `plotting` attribute.
- **Seeding** uses the Gymnasium-managed `self.np_random`. The env no longer reseeds NumPy's global random
  generator, and `env.seed` is no longer overwritten by an integer.
- **Pre-trained agents** are opt-in (`pretrained_agents=True`, requires PyTorch) and are stored as weights-only
  `.pt` files in `envs/model/pretrained/`. The original training checkpoints (`*.tar`) are kept, but they are no
  longer used or packaged.
- `infra_planner` remains as an alias of `InfraPlannerEnv` in `InfrastructuresPlanner.envs.infra_planner`.
  `InfrastructuresPlanner.envs.infra_planner` now refers to the module, not the class.
- The `examples/run_expert.py` script replaces `envs/test_env.py`.
- **Code structure**: the 2,300-line `infra_planner.py` is split into modules (`parameters`, `deterioration`,
  `interventions`, `inspections`, `rewards`, `metrics`, `rendering`, `evaluation`). The internal state moved to
  the corresponding models, e.g. `env.deterioration.e_Ex` and `env.interventions.counts` instead of
  `env.e_Ex` and `env.actions_count`. `network.py` is renamed `policy_networks.py`.
- The internal `decision_maker()` method is renamed `expert_action()`, and the decision makers are available
  as `env.experts`.
- Removed unused helpers (`ParamDictionary`, `get_rewards_sparse`, `expert_judge`, `pdf_plot_`,
  `goal_category_to_element`).

### Fixed
- At the category and bridge levels, every intervention was applied to the first structural category (Beams),
  because `elem_action` forced `self.cc = selected_cat`. Each category is now maintained.
- Process noise (`Q`) and critical condition/speed thresholds are taken from the structural category being
  simulated, not always from `selected_cat`.
- The kernel regression that initialises deterioration speeds used the material of `selected_cat` and the initial
  condition of the first element for every element. It now uses each element's own attributes.
- Budget model:
  - the budget vector was an integer array, so budgets and costs were truncated (costs became 0);
  - the transition matrix dropped the previous budget (`budget_{t+1} = cost + income`);
  - at the element level the budget was updated with a cost of 0 before the reward was computed;
  - income, once granted, was added again every following year.
- The category-level variability included the zero-valued padding slots of categories with fewer elements than
  the largest category.
- The element counter was never reset at the category level, so the inspector never changed after the first year.
- Observation bounds with `include_budget=True` did not contain the bridge priority (declared range `[1, 1]`) or
  negative budgets.
- The built-in expert decision makers (`test_env`) crashed at every level. They indexed observation entries that no
  longer exist, and the category agent was called without its `cc` argument. The rules now use
  `[condition, speed, variability]`.
- Pre-trained agents were never loaded when PyTorch was installed (inverted flag), and the environment crashed
  when PyTorch was missing (`filenames_bridge` undefined, unconditional `torch` import).
- Data and model files were loaded relative to the current working directory.
- Networks in which a later bridge had more elements in a category than the first bridge crashed at
  `reset()`, because the inspection buffer was sized from the first bridge.
- The speed-constraint step (PDF truncation) produced negative variances or `inf`/`nan` when the constraint was
  evaluated far in the tail. It now uses numerically stable truncated-normal moments.
- `network.py` modified its input tensor in place and created a new device object on every forward pass.

### Added
- **Network level** (`infra_lvl=3`, `InfraPlanner-Network-v2`). In v1 this level was unfinished and could not
  be selected. The action is a network goal in `Box(0, 1)`. Each year the bridges are visited from the worst to
  the best condition, and each receives a share of the goal proportional to its condition deficit. The
  observation is `[condition, speed, variability between bridges]` followed by `[condition, speed]` of each
  bridge. The reward adds a shutdown penalty per bridge, and the v1 bridge-reward bug (only the last category's
  reward was kept) and penalty-sign bug are fixed.
- **Bridge health visualization** (`visualization.py`). The `RecordBridgeHealth` wrapper records, every year,
  the estimated and true condition, uncertainty, inspections and interventions of every structural element.
  It is off unless the environment is wrapped, can be switched with `enabled`, and records selected
  episodes with `episode_trigger`. `plot_bridge_health` draws one dashboard per bridge (the bridge against
  its categories, interventions per year, one panel per structural category) for the condition or the
  deterioration speed. `plot_network_health` draws a heatmap of every element of every bridge.
  `HealthHistory` can be saved to `.npz`, reloaded, or exported as a table (`to_columns`).
  Large networks are trimmed to the worst structures: the network views cover the 10 worst bridges and each
  bridge shows its 10 worst elements, ranked by mean (or final / minimum) condition over the episode
  (`max_bridges`, `max_elements`, `rank_by`; `HealthHistory.worst_bridges` / `worst_elements`).
- `InspectionModel` keeps the latest inspection of every element (`last_value`, `last_var`, `last_year`).
- `InfraParameters` dataclass holding every model parameter, including the network topology, which can be
  customised through `InfraPlannerEnv(params=...)`.
- `extended_obs=True` (element level): appends condition std, years since the last intervention, and years remaining.
- `test_env()` returns a metrics dictionary and seeds episode `i` with `i` for reproducible evaluations.
- Test suite (`pytest`) covering the Gymnasium API checker, seeding, observation bounds, truncation and regression
  tests for the fixes above.
- `pyproject.toml` packaging with package data, and an optional `torch` extra. Requires matplotlib >= 3.7.

### Performance
- About 2x faster steps. The condition-space transformation is vectorised (the v1 code built two `scipy.interp1d`
  objects per scalar conversion), PDF truncation uses its closed form instead of an SVD and Gram-Schmidt per call,
  process noise uses pre-computed Cholesky factors, and constant tables and decision makers are built once in
  `__init__` instead of on every `reset()`.

## [1.0.0]

Original release of the gym-based environment (labelled `0.0.1` in its `setup.py`), as used in
*Hierarchical reinforcement learning for transportation infrastructure maintenance planning*
(Hamida & Goulet, Reliability Engineering & System Safety, 2023). Tagged `v1.0.0`.
