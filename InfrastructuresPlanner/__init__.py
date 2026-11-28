"""InfraPlanner: RL environment for planning interventions on transportation infrastructure."""
from gymnasium.envs.registration import register

__version__ = "3.1.0.dev0"

_ENTRY_POINT = "InfrastructuresPlanner.envs:InfraPlannerEnv"

# Default (element level) and one ID per analysis level. Extra kwargs can be passed to gymnasium.make.
register(id="InfraPlanner-v3", entry_point=_ENTRY_POINT, kwargs={"infra_lvl": 0})
register(id="InfraPlanner-Element-v3", entry_point=_ENTRY_POINT, kwargs={"infra_lvl": 0})
register(id="InfraPlanner-Category-v3", entry_point=_ENTRY_POINT, kwargs={"infra_lvl": 1})
register(id="InfraPlanner-Bridge-v3", entry_point=_ENTRY_POINT, kwargs={"infra_lvl": 2})
register(id="InfraPlanner-Network-v3", entry_point=_ENTRY_POINT, kwargs={"infra_lvl": 3})
