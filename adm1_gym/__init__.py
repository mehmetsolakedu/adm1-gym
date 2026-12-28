"""ADM1-Gym: Open-source Gymnasium benchmark for IWA ADM1 anaerobic digestion control."""

from gymnasium.envs.registration import register, registry

from adm1_gym.envs import (
    BaseADM1Env,
    CoDigestionAmmoniaEnv,
    DelayedVFAEnv,
    EVAL_ID_SEEDS,
    EVAL_OOD_SEEDS,
    EVAL_OOD_V15_FINAL_SEEDS,
    FlexBiogasEnv,
    FrameStackWrapper,
    OLRShockEnv,
    PlantPublicSpec,
    SCENARIO_REGISTRY,
    SPLIT_SPECS,
    SafetyShieldWrapper,
    SplitSpec,
    StrictObsOnlyWrapper,
)
from adm1_gym.model import ADM1Params, ADM1Solver, default_component_atol

__version__ = "0.3.0"


def register_envs() -> None:
    """Register all 4 ADM1-Gym benchmark environments from SCENARIO_REGISTRY."""
    for env_id, cls in SCENARIO_REGISTRY.items():
        if env_id not in registry:
            register(id=env_id, entry_point=f"{cls.__module__}:{cls.__name__}")


register_envs()

__all__ = [
    "ADM1Params",
    "ADM1Solver",
    "BaseADM1Env",
    "CoDigestionAmmoniaEnv",
    "DelayedVFAEnv",
    "EVAL_ID_SEEDS",
    "EVAL_OOD_SEEDS",
    "EVAL_OOD_V15_FINAL_SEEDS",
    "FlexBiogasEnv",
    "FrameStackWrapper",
    "OLRShockEnv",
    "PlantPublicSpec",
    "SCENARIO_REGISTRY",
    "SPLIT_SPECS",
    "SafetyShieldWrapper",
    "SplitSpec",
    "StrictObsOnlyWrapper",
    "__version__",
    "default_component_atol",
    "register_envs",
]
