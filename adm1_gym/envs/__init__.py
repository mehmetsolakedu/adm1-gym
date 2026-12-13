"""ADM1-Gym standardized Gymnasium environments and wrappers."""

from adm1_gym.envs.base import BaseADM1Env, CH4_KWH_ELEC_PER_NM3, get_bsm2_steady_state
from adm1_gym.envs.disturbances import (
    EVAL_ID_SEEDS,
    EVAL_OOD_SEEDS,
    EpisodeDisturbances,
    SplitName,
    generate_disturbances,
)
from adm1_gym.envs.scenarios import (
    CoDigestionAmmoniaEnv,
    DelayedVFAEnv,
    FlexBiogasEnv,
    OLRShockEnv,
)
from adm1_gym.envs.wrappers import SafetyShieldWrapper

SCENARIO_REGISTRY: dict[str, type[BaseADM1Env]] = {
    "ADM1-OLRShock-v0": OLRShockEnv,
    "ADM1-FlexBiogas-v0": FlexBiogasEnv,
    "ADM1-CoDigestionAmmonia-v0": CoDigestionAmmoniaEnv,
    "ADM1-DelayedVFA-v0": DelayedVFAEnv,
}

__all__ = [
    "BaseADM1Env",
    "CH4_KWH_ELEC_PER_NM3",
    "CoDigestionAmmoniaEnv",
    "DelayedVFAEnv",
    "EVAL_ID_SEEDS",
    "EVAL_OOD_SEEDS",
    "EpisodeDisturbances",
    "FlexBiogasEnv",
    "OLRShockEnv",
    "SCENARIO_REGISTRY",
    "SafetyShieldWrapper",
    "SplitName",
    "generate_disturbances",
    "get_bsm2_steady_state",
]
