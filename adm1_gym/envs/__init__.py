"""ADM1-Gym standardized Gymnasium environments and wrappers."""

from adm1_gym.envs.base import BaseADM1Env, CH4_KWH_ELEC_PER_NM3, get_bsm2_steady_state
from adm1_gym.envs.disturbances import (
    EVAL_ID_SEEDS,
    EVAL_OOD_SEEDS,
    EVAL_OOD_V15_FINAL_SEEDS,
    EpisodeDisturbances,
    SPLIT_IDS,
    SPLIT_SPECS,
    SplitName,
    SplitSpec,
    generate_disturbances,
)
from adm1_gym.envs.public_spec import PlantPublicSpec
from adm1_gym.envs.scenarios import (
    CoDigestionAmmoniaEnv,
    DelayedVFAEnv,
    FlexBiogasEnv,
    OLRShockEnv,
)
from adm1_gym.envs.wrappers import (
    FrameStackWrapper,
    PRIVILEGED_INFO_KEYS,
    PUBLIC_CONTROLLER_INFO_ALLOWLIST,
    SafetyShieldWrapper,
    StrictObsOnlyWrapper,
    TRAINING_TELEMETRY_ALLOWLIST,
)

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
    "EVAL_OOD_V15_FINAL_SEEDS",
    "EpisodeDisturbances",
    "FlexBiogasEnv",
    "FrameStackWrapper",
    "OLRShockEnv",
    "PRIVILEGED_INFO_KEYS",
    "PUBLIC_CONTROLLER_INFO_ALLOWLIST",
    "PlantPublicSpec",
    "SCENARIO_REGISTRY",
    "SPLIT_IDS",
    "SPLIT_SPECS",
    "SafetyShieldWrapper",
    "SplitName",
    "SplitSpec",
    "StrictObsOnlyWrapper",
    "TRAINING_TELEMETRY_ALLOWLIST",
    "generate_disturbances",
    "get_bsm2_steady_state",
]
