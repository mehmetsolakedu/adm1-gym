"""Immutable public plant specification for strict API-level controller isolation.

Realistic controllers (PI, realistic MPC, RL/Safe-RL policies) receive ONLY
`(obs, PlantPublicSpec)` and NEVER receive a Gymnasium `Env` or `info` dict.
All vector fields are stored as immutable Python `tuple[float, ...]` instances so
mutable NumPy buffer aliasing or `setflags(write=True)` tampering is impossible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from adm1_gym.envs.base import BaseADM1Env


@dataclass(frozen=True)
class PlantPublicSpec:
    """Immutable public plant metadata and physical actuator limits."""

    scenario_name: str
    dt: float
    n_steps: int
    u_low: tuple[float, ...]
    u_high: tuple[float, ...]
    u_init: tuple[float, ...]
    u_max_ramp: tuple[float, ...]
    obs_names: tuple[str, ...]
    action_names: tuple[str, ...]
    v_liq: float
    k_a_in: float
    gas_store_cap_nm3: float
    ch4_kwh_elec_per_nm3: float

    @classmethod
    def from_env(cls, env: BaseADM1Env) -> PlantPublicSpec:
        """Construct a fresh, immutable public specification from an ADM1 environment."""
        from adm1_gym.envs.base import CH4_KWH_ELEC_PER_NM3

        base = env.unwrapped
        return cls(
            scenario_name=str(base.scenario_name),
            dt=float(base.dt),
            n_steps=int(base.n_steps),
            u_low=tuple(float(x) for x in base.u_low),
            u_high=tuple(float(x) for x in base.u_high),
            u_init=tuple(float(x) for x in base.u_init),
            u_max_ramp=tuple(float(x) for x in base.u_max_ramp),
            obs_names=tuple(str(x) for x in base.obs_names),
            action_names=tuple(str(x) for x in base.action_names),
            v_liq=float(base.params.V_liq),
            k_a_in=float(base.params.K_a_IN),
            gas_store_cap_nm3=float(getattr(base, "GAS_STORE_CAP_NM3", 2400.0)),
            ch4_kwh_elec_per_nm3=float(CH4_KWH_ELEC_PER_NM3),
        )

    def u_low_array(self) -> np.ndarray:
        return np.array(self.u_low, dtype=np.float64)

    def u_high_array(self) -> np.ndarray:
        return np.array(self.u_high, dtype=np.float64)

    def u_init_array(self) -> np.ndarray:
        return np.array(self.u_init, dtype=np.float64)

    def u_max_ramp_array(self) -> np.ndarray:
        return np.array(self.u_max_ramp, dtype=np.float64)

    def action_to_physical(self, action: np.ndarray) -> np.ndarray:
        """Map normalized action in [-1, 1]^m to fresh physical actuator array."""
        u_lo = self.u_low_array()
        u_hi = self.u_high_array()
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return (u_lo + 0.5 * (a + 1.0) * (u_hi - u_lo)).copy()

    def physical_to_action(self, u: np.ndarray) -> np.ndarray:
        """Map physical actuator array to fresh normalized float32 action in [-1, 1]^m."""
        u_lo = self.u_low_array()
        u_hi = self.u_high_array()
        u_arr = np.asarray(u, dtype=np.float64)
        a = 2.0 * (u_arr - u_lo) / np.maximum(u_hi - u_lo, 1.0e-12) - 1.0
        return np.clip(a, -1.0, 1.0).astype(np.float32).copy()
