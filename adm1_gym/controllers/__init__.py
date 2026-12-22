"""Benchmark controllers: PI, realistic MPC, NMPC-Oracle, SB3 RL, and Safe-RL.

Core classical controllers (PI, MPC, NMPC-Oracle) have zero PyTorch/SB3 dependency;
RL/Safe-RL helpers are lazily imported so base `pip install -e .` installs remain lightweight.
"""

from __future__ import annotations

from typing import Any
from adm1_gym.controllers.mpc import NMPCOracleController, RealisticMPCController
from adm1_gym.controllers.pi import BaseController, PIController

__all__ = [
    "BaseController",
    "NMPCOracleController",
    "PIController",
    "PPOLagConfig",
    "PPOLagrangianController",
    "RealisticMPCController",
    "build_classical_controller",
    "evaluate_controller",
    "evaluate_privileged_controller",
    "load_sb3_eval_controller",
    "save_sb3_checkpoint",
    "train_rl_controller",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PPOLagConfig": ("adm1_gym.controllers.safe_rl", "PPOLagConfig"),
    "PPOLagrangianController": ("adm1_gym.controllers.safe_rl", "PPOLagrangianController"),
    "build_classical_controller": ("adm1_gym.controllers.rl_train", "build_classical_controller"),
    "evaluate_controller": ("adm1_gym.controllers.rl_train", "evaluate_controller"),
    "evaluate_privileged_controller": ("adm1_gym.controllers.rl_train", "evaluate_privileged_controller"),
    "load_sb3_eval_controller": ("adm1_gym.controllers.rl_train", "load_sb3_eval_controller"),
    "save_sb3_checkpoint": ("adm1_gym.controllers.rl_train", "save_sb3_checkpoint"),
    "train_rl_controller": ("adm1_gym.controllers.rl_train", "train_rl_controller"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        import importlib
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
