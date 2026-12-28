"""Validation and benchmark metric utilities.

Pandas-dependent validation runners in ``adm1_gym.evaluation.validation`` are imported
lazily so lightweight ``pip install -e .`` installations work without ``.[dev]``.
"""

from __future__ import annotations

from typing import Any

from adm1_gym.evaluation.conservation_addendum import (
    carbon_weights,
    compute_cn_balances,
    nitrogen_weights,
    run_two_endpoint_mass_balance_refinement,
)
from adm1_gym.evaluation.lp_ceiling import solve_flexbiogas_fixed_feed_lp
from adm1_gym.evaluation.metrics import (
    aggregate_benchmark_table,
    decimal_mean,
    decimal_round_half_up,
    es05_lower,
    es95_upper,
    exact_violation_pct_decimal,
    holm_bonferroni,
    is_safe_exact_int,
    summarize_episode_infos,
    two_way_crossed_bootstrap,
)

__all__ = [
    "aggregate_benchmark_table",
    "carbon_weights",
    "compute_cn_balances",
    "decimal_mean",
    "decimal_round_half_up",
    "es05_lower",
    "es95_upper",
    "exact_violation_pct_decimal",
    "holm_bonferroni",
    "is_safe_exact_int",
    "nitrogen_weights",
    "run_full_validation",
    "run_two_endpoint_mass_balance_refinement",
    "solve_flexbiogas_fixed_feed_lp",
    "summarize_episode_infos",
    "two_way_crossed_bootstrap",
    "validate_bsm2_steady_state",
    "validate_dynamic_cod_and_backends",
    "validate_stiff_stress_suite",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "run_full_validation": ("adm1_gym.evaluation.validation", "run_full_validation"),
    "validate_bsm2_steady_state": ("adm1_gym.evaluation.validation", "validate_bsm2_steady_state"),
    "validate_dynamic_cod_and_backends": ("adm1_gym.evaluation.validation", "validate_dynamic_cod_and_backends"),
    "validate_stiff_stress_suite": ("adm1_gym.evaluation.validation", "validate_stiff_stress_suite"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
