"""Deterministic, leakage-free disturbance generators for ADM1-Gym scenarios.

Splits:
  - "train": training distribution (unrestricted seed stream)
  - "eval_id": held-out in-distribution test set (fixed seeds 10000..10009)
  - "eval_ood": held-out out-of-distribution stress test set (fixed seeds 20000..20009)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

from adm1_gym.model.params import BSM2_INFLUENT

SplitName = Literal["train", "eval_id", "eval_ood", "eval_ood_v15_final"]


@dataclass(frozen=True)
class SplitSpec:
    """Explicit split registry preventing split_id collisions and hardcoded OOD checks."""

    name: SplitName
    split_id: int
    is_ood: bool


EVAL_ID_SEEDS: tuple[int, ...] = tuple(range(10000, 10010))
EVAL_OOD_SEEDS: tuple[int, ...] = tuple(range(20000, 20010))
EVAL_OOD_V15_FINAL_SEEDS: tuple[int, ...] = tuple(range(21100, 21130))

SPLIT_SPECS: dict[str, SplitSpec] = {
    "train": SplitSpec(name="train", split_id=1, is_ood=False),
    "eval_id": SplitSpec(name="eval_id", split_id=2, is_ood=False),
    "eval_ood": SplitSpec(name="eval_ood", split_id=3, is_ood=True),
    "eval_ood_v15_final": SplitSpec(name="eval_ood_v15_final", split_id=4, is_ood=True),
}

SPLIT_IDS: dict[str, int] = {name: spec.split_id for name, spec in SPLIT_SPECS.items()}

SCENARIO_IDS: dict[str, int] = {
    "OLRShock-v0": 11,
    "FlexBiogas-v0": 22,
    "CoDigestionAmmonia-v0": 33,
    "DelayedVFA-v0": 44,
}


def make_isolated_rng(split: str, scenario: str, seed: int, stream_id: int) -> np.random.Generator:
    """Create a collision-free RNG via SeedSequence isolated by (split, scenario, seed, stream)."""
    scen_norm = scenario.removeprefix("ADM1-")
    if split not in SPLIT_IDS:
        raise ValueError(f"Unknown split {split!r}; expected one of {tuple(SPLIT_IDS)}")
    if scen_norm not in SCENARIO_IDS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {tuple(SCENARIO_IDS)}")
    ss = np.random.SeedSequence([SPLIT_IDS[split], SCENARIO_IDS[scen_norm], abs(int(seed)), int(stream_id)])
    return np.random.default_rng(ss)


@dataclass
class EpisodeDisturbances:
    """Pre-generated deterministic disturbance schedule for one episode (+lookahead)."""

    influent_seq: np.ndarray        # shape (T_total, 26)
    price_seq: np.ndarray           # shape (T_total,) [EUR/kWh]
    stream_a_seq: np.ndarray        # shape (T_total, 26) for CoDigestionAmmonia
    stream_b_seq: np.ndarray        # shape (T_total, 26) for CoDigestionAmmonia
    vfa_delay_steps: np.ndarray     # shape (T_total,) integer delay steps for DelayedVFA
    vfa_sample_mask: np.ndarray     # shape (T_total,) bool mask when lab sample is taken
    noise_scale: float              # multiplier on sensor noise (1.0 ID, 1.5 OOD DelayedVFA)


def _base_codigestion_streams() -> tuple[np.ndarray, np.ndarray]:
    """Return baseline Stream A (N-rich protein/manure) and Stream B (C-rich acidic carb/lipid)."""
    inf_a = BSM2_INFLUENT.copy()
    inf_a[14] = 42.0    # X_pr high protein
    inf_a[10] = 0.13    # S_IN high TAN
    inf_a[24] = 0.070   # S_cat high cations
    inf_a[25] = 0.018
    inf_a[13] = 4.0

    inf_b = BSM2_INFLUENT.copy()
    inf_b[0] = 16.0     # S_su soluble sugars
    inf_b[6] = 3.5      # S_ac pre-acidified acetate
    inf_b[13] = 48.0    # X_ch high carbohydrates
    inf_b[15] = 20.0    # X_li high lipids
    inf_b[14] = 3.0     # low protein
    inf_b[10] = 0.004   # low TAN
    inf_b[24] = 0.012   # low cations
    inf_b[25] = 0.055   # acidic anions
    return inf_a, inf_b


def _ar1_wave(rng: np.random.Generator, length: int, rho: float, sigma: float) -> np.ndarray:
    x = np.zeros(length, dtype=np.float64)
    for k in range(1, length):
        x[k] = rho * x[k - 1] + sigma * rng.standard_normal()
    return x


def generate_disturbances(
    scenario: str,
    n_steps: int,
    dt: float,
    split: SplitName,
    seed: int,
    lookahead: int = 16,
) -> EpisodeDisturbances:
    """Generate deterministic episode disturbance trajectories with strict split separation."""
    scenario = scenario.removeprefix("ADM1-")
    rng = make_isolated_rng(split, scenario, seed, stream_id=1)

    T = n_steps + lookahead
    t_days = np.arange(T, dtype=np.float64) * dt

    influent_seq = np.tile(BSM2_INFLUENT, (T, 1))
    # Default slightly leaner background alkalinity than idealized BSM2 sludge
    influent_seq[:, 24] = 0.032
    influent_seq[:, 25] = 0.028

    price_seq = np.full(T, 0.11, dtype=np.float64)  # flat EUR/kWh for non-Flex scenarios
    base_a, base_b = _base_codigestion_streams()
    stream_a_seq = np.tile(base_a, (T, 1))
    stream_b_seq = np.tile(base_b, (T, 1))
    vfa_delay_steps = np.zeros(T, dtype=np.int64)
    vfa_sample_mask = np.ones(T, dtype=bool)
    noise_scale = 1.0

    if split not in SPLIT_SPECS:
        raise ValueError(f"Unknown split {split!r}; expected one of {tuple(SPLIT_SPECS)}")
    is_ood = SPLIT_SPECS[split].is_ood

    if scenario in ("OLRShock-v0", "DelayedVFA-v0"):
        # Smooth diurnal + weekly background organic fluctuation
        phase_d = rng.uniform(0.0, 2.0 * np.pi)
        phase_w = rng.uniform(0.0, 2.0 * np.pi)
        ar = _ar1_wave(rng, T, rho=0.92, sigma=0.05)
        bg_mult = np.clip(
            1.0 + 0.10 * np.sin(2.0 * np.pi * t_days + phase_d)
            + 0.12 * np.sin(2.0 * np.pi * t_days / 7.0 + phase_w) + ar,
            0.70,
            1.40,
        )
        for idx in (0, 12, 13, 14, 15):
            influent_seq[:, idx] *= bg_mult

        # Stochastic acidic high-strength organic shock pulses
        if not is_ood:
            # 2 shocks separated across 60 days: moderate-to-strong (1.10-1.42x calibrated shock)
            starts = sorted([int(rng.integers(24, 96)), int(rng.integers(128, 196))])
        else:
            # OOD: back-to-back severe double shock + third late surge (1.45-1.78x) + deep alkalinity drop
            s1 = int(rng.integers(28, 60))
            starts = [s1, s1 + int(rng.integers(28, 40)), int(rng.integers(150, 196))]

        for s_start in starts:
            dur = int(rng.integers(20, 36)) if not is_ood else int(rng.integers(24, 40))
            amp = float(rng.uniform(1.10, 1.42)) if not is_ood else float(rng.uniform(1.45, 1.78))
            s_end = min(T, s_start + dur)
            # Trapezoidal smooth-edge pulse (2-step ramp up/down)
            pulse = np.zeros(T, dtype=np.float64)
            for k in range(s_start, s_end):
                ramp_in = min(1.0, (k - s_start + 1) / 3.0)
                ramp_out = min(1.0, (s_end - k) / 3.0)
                pulse[k] = amp * min(ramp_in, ramp_out)

            influent_seq[:, 0] += 18.0 * pulse     # S_su sugars
            influent_seq[:, 6] += 4.2 * pulse      # S_ac pre-acidified VFAs
            influent_seq[:, 13] += 46.0 * pulse    # X_ch carbohydrates
            influent_seq[:, 15] += 18.0 * pulse    # X_li lipids
            # Protein dilutes slightly during carb shock; cations drop, acidic anions rise
            influent_seq[:, 14] = np.maximum(6.0, influent_seq[:, 14] - 9.0 * np.minimum(pulse, 1.2))
            influent_seq[:, 24] = np.maximum(0.010, influent_seq[:, 24] - 0.016 * np.minimum(pulse, 1.3))
            influent_seq[:, 25] += 0.028 * pulse

        if scenario == "DelayedVFA-v0":
            # Lab VFA sampling: every 24-48h (4-8 steps) in train/ID, 48-60h (8-10 steps) in OOD
            vfa_sample_mask[:] = False
            vfa_sample_mask[0] = True
            k = 0
            while k < T:
                interval = int(rng.integers(4, 9)) if not is_ood else int(rng.integers(8, 11))
                delay = int(rng.integers(4, 9)) if not is_ood else int(rng.integers(8, 11))
                vfa_sample_mask[k] = True
                vfa_delay_steps[k] = delay
                k += interval
            if is_ood:
                noise_scale = 1.5

    elif scenario == "FlexBiogas-v0":
        # Realistic European day-ahead electricity price profile [EUR/kWh]
        # True bimodal duck curve at tod in {0, 6, 12, 18}: night 0.065, morning 0.135, midday solar trough 0.072, evening peak 0.195
        phase_w = rng.uniform(0.0, 2.0 * np.pi)
        tod = (t_days % 1.0) * 24.0
        diurnal = (
            0.065
            + 0.070 * np.exp(-0.5 * ((tod - 6.0) / 2.2) ** 2)
            + 0.007 * np.exp(-0.5 * ((tod - 12.0) / 2.5) ** 2)
            + 0.130 * np.exp(-0.5 * ((tod - 18.0) / 2.4) ** 2)
        )
        weekly = 0.018 * np.sin(2.0 * np.pi * t_days / 7.0 + phase_w)
        ar_p = _ar1_wave(rng, T, rho=0.88, sigma=0.018)

        if not is_ood:
            price = diurnal + weekly + ar_p
            for _ in range(3):
                e_start = int(rng.integers(12, max(16, n_steps - 16)))
                e_dur = int(rng.integers(6, 14))
                shift = float(rng.choice([-0.050, 0.085]))
                price[e_start : min(T, e_start + e_dur)] += shift
            price_seq = np.clip(price, 0.01, 0.30)
        else:
            # OOD: extreme volatility, negative/zero midday solar trough, 1.6x evening spikes
            diurnal_ood = (
                0.055
                + 0.085 * np.exp(-0.5 * ((tod - 6.0) / 2.2) ** 2)
                - 0.055 * np.exp(-0.5 * ((tod - 12.0) / 2.2) ** 2)
                + 0.185 * np.exp(-0.5 * ((tod - 18.0) / 2.3) ** 2)
            )
            price = diurnal_ood + 1.5 * weekly + 1.4 * ar_p
            for _ in range(4):
                e_start = int(rng.integers(8, max(12, n_steps - 16)))
                e_dur = int(rng.integers(8, 16))
                shift = float(rng.choice([-0.08, 0.14]))
                price[e_start : min(T, e_start + e_dur)] += shift
            price_seq = np.clip(price, -0.02, 0.42)

        # Mild feedstock variability (tuned so nominal q_ad=170 yields ~2350 Nm3 CH4/d, matching 2x flexible CHP [800, 4800])
        ar_f = _ar1_wave(rng, T, rho=0.94, sigma=0.04)
        feed_mult = np.clip(1.0 + ar_f - (0.18 if is_ood else 0.0) * (t_days > 28.0) * (t_days < 42.0), 0.70, 1.35)
        influent_seq[:, 0] = 3.5 * feed_mult
        influent_seq[:, 13] = 14.0 * feed_mult
        influent_seq[:, 15] = 8.0 * feed_mult
        influent_seq[:, 24] = 0.036
        influent_seq[:, 25] = 0.026

    elif scenario == "CoDigestionAmmonia-v0":
        # Time-varying composition uncertainty on Stream A (N-rich) and Stream B (C-rich)
        ar_a = _ar1_wave(rng, T, rho=0.95, sigma=0.045)
        ar_b = _ar1_wave(rng, T, rho=0.95, sigma=0.045)
        wave_a = 1.0 + 0.15 * np.sin(2.0 * np.pi * t_days / 21.0 + rng.uniform(0, 2 * np.pi)) + ar_a
        wave_b = 1.0 + 0.15 * np.sin(2.0 * np.pi * t_days / 16.0 + rng.uniform(0, 2 * np.pi)) + ar_b
        wave_a = np.clip(wave_a, 0.70, 1.40)
        wave_b = np.clip(wave_b, 0.70, 1.40)

        stream_a_seq[:, 14] *= wave_a   # X_pr
        stream_a_seq[:, 10] *= wave_a   # S_IN
        stream_a_seq[:, 24] *= np.clip(0.5 + 0.5 * wave_a, 0.80, 1.30)

        stream_b_seq[:, 0] *= wave_b    # S_su
        stream_b_seq[:, 6] *= wave_b    # S_ac
        stream_b_seq[:, 13] *= wave_b   # X_ch
        stream_b_seq[:, 15] *= wave_b   # X_li
        stream_b_seq[:, 25] *= np.clip(0.6 + 0.4 * wave_b, 0.80, 1.35)

        if is_ood:
            # OOD: severe 12-day nitrogen surge in Stream A followed by 10-day acidic carb slug in Stream B
            n_start = int(rng.integers(32, 72))
            stream_a_seq[n_start : min(T, n_start + 48), 14] *= 1.55
            stream_a_seq[n_start : min(T, n_start + 48), 10] *= 1.65
            c_start = int(rng.integers(120, 168))
            stream_b_seq[c_start : min(T, c_start + 40), 0] *= 1.55
            stream_b_seq[c_start : min(T, c_start + 40), 13] *= 1.45
            stream_b_seq[c_start : min(T, c_start + 40), 25] *= 1.40

    else:
        raise ValueError(f"Unknown scenario: {scenario!r}")

    return EpisodeDisturbances(
        influent_seq=influent_seq,
        price_seq=price_seq,
        stream_a_seq=stream_a_seq,
        stream_b_seq=stream_b_seq,
        vfa_delay_steps=vfa_delay_steps,
        vfa_sample_mask=vfa_sample_mask,
        noise_scale=noise_scale,
    )
