"""Unified training and evaluation harness for SB3 RL, Safe-RL, Memory RL, PI, MPC, and NMPC-Oracle.

v0.2.0 (v1.5) invariants:
  1. Realistic evaluation (`evaluate_controller`) passes ONLY `(obs, PlantPublicSpec)` to
     controllers and rejects privileged controllers with `TypeError`.
  2. Privileged finite-horizon NMPC reference evaluation runs strictly through
     `evaluate_privileged_controller`.
  3. Training environments wrap `StrictObsOnlyWrapper(..., allowlist=TRAINING_TELEMETRY_ALLOWLIST)`
     so privileged plant keys (`oracle_state`, `pH`, `vfa_tot`, `s_nh3`, `methane_nm3_d`,
     `biogas_nm3_d`) are stripped while preserving `cost`, `raw_reward`, and `net_profit_eur`.
  4. Post-update milestone checkpointing saves complete evaluation artifacts
     (`policy + VecNormalize` for SB3, with optional `save_replay_buffer=True` for
     off-policy training resumption; `policy + RunningObsNorm + ret_scaler + optimizers +
     PID + RNG` for PPO-Lag, resuming cleanly at episode boundaries).
  5. `RecurrentPPO` (`sb3_contrib`) explicitly tracks `lstm_states` and `episode_starts`
     and resets them at every episode boundary.
"""

from __future__ import annotations

import copy
from pathlib import Path
import time
from typing import Any, Literal
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import adm1_gym  # noqa: F401
from adm1_gym.envs import (
    FrameStackWrapper,
    PlantPublicSpec,
    SafetyShieldWrapper,
    StrictObsOnlyWrapper,
    TRAINING_TELEMETRY_ALLOWLIST,
)
from adm1_gym.evaluation.metrics import summarize_episode_infos
from adm1_gym.controllers.pi import BaseController, PIController
from adm1_gym.controllers.mpc import NMPCOracleController, RealisticMPCController
from adm1_gym.controllers.safe_rl import PPOLagConfig, PPOLagrangianController


class _LearningCurveCallback(BaseCallback):
    """Logs identical unnormalized episode return, profit, and violation rate along env steps."""

    def __init__(self, log_every_steps: int = 2400) -> None:
        super().__init__()
        self.log_every = int(log_every_steps)
        self._ep_ret = 0.0
        self._ep_profit = 0.0
        self._ep_viol = 0
        self._ep_len = 0
        self._recent_rets: list[float] = []
        self._recent_profits: list[float] = []
        self._recent_viols: list[float] = []
        self.history: list[dict[str, float]] = []
        self._last_logged_step: int = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [False])
        if infos:
            info = infos[0]
            self._ep_viol += int(bool(info.get("constraint_violation", False)))
            self._ep_ret += float(info.get("raw_reward", 0.0))
            self._ep_profit += float(info.get("net_profit_eur", 0.0))
            self._ep_len += 1
            if bool(dones[0]):
                self._recent_rets.append(self._ep_ret)
                self._recent_profits.append(self._ep_profit)
                self._recent_viols.append(100.0 * self._ep_viol / max(self._ep_len, 1))
                self._ep_ret = 0.0
                self._ep_profit = 0.0
                self._ep_viol = 0
                self._ep_len = 0
        if self.num_timesteps >= self._last_logged_step + self.log_every:
            self._last_logged_step = int(self.num_timesteps)
            self.history.append(
                {
                    "env_steps": float(self.num_timesteps),
                    "mean_ep_return": float(np.mean(self._recent_rets[-10:])) if self._recent_rets else 0.0,
                    "mean_ep_profit_eur": float(np.mean(self._recent_profits[-10:])) if self._recent_profits else 0.0,
                    "mean_viol_rate_pct": float(np.mean(self._recent_viols[-10:])) if self._recent_viols else 0.0,
                }
            )
        return True


def _freeze_vecnorm_snapshot(vec_norm: VecNormalize) -> VecNormalize:
    """Create an independent frozen copy of VecNormalize statistics for deterministic eval."""
    snap = copy.deepcopy(vec_norm)
    snap.training = False
    snap.norm_reward = False
    return snap


class _SB3PolicyAdapter(BaseController):
    """Wraps a trained SB3 model + frozen VecNormalize stats as a BaseController."""

    is_privileged = False

    def __init__(self, name: str, model: Any, vec_norm: VecNormalize) -> None:
        self.name = name
        self.model = model
        self.vec_norm = vec_norm

    def act(self, obs: np.ndarray, spec: PlantPublicSpec | None = None) -> np.ndarray:
        if spec is not None and not isinstance(spec, PlantPublicSpec):
            raise TypeError(
                f"{self.name} accepts PlantPublicSpec or None (got {type(spec).__name__}); "
                "passing Env instances is forbidden."
            )
        obs_n = self.vec_norm.normalize_obs(np.asarray(obs, dtype=np.float32))
        action, _ = self.model.predict(obs_n, deterministic=True)
        return np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)


class _RecurrentSB3PolicyAdapter(BaseController):
    """Wraps a trained sb3-contrib RecurrentPPO model + frozen VecNormalize with explicit LSTM state."""

    is_privileged = False

    def __init__(self, name: str, model: Any, vec_norm: VecNormalize) -> None:
        self.name = name
        self.model = model
        self.vec_norm = vec_norm
        self._lstm_states: Any = None
        self._episode_start: np.ndarray = np.ones((1,), dtype=bool)

    def reset(self) -> None:
        self._lstm_states = None
        self._episode_start = np.ones((1,), dtype=bool)

    def act(self, obs: np.ndarray, spec: PlantPublicSpec | None = None) -> np.ndarray:
        if spec is not None and not isinstance(spec, PlantPublicSpec):
            raise TypeError(
                f"{self.name} accepts PlantPublicSpec or None (got {type(spec).__name__}); "
                "passing Env instances is forbidden."
            )
        obs_n = self.vec_norm.normalize_obs(np.asarray(obs, dtype=np.float32))
        action, self._lstm_states = self.model.predict(
            obs_n[None, :],
            state=self._lstm_states,
            episode_start=self._episode_start,
            deterministic=True,
        )
        self._episode_start = np.zeros((1,), dtype=bool)
        return np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)


def save_sb3_checkpoint(
    model: Any,
    vec_norm: VecNormalize,
    ckpt_dir: str | Path,
    prefix: str,
    save_replay_buffer: bool = False,
) -> dict[str, str]:
    """Save SB3 policy + optimizer (model.zip), VecNormalize stats, and optional replay buffer."""
    root = Path(ckpt_dir)
    root.mkdir(parents=True, exist_ok=True)
    model_path = root / f"{prefix}_model.zip"
    vecnorm_path = root / f"{prefix}_vecnorm.pkl"
    model.save(str(model_path))
    vec_norm.save(str(vecnorm_path))
    out = {"model_path": str(model_path), "vecnorm_path": str(vecnorm_path)}
    if save_replay_buffer and hasattr(model, "save_replay_buffer"):
        rb_path = root / f"{prefix}_replay_buffer.pkl"
        model.save_replay_buffer(str(rb_path))
        out["replay_buffer_path"] = str(rb_path)
    return out


def load_sb3_eval_controller(
    algo: str,
    env_id: str,
    model_path: str | Path,
    vecnorm_path: str | Path,
    frame_stack: int = 1,
    name: str | None = None,
) -> BaseController:
    """Restore an SB3 / RecurrentPPO evaluation controller with frozen VecNormalize stats."""
    use_shield = algo == "SAC-Shield"
    base_algo = "SAC" if use_shield else algo

    def _make_dummy() -> gym.Env:
        e: gym.Env = gym.make(env_id, split="train").unwrapped
        if use_shield:
            e = SafetyShieldWrapper(e)
        e = StrictObsOnlyWrapper(e, allowlist=TRAINING_TELEMETRY_ALLOWLIST)
        if frame_stack > 1:
            e = FrameStackWrapper(e, k=frame_stack)
        return e

    dummy_vec = DummyVecEnv([_make_dummy])
    vec_norm = VecNormalize.load(str(vecnorm_path), dummy_vec)
    vec_norm.training = False
    vec_norm.norm_reward = False

    if base_algo == "PPO":
        model = PPO.load(str(model_path), env=vec_norm, device="cpu")
        return _SB3PolicyAdapter(name=name or algo, model=model, vec_norm=vec_norm)
    if base_algo == "SAC":
        model = SAC.load(str(model_path), env=vec_norm, device="cpu")
        return _SB3PolicyAdapter(name=name or algo, model=model, vec_norm=vec_norm)
    if base_algo == "TD3":
        model = TD3.load(str(model_path), env=vec_norm, device="cpu")
        return _SB3PolicyAdapter(name=name or algo, model=model, vec_norm=vec_norm)
    if base_algo == "RecurrentPPO":
        from sb3_contrib import RecurrentPPO

        # Avoid PyTorch oneDNN/mkldnn LSTM primitive crash on ARM64 CPU in no_grad/eval mode
        torch.backends.mkldnn.enabled = False
        model = RecurrentPPO.load(str(model_path), env=vec_norm, device="cpu")
        return _RecurrentSB3PolicyAdapter(name=name or algo, model=model, vec_norm=vec_norm)
    raise ValueError(f"Unsupported SB3 algorithm for restore: {algo!r}")


def train_rl_controller(
    env_id: str,
    algo: str,
    seed: int,
    total_timesteps: int = 48_000,
    frame_stack: int = 1,
    fix_trunc_cost: bool = False,
    checkpoint_steps: tuple[int, ...] = (),
    checkpoint_dir: str | Path | None = None,
    checkpoint_prefix: str | None = None,
    save_replay_buffer: bool = False,
) -> tuple[BaseController, dict[str, Any], list[dict[str, float]]]:
    """Train PPO, SAC, TD3, PPO-Lag, PPO-Lag-FixCost, SAC-Shield, or RecurrentPPO on `train` split.

    When `checkpoint_steps` is non-empty (e.g. `(48_000,)` during a `~200k` run), training
    executes in exact milestone segments (`reset_num_timesteps=False` after the first segment)
    so every checkpoint is saved AFTER completing full rollout / gradient updates at that step.
    """
    prefix = checkpoint_prefix or f"{env_id.removeprefix('ADM1-')}_{algo}_fs{frame_stack}_s{seed}"

    if algo in ("PPO-Lag", "PPO-Lag-FixCost"):
        use_fix = bool(fix_trunc_cost or algo == "PPO-Lag-FixCost")
        raw_env: gym.Env = gym.make(env_id, split="train", reward_safety_weight=0.0).unwrapped
        env: gym.Env = StrictObsOnlyWrapper(raw_env, allowlist=TRAINING_TELEMETRY_ALLOWLIST)
        if frame_stack > 1:
            env = FrameStackWrapper(env, k=frame_stack)
        obs_dim = int(env.observation_space.shape[0])
        cfg = PPOLagConfig(total_timesteps=int(total_timesteps), fix_trunc_cost=use_fix)
        ctrl = PPOLagrangianController(
            obs_dim=obs_dim,
            act_dim=2,
            cfg=cfg,
            seed=seed,
            name="PPO-Lag-FixCost" if use_fix else "PPO-Lag",
        )
        stats = ctrl.train(
            env,
            checkpoint_steps=checkpoint_steps,
            checkpoint_dir=checkpoint_dir,
            checkpoint_prefix=prefix,
        )
        return ctrl, stats, ctrl.train_history

    use_shield = algo == "SAC-Shield"
    base_algo = "SAC" if use_shield else algo

    def _make_train_env() -> gym.Env:
        e: gym.Env = gym.make(env_id, split="train").unwrapped
        if use_shield:
            e = SafetyShieldWrapper(e)
        e = StrictObsOnlyWrapper(e, allowlist=TRAINING_TELEMETRY_ALLOWLIST)
        if frame_stack > 1:
            e = FrameStackWrapper(e, k=frame_stack)
        return e

    vec_env = DummyVecEnv([_make_train_env])
    norm_reward = base_algo in ("PPO", "RecurrentPPO")
    vec_norm = VecNormalize(vec_env, norm_obs=True, norm_reward=norm_reward, clip_obs=10.0)

    policy_kwargs: dict[str, Any] = dict(net_arch=[128, 128])
    is_recurrent = False
    is_off_policy = False

    if base_algo == "PPO":
        model: Any = PPO(
            "MlpPolicy",
            vec_norm,
            learning_rate=3e-4,
            n_steps=960,
            batch_size=120,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device="cpu",
            verbose=0,
        )
    elif base_algo == "RecurrentPPO":
        from sb3_contrib import RecurrentPPO

        torch.backends.mkldnn.enabled = False
        is_recurrent = True
        model = RecurrentPPO(
            "MlpLstmPolicy",
            vec_norm,
            learning_rate=3e-4,
            n_steps=960,
            batch_size=120,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1, net_arch=dict(pi=[64], vf=[64])),
            seed=seed,
            device="cpu",
            verbose=0,
        )
    elif base_algo == "SAC":
        is_off_policy = True
        model = SAC(
            "MlpPolicy",
            vec_norm,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=1200,
            batch_size=128,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            policy_kwargs=policy_kwargs,
            seed=seed,
            device="cpu",
            verbose=0,
        )
    elif base_algo == "TD3":
        is_off_policy = True
        action_noise = NormalActionNoise(mean=np.zeros(2), sigma=0.15 * np.ones(2))
        model = TD3(
            "MlpPolicy",
            vec_norm,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=1200,
            batch_size=128,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            action_noise=action_noise,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device="cpu",
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported RL algorithm: {algo!r}")

    cb = _LearningCurveCallback(log_every_steps=max(2400, int(total_timesteps) // 20))
    milestones = sorted({int(s) for s in checkpoint_steps if 0 < int(s) < int(total_timesteps)})
    targets = milestones + [int(total_timesteps)]

    saved_checkpoints: dict[int, dict[str, str]] = {}
    t0 = time.perf_counter()
    prev_target = 0
    for seg_idx, target in enumerate(targets):
        seg_steps = target - prev_target
        if seg_steps <= 0:
            continue
        model.learn(
            total_timesteps=seg_steps,
            callback=cb,
            progress_bar=False,
            reset_num_timesteps=(seg_idx == 0),
        )
        prev_target = int(model.num_timesteps)
        if target in milestones and checkpoint_dir is not None:
            paths = save_sb3_checkpoint(
                model=model,
                vec_norm=vec_norm,
                ckpt_dir=checkpoint_dir,
                prefix=f"{prefix}_step{target}",
                save_replay_buffer=(save_replay_buffer and is_off_policy),
            )
            paths["actual_steps"] = str(int(model.num_timesteps))
            saved_checkpoints[target] = paths
    wall_s = time.perf_counter() - t0

    vec_norm.training = False
    vec_norm.norm_reward = False
    if is_recurrent:
        adapter: BaseController = _RecurrentSB3PolicyAdapter(name=algo, model=model, vec_norm=vec_norm)
    else:
        adapter = _SB3PolicyAdapter(name=algo, model=model, vec_norm=vec_norm)

    stats = {
        "train_wall_time_s": float(wall_s),
        "train_env_steps": float(model.num_timesteps),
        "checkpoints": saved_checkpoints,
    }
    return adapter, stats, cb.history


def _evaluate_loop(
    env_id: str,
    controller: BaseController,
    split: str,
    seeds: tuple[int, ...],
    privileged: bool,
    use_shield: bool = False,
    frame_stack: int = 1,
    record_first_trajectory: bool = False,
    label_override: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []
    ctrl_label = label_override or controller.name

    for ep_i, ep_seed in enumerate(seeds):
        raw_env = gym.make(env_id, split=split).unwrapped
        spec = raw_env.public_spec()
        env: gym.Env = SafetyShieldWrapper(raw_env) if use_shield else raw_env
        if frame_stack > 1:
            env = FrameStackWrapper(env, k=frame_stack)
        obs, _ = env.reset(seed=ep_seed)
        controller.reset()

        infos: list[dict[str, Any]] = []
        tot_rew = 0.0
        t0 = time.perf_counter()
        inference_s = 0.0
        term = False
        trunc = False
        step_k = 0
        while not (term or trunc):
            t_act0 = time.perf_counter()
            if privileged:
                action = controller.act_privileged(obs, raw_env)  # type: ignore[attr-defined]
            else:
                action = controller.act(obs, spec)
            inference_s += time.perf_counter() - t_act0
            obs, rew, term, trunc, info = env.step(action)
            tot_rew += float(rew)
            infos.append(info)
            if record_first_trajectory and ep_i == 0:
                traj_rows.append(
                    {
                        "scenario": env_id.removeprefix("ADM1-"),
                        "split": split,
                        "controller": ctrl_label,
                        "step": step_k,
                        "day": (step_k + 1) * raw_env.dt,
                        "pH": float(info["pH"]),
                        "vfa_tot": float(info["vfa_tot"]),
                        "s_nh3": float(info["s_nh3"]),
                        "methane_nm3_d": float(info["methane_nm3_d"]),
                        "net_profit_eur": float(info["net_profit_eur"]),
                        "gas_soc": float(info.get("gas_soc", np.nan)),
                        "price_eur_kwh": float(info.get("price_eur_kwh", 0.11)),
                        "u0": float(info["u_exec"][0]),
                        "u1": float(info["u_exec"][1]),
                        "constraint_violation": int(bool(info["constraint_violation"])),
                        "shield_intervened": int(bool(info.get("shield_intervened", False))),
                    }
                )
            step_k += 1

        wall_s = time.perf_counter() - t0
        ep_metrics = summarize_episode_infos(
            infos=infos,
            total_reward=tot_rew,
            wall_time_s=wall_s,
            inference_time_s=inference_s,
            terminated=term,
            truncated=trunc,
            n_steps=raw_env.n_steps,
            dt=raw_env.dt,
        )
        ep_metrics["episode_seed"] = int(ep_seed)
        ep_metrics["scenario"] = env_id.removeprefix("ADM1-")
        ep_metrics["split"] = split
        ep_metrics["controller"] = ctrl_label
        rows.append(ep_metrics)

    return rows, traj_rows


def evaluate_controller(
    env_id: str,
    controller: BaseController,
    split: str,
    seeds: tuple[int, ...],
    use_shield: bool = False,
    frame_stack: int = 1,
    record_first_trajectory: bool = False,
    label_override: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a realistic controller passing ONLY `(obs, PlantPublicSpec)` (rejects privileged)."""
    if getattr(controller, "is_privileged", False):
        raise TypeError(
            f"Controller {controller.name!r} is privileged; use evaluate_privileged_controller() instead."
        )
    return _evaluate_loop(
        env_id=env_id,
        controller=controller,
        split=split,
        seeds=seeds,
        privileged=False,
        use_shield=use_shield,
        frame_stack=frame_stack,
        record_first_trajectory=record_first_trajectory,
        label_override=label_override,
    )


def evaluate_privileged_controller(
    env_id: str,
    controller: BaseController,
    split: str,
    seeds: tuple[int, ...],
    record_first_trajectory: bool = False,
    label_override: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a privileged finite-horizon reference controller (e.g., NMPC-Oracle)."""
    if not getattr(controller, "is_privileged", False):
        raise TypeError(
            f"Controller {controller.name!r} is not privileged; use evaluate_controller() instead."
        )
    return _evaluate_loop(
        env_id=env_id,
        controller=controller,
        split=split,
        seeds=seeds,
        privileged=True,
        use_shield=False,
        frame_stack=1,
        record_first_trajectory=record_first_trajectory,
        label_override=label_override,
    )


def build_classical_controller(
    env_id: str,
    name: str,
    horizon: int | None = None,
    optimizer: Literal["block_coord", "lbfgsb"] = "block_coord",
    fix_terminal_horizon: bool = True,
    use_yield_adaptation: bool = True,
) -> BaseController:
    scenario = env_id.removeprefix("ADM1-")
    if name == "PI":
        return PIController(scenario=scenario)
    if name == "MPC":
        return RealisticMPCController(
            scenario=scenario,
            horizon=6 if horizon is None else int(horizon),
            use_yield_adaptation=use_yield_adaptation,
        )
    if name == "MPC-v1":
        ctrl = RealisticMPCController(
            scenario=scenario,
            horizon=6 if horizon is None else int(horizon),
            use_yield_adaptation=False,
        )
        ctrl.name = "MPC-v1"
        return ctrl
    if name == "NMPC-Oracle":
        return NMPCOracleController(
            scenario=scenario,
            horizon=4 if horizon is None else int(horizon),
            optimizer=optimizer,
            fix_terminal_horizon=fix_terminal_horizon,
        )
    raise ValueError(f"Unknown classical controller: {name!r}")
