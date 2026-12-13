"""Unified training and evaluation harness for SB3 RL, Safe-RL, PI, MPC, and NMPC-Oracle."""

from __future__ import annotations

import time
from typing import Any
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import adm1_gym  # noqa: F401
from adm1_gym.envs import SafetyShieldWrapper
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
        if self.num_timesteps % self.log_every == 0:
            self.history.append(
                {
                    "env_steps": float(self.num_timesteps),
                    "mean_ep_return": float(np.mean(self._recent_rets[-10:])) if self._recent_rets else 0.0,
                    "mean_ep_profit_eur": float(np.mean(self._recent_profits[-10:])) if self._recent_profits else 0.0,
                    "mean_viol_rate_pct": float(np.mean(self._recent_viols[-10:])) if self._recent_viols else 0.0,
                }
            )
        return True


class _SB3PolicyAdapter(BaseController):
    """Wraps a trained SB3 model + frozen VecNormalize stats as a BaseController."""

    def __init__(self, name: str, model: Any, vec_norm: VecNormalize) -> None:
        self.name = name
        self.model = model
        self.vec_norm = vec_norm

    def act(self, obs: np.ndarray, env: Any = None) -> np.ndarray:
        obs_n = self.vec_norm.normalize_obs(np.asarray(obs, dtype=np.float32))
        action, _ = self.model.predict(obs_n, deterministic=True)
        return np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)


def train_rl_controller(
    env_id: str,
    algo: str,
    seed: int,
    total_timesteps: int = 48_000,
) -> tuple[BaseController, dict[str, float], list[dict[str, float]]]:
    """Train PPO, SAC, TD3, PPO-Lag, or SAC-Shield strictly on the `train` split."""
    if algo == "PPO-Lag":
        # Canonical CMDP: pure economic objective (reward_safety_weight=0.0) + explicit Lagrangian constraint
        env = gym.make(env_id, split="train", reward_safety_weight=0.0).unwrapped
        obs_dim = int(env.observation_space.shape[0])
        cfg = PPOLagConfig(total_timesteps=total_timesteps)
        ctrl = PPOLagrangianController(obs_dim=obs_dim, act_dim=2, cfg=cfg, seed=seed)
        stats = ctrl.train(env)
        return ctrl, stats, ctrl.train_history

    use_shield = algo == "SAC-Shield"
    base_algo = "SAC" if use_shield else algo

    def _make_train_env() -> gym.Env:
        e = gym.make(env_id, split="train").unwrapped
        if use_shield:
            e = SafetyShieldWrapper(e)
        return e

    vec_env = DummyVecEnv([_make_train_env])
    norm_reward = base_algo == "PPO"
    vec_norm = VecNormalize(vec_env, norm_obs=True, norm_reward=norm_reward, clip_obs=10.0)

    policy_kwargs = dict(net_arch=[128, 128])
    if base_algo == "PPO":
        model = PPO(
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
    elif base_algo == "SAC":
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

    cb = _LearningCurveCallback(log_every_steps=max(2400, total_timesteps // 20))
    t0 = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    wall_s = time.perf_counter() - t0

    # Freeze normalization stats permanently before evaluation
    vec_norm.training = False
    vec_norm.norm_reward = False
    adapter = _SB3PolicyAdapter(name=algo, model=model, vec_norm=vec_norm)
    stats = {
        "train_wall_time_s": float(wall_s),
        "train_env_steps": float(total_timesteps),
    }
    return adapter, stats, cb.history


def evaluate_controller(
    env_id: str,
    controller: BaseController,
    split: str,
    seeds: tuple[int, ...],
    use_shield: bool = False,
    record_first_trajectory: bool = False,
    label_override: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a fixed controller deterministically over a list of fixed episode seeds."""
    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []
    ctrl_label = label_override or controller.name

    for ep_i, ep_seed in enumerate(seeds):
        raw_env = gym.make(env_id, split=split).unwrapped
        env: gym.Env = SafetyShieldWrapper(raw_env) if use_shield else raw_env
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
            action = controller.act(obs, raw_env)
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


def build_classical_controller(env_id: str, name: str) -> BaseController:
    scenario = env_id.removeprefix("ADM1-")
    if name == "PI":
        return PIController(scenario=scenario)
    if name == "MPC":
        return RealisticMPCController(scenario=scenario)
    if name == "NMPC-Oracle":
        return NMPCOracleController(scenario=scenario)
    raise ValueError(f"Unknown classical controller: {name!r}")
