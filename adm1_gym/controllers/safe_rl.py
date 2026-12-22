"""Primal-Dual PID-Lagrangian Constrained PPO (PPO-Lag) for Safe-RL benchmarking.

Implements canonical CMDP policy optimization (Ray et al., 2019; Stooke et al., 2020):
  - Optimizes pure economic objective (env reward_safety_weight = 0.0, zero double-penalization)
    subject to explicit binary constraint violation rate budget d = 0.015 (1.5%).
  - Separate Gaussian actor, reward critic V_R(s), and cost critic V_C(s) with decoupled
    optimizers & gradient clipping.
  - Exact time-limit truncation bootstrapping on both V_R and V_C (matching SB3 PPO).
  - `v0.2.0` (`M06` ablation): `fix_trunc_cost=True` decouples the PID dual violation rate
    counter (pure binary step cost before truncation bootstrap) from the GAE cost critic
    bootstrap, while `fix_trunc_cost=False` preserves exact `v1` parity.
  - `v0.2.0` full algorithm-specific checkpointing: clearly separates lightweight evaluation
    checkpoints (`save_eval_checkpoint` / `load_eval_checkpoint`) from full resume checkpoints
    (`save_resume_checkpoint` / `load_resume_checkpoint`, saving `RunningObsNorm`,
    `_RunningReturnScale`, actor/critic optimizers, PID integral/prev-viol state, and RNGs).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from adm1_gym.controllers.pi import BaseController
from adm1_gym.envs.public_spec import PlantPublicSpec


class RunningObsNorm:
    """Welford running mean/variance normalizer for observations (frozen during eval)."""

    def __init__(self, dim: int, clip: float = 10.0) -> None:
        self.dim = int(dim)
        self.clip = float(clip)
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.var = np.ones(self.dim, dtype=np.float64)
        self.count = 1.0e-4

    def update(self, x: np.ndarray) -> None:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        batch_mean = np.mean(x_arr, axis=0)
        batch_var = np.var(x_arr, axis=0)
        batch_count = float(x_arr.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = M2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1.0e-8)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "clip": self.clip,
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.dim = int(state["dim"])
        self.clip = float(state["clip"])
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.var = np.asarray(state["var"], dtype=np.float64).copy()
        self.count = float(state["count"])


class _RunningReturnScale:
    """Running discounted-return standard deviation scaler (matches SB3 VecNormalize)."""

    def __init__(self, gamma: float = 0.99) -> None:
        self.gamma = float(gamma)
        self.ret = 0.0
        self.mean = 0.0
        self.var = 1.0
        self.count = 1.0e-4

    def scale(self, r: float, done: bool) -> float:
        self.ret = self.ret * self.gamma + r
        delta = self.ret - self.mean
        self.count += 1.0
        self.mean += delta / self.count
        self.var += delta * (self.ret - self.mean)
        if done:
            self.ret = 0.0
        std = float(np.sqrt(max(self.var / max(self.count, 1.0), 1.0e-4)))
        return float(np.clip(r / std, -10.0, 10.0))

    def state_dict(self) -> dict[str, float]:
        return {
            "gamma": float(self.gamma),
            "ret": float(self.ret),
            "mean": float(self.mean),
            "var": float(self.var),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.gamma = float(state["gamma"])
        self.ret = float(state["ret"])
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = float(state["count"])


class _LagActorCritic(nn.Module):
    """MLP [128, 128] Gaussian actor (linear mean matching SB3 PPO) + reward & cost critics."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.4))
        self.v_reward = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.v_cost = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=np.sqrt(2.0))
                nn.init.constant_(mod.bias, 0.0)
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.v_reward[-1].weight, gain=1.0)
        nn.init.orthogonal_(self.v_cost[-1].weight, gain=1.0)

    def dist(self, obs_t: torch.Tensor) -> Normal:
        mean = self.actor_net(obs_t)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5))
        return Normal(mean, std)

    def forward(self, obs_t: torch.Tensor) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        return self.dist(obs_t), self.v_reward(obs_t).squeeze(-1), self.v_cost(obs_t).squeeze(-1)


@dataclass
class PPOLagConfig:
    total_timesteps: int = 48_000
    rollout_steps: int = 960        # 4 episodes per update -> 50 outer policy updates at 48k
    epochs: int = 10
    minibatch_size: int = 120
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    actor_lr: float = 3.0e-4
    critic_lr: float = 1.0e-3
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    cost_limit: float = 0.015       # 1.5% step violation rate budget
    lam_init: float = 0.5
    kp_lam: float = 4.0             # PID-Lagrangian proportional gain
    ki_lam: float = 1.5             # PID-Lagrangian integral gain
    kd_lam: float = 1.0             # PID-Lagrangian derivative gain
    lam_max: float = 15.0
    fix_trunc_cost: bool = False    # v0.2.0 ablation: decouple binary PID counter from GAE cost bootstrap


class PPOLagrangianController(BaseController):
    """Primal-dual PID-Lagrangian PPO Safe-RL controller (CPU-deterministic)."""

    name = "PPO-Lag"
    is_privileged = False

    def __init__(
        self,
        obs_dim: int,
        act_dim: int = 2,
        cfg: PPOLagConfig | None = None,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.cfg = cfg or PPOLagConfig()
        self.seed = int(seed)
        if name is not None:
            self.name = name
        elif self.cfg.fix_trunc_cost:
            self.name = "PPO-Lag-FixCost"
        self.obs_norm = RunningObsNorm(self.obs_dim)
        self.lam: float = float(self.cfg.lam_init)
        self.device = torch.device("cpu")
        self.net = _LagActorCritic(self.obs_dim, self.act_dim).to(self.device)
        self.train_history: list[dict[str, float]] = []
        self._last_resume_state: dict[str, Any] | None = None

    def save_eval_checkpoint(self, path: str | Path, total_steps: int = 0) -> Path:
        """Save lightweight deterministic evaluation checkpoint (weights + frozen obs_norm)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint_type": "ppo_lag_eval",
            "name": self.name,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "seed": self.seed,
            "total_steps": int(total_steps),
            "lam": float(self.lam),
            "cfg": asdict(self.cfg),
            "net_state_dict": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
            "obs_norm": self.obs_norm.state_dict(),
        }
        torch.save(payload, p)
        return p

    @classmethod
    def load_eval_checkpoint(cls, path: str | Path) -> PPOLagrangianController:
        """Load lightweight deterministic evaluation checkpoint."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("checkpoint_type") not in ("ppo_lag_eval", "ppo_lag_resume"):
            raise ValueError(f"Unexpected checkpoint type: {payload.get('checkpoint_type')!r}")
        cfg = PPOLagConfig(**payload["cfg"])
        ctrl = cls(
            obs_dim=int(payload["obs_dim"]),
            act_dim=int(payload["act_dim"]),
            cfg=cfg,
            seed=int(payload["seed"]),
            name=str(payload["name"]),
        )
        ctrl.net.load_state_dict(payload["net_state_dict"])
        ctrl.obs_norm.load_state_dict(payload["obs_norm"])
        ctrl.lam = float(payload["lam"])
        return ctrl

    def save_resume_checkpoint(self, path: str | Path, state: dict[str, Any] | None = None) -> Path:
        """Save full training resume checkpoint (weights, obs_norm, ret_scaler, both optimizers, PID, RNG)."""
        payload = state if state is not None else self._last_resume_state
        if payload is None:
            raise RuntimeError("No resume state available; call train() first or pass explicit state.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)
        return p

    @classmethod
    def load_resume_checkpoint(cls, path: str | Path) -> tuple[PPOLagrangianController, dict[str, Any]]:
        """Load full training resume checkpoint and return `(controller, resume_state)`."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("checkpoint_type") != "ppo_lag_resume":
            raise ValueError(f"Expected 'ppo_lag_resume', got {payload.get('checkpoint_type')!r}")
        ctrl = cls.load_eval_checkpoint(path)
        ctrl.train_history = list(payload.get("train_history", []))
        ctrl._last_resume_state = payload
        return ctrl, payload

    def _gae(
        self,
        vals: np.ndarray,
        rews: np.ndarray,
        ep_ends: np.ndarray,
        last_val: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(rews)
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in range(n - 1, -1, -1):
            next_nonend = 1.0 - ep_ends[t]
            next_val = last_val if t == n - 1 else vals[t + 1]
            delta = rews[t] + self.cfg.gamma * next_val * next_nonend - vals[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * next_nonend * last_gae
            adv[t] = last_gae
        ret = adv + vals
        return adv, ret

    def train(
        self,
        env: gym.Env,
        checkpoint_steps: tuple[int, ...] = (),
        checkpoint_dir: str | Path | None = None,
        checkpoint_prefix: str = "ppo_lag",
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Train PPO-Lag on `env` (canonical CMDP: reward_safety_weight=0.0).

        Checkpoints requested via `checkpoint_steps` are saved strictly AFTER the full
        rollout policy/critic/dual optimization update finishes (`total_steps >= milestone`).
        """
        actor_params = list(self.net.actor_net.parameters()) + [self.net.log_std]
        critic_params = list(self.net.v_reward.parameters()) + list(self.net.v_cost.parameters())

        if resume_from is not None:
            payload = torch.load(Path(resume_from), map_location="cpu", weights_only=False)
            if payload.get("checkpoint_type") != "ppo_lag_resume":
                raise ValueError(f"Expected 'ppo_lag_resume', got {payload.get('checkpoint_type')!r}")
            self.net = _LagActorCritic(self.obs_dim, self.act_dim).to(self.device)
            self.net.load_state_dict(payload["net_state_dict"])
            self.obs_norm = RunningObsNorm(self.obs_dim)
            self.obs_norm.load_state_dict(payload["obs_norm"])
            ret_scaler = _RunningReturnScale(gamma=self.cfg.gamma)
            ret_scaler.load_state_dict(payload["ret_scaler"])
            actor_params = list(self.net.actor_net.parameters()) + [self.net.log_std]
            critic_params = list(self.net.v_reward.parameters()) + list(self.net.v_cost.parameters())
            actor_opt = torch.optim.Adam(actor_params, lr=self.cfg.actor_lr, eps=1e-5)
            critic_opt = torch.optim.Adam(critic_params, lr=self.cfg.critic_lr, eps=1e-5)
            actor_opt.load_state_dict(payload["actor_opt_state_dict"])
            critic_opt.load_state_dict(payload["critic_opt_state_dict"])
            self.lam = float(payload["lam"])
            lam_int = float(payload["lam_int"])
            prev_viol = float(payload["prev_viol"])
            ep_seed_counter = int(payload["ep_seed_counter"])
            total_steps = int(payload["total_steps"])
            self.train_history = list(payload.get("train_history", []))
            recent_rets = list(payload.get("recent_rets", []))
            recent_profits = list(payload.get("recent_profits", []))
            recent_viols = list(payload.get("recent_viols", []))
            rng = np.random.default_rng(self.seed)
            rng.bit_generator.state = payload["rng_bitgen_state"]
            torch.set_rng_state(payload["torch_rng_state"])
            np.random.set_state(payload["np_rng_state"])
            obs, _ = env.reset(seed=ep_seed_counter)
        else:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            rng = np.random.default_rng(self.seed)

            self.net = _LagActorCritic(self.obs_dim, self.act_dim).to(self.device)
            self.obs_norm = RunningObsNorm(self.obs_dim)
            ret_scaler = _RunningReturnScale(gamma=self.cfg.gamma)
            self.lam = float(self.cfg.lam_init)
            lam_int = float(self.cfg.lam_init)
            prev_viol = 0.0

            actor_params = list(self.net.actor_net.parameters()) + [self.net.log_std]
            critic_params = list(self.net.v_reward.parameters()) + list(self.net.v_cost.parameters())
            actor_opt = torch.optim.Adam(actor_params, lr=self.cfg.actor_lr, eps=1e-5)
            critic_opt = torch.optim.Adam(critic_params, lr=self.cfg.critic_lr, eps=1e-5)

            ep_seed_counter = int(self.seed * 100_000 + 1)
            obs, _ = env.reset(seed=ep_seed_counter)
            self.obs_norm.update(obs)
            total_steps = 0
            self.train_history = []
            recent_rets = []
            recent_profits = []
            recent_viols = []

        t0 = time.perf_counter()
        ep_profit_eur = 0.0
        ep_std_ret = 0.0
        ep_viol = 0
        ep_len = 0
        log_every = max(2400, self.cfg.total_timesteps // 20)
        next_log = ((total_steps // log_every) + 1) * log_every

        T = self.cfg.rollout_steps
        rem_steps = max(0, self.cfg.total_timesteps - total_steps)
        n_updates = max(1, rem_steps // T) if rem_steps > 0 else 0

        pending_ckpts = sorted(int(s) for s in checkpoint_steps if int(s) > total_steps)
        saved_checkpoints: dict[int, dict[str, str]] = {}
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None

        total_raw_binary_viols = 0
        total_pid_counted_viols = 0

        for _ in range(n_updates):
            obs_buf = np.zeros((T, self.obs_dim), dtype=np.float32)
            act_buf = np.zeros((T, self.act_dim), dtype=np.float32)
            logp_buf = np.zeros(T, dtype=np.float32)
            rew_buf = np.zeros(T, dtype=np.float32)
            cost_buf = np.zeros(T, dtype=np.float32)
            raw_cost_buf = np.zeros(T, dtype=np.float32)
            end_buf = np.zeros(T, dtype=np.float32)
            vr_buf = np.zeros(T, dtype=np.float32)
            vc_buf = np.zeros(T, dtype=np.float32)

            for t in range(T):
                obs_n = self.obs_norm.normalize(obs)
                obs_buf[t] = obs_n
                with torch.no_grad():
                    obs_t = torch.from_numpy(obs_n).unsqueeze(0)
                    dist, vr, vc = self.net(obs_t)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t).sum(dim=-1)

                act_np = act_t.squeeze(0).numpy()
                act_clip = np.clip(act_np, -1.0, 1.0).astype(np.float32)
                act_buf[t] = act_np
                logp_buf[t] = float(logp_t.item())
                vr_buf[t] = float(vr.item())
                vc_buf[t] = float(vc.item())

                next_obs, rew, term, trunc, info = env.step(act_clip)
                done = bool(term or trunc)
                c_raw = float(info.get("cost", 0.0))
                c_step = c_raw
                r_scaled = ret_scaler.scale(float(rew), done)

                if trunc and not term:
                    with torch.no_grad():
                        next_n = self.obs_norm.normalize(next_obs)
                        _, next_vr, next_vc = self.net(torch.from_numpy(next_n).unsqueeze(0))
                        r_scaled += self.cfg.gamma * float(next_vr.item())
                        c_step += self.cfg.gamma * float(next_vc.item())

                rew_buf[t] = r_scaled
                cost_buf[t] = c_step
                raw_cost_buf[t] = c_raw
                end_buf[t] = 1.0 if done else 0.0

                ep_profit_eur += float(info.get("net_profit_eur", 0.0))
                ep_std_ret += float(info.get("raw_reward", rew))
                ep_viol += int(bool(info.get("constraint_violation", False)))
                ep_len += 1
                total_steps += 1

                if done:
                    recent_rets.append(ep_std_ret)
                    recent_profits.append(ep_profit_eur)
                    recent_viols.append(100.0 * ep_viol / max(ep_len, 1))
                    ep_profit_eur = 0.0
                    ep_std_ret = 0.0
                    ep_viol = 0
                    ep_len = 0
                    ep_seed_counter += 1
                    obs, _ = env.reset(seed=ep_seed_counter)
                else:
                    obs = next_obs
                self.obs_norm.update(obs)

                if total_steps >= next_log:
                    self.train_history.append(
                        {
                            "env_steps": float(total_steps),
                            "mean_ep_return": float(np.mean(recent_rets[-10:])) if recent_rets else 0.0,
                            "mean_ep_profit_eur": float(np.mean(recent_profits[-10:])) if recent_profits else 0.0,
                            "mean_viol_rate_pct": float(np.mean(recent_viols[-10:])) if recent_viols else 0.0,
                            "lambda": float(self.lam),
                        }
                    )
                    next_log += log_every

            with torch.no_grad():
                obs_last_t = torch.from_numpy(self.obs_norm.normalize(obs)).unsqueeze(0)
                _, last_vr, last_vc = self.net(obs_last_t)
                last_vr_f = float(last_vr.item())
                last_vc_f = float(last_vc.item())

            adv_r, ret_r = self._gae(vr_buf, rew_buf, end_buf, last_vr_f)
            adv_c, ret_c = self._gae(vc_buf, cost_buf, end_buf, last_vc_f)

            adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1.0e-8)
            adv_c = (adv_c - adv_c.mean()) / max(float(adv_c.std()), 0.25)

            # PID-Lagrangian dual update: decouple pure binary cost when fix_trunc_cost=True
            total_raw_binary_viols += int(np.sum(raw_cost_buf > 0.5))
            pid_vec = raw_cost_buf if self.cfg.fix_trunc_cost else cost_buf
            total_pid_counted_viols += int(np.sum(pid_vec > 0.5))
            batch_viol = float(np.mean(pid_vec > 0.5))
            err_viol = batch_viol - self.cfg.cost_limit
            lam_int = float(np.clip(lam_int + self.cfg.ki_lam * err_viol, 0.0, self.cfg.lam_max))
            p_term = self.cfg.kp_lam * max(0.0, err_viol)
            d_term = self.cfg.kd_lam * max(0.0, batch_viol - prev_viol)
            self.lam = float(np.clip(lam_int + p_term + d_term, 0.0, self.cfg.lam_max))
            prev_viol = batch_viol

            adv_lag = (adv_r - self.lam * adv_c) / (1.0 + self.lam)

            obs_all = torch.from_numpy(obs_buf)
            act_all = torch.from_numpy(act_buf)
            old_logp_all = torch.from_numpy(logp_buf)
            adv_all = torch.from_numpy(adv_lag.astype(np.float32))
            ret_r_all = torch.from_numpy(ret_r.astype(np.float32))
            ret_c_all = torch.from_numpy(ret_c.astype(np.float32))

            inds = np.arange(T)
            for _ in range(self.cfg.epochs):
                rng.shuffle(inds)
                for start in range(0, T, self.cfg.minibatch_size):
                    mb = inds[start : start + self.cfg.minibatch_size]
                    dist, vr_p, vc_p = self.net(obs_all[mb])
                    new_logp = dist.log_prob(act_all[mb]).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                    ratio = torch.exp(new_logp - old_logp_all[mb])
                    mb_adv = adv_all[mb]
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
                    actor_loss = -torch.min(surr1, surr2).mean() - self.cfg.ent_coef * entropy

                    critic_loss = (
                        0.5 * ((vr_p - ret_r_all[mb]) ** 2).mean()
                        + 0.5 * ((vc_p - ret_c_all[mb]) ** 2).mean()
                    )

                    actor_opt.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, self.cfg.max_grad_norm)
                    actor_opt.step()

                    critic_opt.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, 1.0)
                    critic_opt.step()

            # Build full resume state strictly AFTER the rollout optimization update completes
            resume_state = {
                "checkpoint_type": "ppo_lag_resume",
                "name": self.name,
                "obs_dim": self.obs_dim,
                "act_dim": self.act_dim,
                "seed": self.seed,
                "total_steps": int(total_steps),
                "lam": float(self.lam),
                "lam_int": float(lam_int),
                "prev_viol": float(prev_viol),
                "ep_seed_counter": int(ep_seed_counter),
                "cfg": asdict(self.cfg),
                "net_state_dict": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
                "obs_norm": self.obs_norm.state_dict(),
                "ret_scaler": ret_scaler.state_dict(),
                "actor_opt_state_dict": actor_opt.state_dict(),
                "critic_opt_state_dict": critic_opt.state_dict(),
                "rng_bitgen_state": rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "np_rng_state": np.random.get_state(),
                "train_history": list(self.train_history),
                "recent_rets": list(recent_rets[-20:]),
                "recent_profits": list(recent_profits[-20:]),
                "recent_viols": list(recent_viols[-20:]),
            }
            self._last_resume_state = resume_state

            while pending_ckpts and total_steps >= pending_ckpts[0]:
                milestone = pending_ckpts.pop(0)
                if ckpt_root is not None:
                    eval_p = self.save_eval_checkpoint(
                        ckpt_root / f"{checkpoint_prefix}_step{milestone}_eval.pt", total_steps=total_steps
                    )
                    resume_p = self.save_resume_checkpoint(
                        ckpt_root / f"{checkpoint_prefix}_step{milestone}_resume.pt", state=resume_state
                    )
                    saved_checkpoints[milestone] = {
                        "eval_path": str(eval_p),
                        "resume_path": str(resume_p),
                        "actual_steps": str(total_steps),
                    }

        wall_s = time.perf_counter() - t0
        return {
            "train_wall_time_s": float(wall_s),
            "train_env_steps": float(total_steps),
            "final_lambda": float(self.lam),
            "raw_binary_viols": int(total_raw_binary_viols),
            "pid_counted_viols": int(total_pid_counted_viols),
            "checkpoints": saved_checkpoints,
        }

    def act(self, obs: np.ndarray, spec: PlantPublicSpec | None = None) -> np.ndarray:
        """Deterministic evaluation action (mean policy, frozen obs normalizer)."""
        if spec is not None and not isinstance(spec, PlantPublicSpec):
            raise TypeError(
                f"PPOLagrangianController accepts PlantPublicSpec or None (got {type(spec).__name__}); "
                "passing Env instances is forbidden."
            )
        obs_n = self.obs_norm.normalize(obs)
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_n).unsqueeze(0)
            mean = self.net.actor_net(obs_t).squeeze(0).numpy()
        return np.clip(mean, -1.0, 1.0).astype(np.float32)
