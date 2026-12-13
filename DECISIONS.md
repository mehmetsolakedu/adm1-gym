# Engineering & Scientific Decisions Log (`DECISIONS.md`)

Every consequential engineering and modeling decision is documented here with a brief rationale.

---

### D01 — Dedicated Python 3.11 Virtual Environment (`uv`)
- **Choice:** Create an isolated `.venv` with Python 3.11.16 via `uv` containing `gymnasium`, `stable-baselines3`, `torch`, `scipy`, `numba`, `matplotlib`, `seaborn`, `pandas`, `pytest`.
- **Rationale:** System Python 3.9 lacked `gymnasium` and `stable-baselines3`; Python 3.11 provides full wheel support for Numba 0.68 + SB3 2.9 + PyTorch 2.15 and reproducible dependency isolation.

### D02 — Full 35-State ODE BSM2-ADM1 Formulation with Dual Backends (`numba_sdirk4` + SciPy)
- **Choice:** Implement the complete Rosen & Jeppsson (2006) 35-state BSM2-ADM1 ODE system with both pure Python/SciPy reference backends (`scipy_radau`, `scipy_bdf`, `scipy_lsoda`) and a Numba-compiled Hairer & Wanner (1996) 5-stage, 4th-order L-stable stiffly accurate `SDIRK4(3)` solver (`numba_sdirk4`) with Shampine-filtered embedded 3rd-order error estimation.
- **Rationale:** Pure SciPy provides an auditable reference matching BSM2 steady-state targets to `< 2.1e-6`, while `numba_sdirk4` uses exact rational Butcher coefficients (verified to zero algebraic residual up to order 4) and achieves an 8.5× dynamic speedup over SciPy `BDF` (55× over tight `Radau`) with `< 1.1e-7` relative discrepancy and zero stiff-stress failures.

### D03 — Control Interval $\Delta t = 0.25\text{ d}$ (6 h) and Episode Horizon 60 Days (240 Steps)
- **Choice:** Use 6-hour control steps over 60-day episodes (3 full BSM2 hydraulic retention times at nominal $\text{HRT} = 20\text{ d}$).
- **Rationale:** 6-hour resolution captures diurnal electricity pricing (4 blocks/day) and 24–48 h laboratory VFA delays (4–8 steps), while 3 HRTs allow slow methanogen decay, ammonia buildup, acidification collapse, and post-shock recovery to materialize fully.

### D04 — Separate `eval_id` and `eval_ood` Splits with Fixed Seed Ranges
- **Choice:** Lock `train` (random stream), `eval_id` (seeds `10000..10009`, same disturbance distribution), and `eval_ood` (seeds `20000..20009`, stronger double shocks / extreme price swings / higher N-surges / longer 48–60 h VFA delays).
- **Rationale:** Prevents train-test leakage and tests generalization under unseen extreme operational regimes, following best practices in process-control RL benchmarking (PC-Gym).

### D05 — Supervisory `PI`, Realistic `MPC`, and Explicitly Labeled Finite-Horizon `NMPC-Oracle` ($H=4$)
- **Choice:** Benchmark three non-RL baselines: (1) `PI` (Supervisory PI-Cascade tuned strictly on `train` using noisy `obs` only), (2) `MPC` (matched-obs online-calibrated 4-state reduced control model solved in ramp-bounded normalized action space via L-BFGS-B), and (3) `NMPC-Oracle` (true 35-state access, exact BSM2-ADM1 ODE dynamics, exact disturbance preview over finite horizon $H=4$ steps = 24 h, multi-block continuous Hooke–Jeeves pattern optimization over all horizon blocks).
- **Rationale:** Comparing RL only against an omniscient NMPC conflates control quality with observability privilege; separating matched-observation `PI`/`MPC` from clearly labeled finite-horizon `NMPC-Oracle` quantifies both practical competitiveness and the remaining information/optimality gap.

### D06 — Two Distinct Safe-RL Paradigms (`PPO-Lag` Canonical CMDP & `SAC-Shield` + Raw Ablation)
- **Choice:** Evaluate both canonical CMDP PID-Lagrangian PPO (`PPO-Lag`, trained on `reward_safety_weight=0.0` pure economic reward subject to explicit 1.5% binary violation budget with zero external shield) and observation-shielded off-policy RL (`SAC-Shield`, smooth continuous safety projection trained in the loop + `SAC-Shield-Raw` unshielded test-time ablation).
- **Rationale:** Eliminates double-penalization in `PPO-Lag` and directly separates learned policy safety from shield-enforced safety, answering the question raised by Yunus et al. (2026) where a feasibility layer adjusted 87.7% of commands.

### D07 — Explicit Stiff-ODE Failure & Early-Crash Accounting
- **Choice:** Any integration failure (`NaN`/`Inf`, state `< -max(1e-6, 100*atol)`, step underflow, or max-step exhaustion) sets `solver_failed=True`, terminates the episode with a horizon-scaled penalty, and aggregates into a step-weighted `solver_failure_rate`. Uncompleted post-crash steps on early termination count as violated over the nominal 240-step horizon.
- **Rationale:** Prevents silent masking of numerical fragility on trace species (`S_h2`, `S_H+`) and eliminates early-termination reward hacking or denominator distortion in violation percentages.

### D09 — Independent Fresh-Context Audit Fixes Applied Before Final Benchmarks
- **Choice:** Ran independent `egm-codebase-details`, `egm-design`, and `egm-zoom-out` audits prior to executing the final benchmark sweep and fixed all critical/moderate findings: (a) restricted train-split initial perturbation to particulate pools `X_xc..X_I` (`12:24`) to preserve exact $t=0$ charge balance and headspace pressure; (b) added `FlexBiogas-v0` terminal gasholder inventory settlement at €0.11/kWh; (c) unified raw reward learning-curve telemetry across all RL algorithms; (d) switched RNG isolation to `np.random.SeedSequence`; (e) added decoupled actor/critic optimizers, truncation bootstrapping, and PID-Lagrangian dual updates in `PPO-Lag`; (f) made `SafetyShieldWrapper` caps continuous with EWMA pH filtering in `DelayedVFA-v0`; and (g) corrected BSM2 influent `S_h2 = 1e-8` and `S_ch4 = 1e-5`.
- **Rationale:** Guarantees zero train-reset physical artifacts, zero reward-logging asymmetry, zero terminal-inventory exploitation, and full packaging/spec fidelity across all recorded results.

### D08 — LaTeX Compilation via Tectonic
- **Choice:** Compile `paper/main.tex` with `tectonic` (v0.17.0 installed locally) using standard Elsevier-style clean two-column/preprint layout compatible with *Computers & Chemical Engineering*.
- **Rationale:** `pdflatex` is not installed on the host, while `tectonic` provides reproducible XeTeX + BibTeX compilation with automatic TeXLive package resolution.
