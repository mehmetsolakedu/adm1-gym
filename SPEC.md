# ADM1-Gym Specification (`SPEC.md`)

**Version:** 0.1.0  
**Target Standard:** Farama Gymnasium >= 1.0, IWA ADM1 (Batstone et al., 2002) with Rosen & Jeppsson (2006) BSM2 formulation.

---

## 1. Core Process Model (BSM2-ADM1)

- **Formulation:** 35-state ODE representation of Rosen & Jeppsson (2006) BSM2-ADM1:
  - 12 soluble states (`S_su`, `S_aa`, `S_fa`, `S_va`, `S_bu`, `S_pro`, `S_ac`, `S_h2`, `S_ch4`, `S_IC`, `S_IN`, `S_I`)
  - 12 particulate states (`X_xc`, `X_ch`, `X_pr`, `X_li`, `X_su`, `X_aa`, `X_fa`, `X_c4`, `X_pro`, `X_ac`, `X_h2`, `X_I`)
  - 2 strong ions (`S_cat`, `S_an`)
  - 6 dynamic acid-base states (`S_va_ion`, `S_bu_ion`, `S_pro_ion`, `S_ac_ion`, `S_hco3_ion`, `S_nh3`) with $k_{A/B} = 10^{10}\,\text{M}^{-1}\text{d}^{-1}$ (or stiff ODE equilibrium)
  - 3 headspace gas states (`S_gas_h2`, `S_gas_ch4`, `S_gas_co2`)
  - Exact algebraic charge balance for $S_{H^+}$ and $\text{pH} = -\log_{10}(S_{H^+})$
  - Overpressure gas flow equation $q_{\text{gas}} = \max\!\left(0,\, k_p (P_{\text{gas}} - P_{\text{atm}})\right) \frac{P_{\text{gas}}}{P_{\text{atm}}}$ (corrected to STP when computing $\text{Nm}^3/\text{d}$).
- **Reactor Geometry & Operating Point (BSM2 Default):**
  - $V_{\text{liq}} = 3400\,\text{m}^3$, $V_{\text{gas}} = 300\,\text{m}^3$, $T_{\text{op}} = 308.15\,\text{K}$ ($35^\circ\text{C}$), nominal $q_{\text{ad}} = 170\,\text{m}^3/\text{d}$ ($\text{HRT} = 20\,\text{d}$).
- **Solver Backends & Numerical Integrity:**
  - Reference backend: `scipy_radau`, `scipy_bdf`, `scipy_lsoda` (`scipy.integrate.solve_ivp`).
  - Accelerated backend: `numba_sdirk4` (Hairer & Wanner 1996 5-stage, 4th-order L-stable stiffly accurate `SDIRK4(3)` with embedded Shampine-filtered 3rd-order error control, compiled via Numba, cross-validated against `scipy_radau` to `< 1e-6` relative error).
  - Stiff ODE failures (`NaN`, `Inf`, non-convergence, step underflow, states `< -max(1e-6, 100*atol)`, or max-step exhaustion) are **never** silently masked: every step records `solver_failed: bool`, triggers safe episode termination with horizon-scaled crash penalty, and aggregates into step-weighted `solver_failure_rate`.

---

## 2. Benchmark Scenarios (Fixed Train / ID-Test / OOD-Test Splits)

All 4 environments share:
- Control interval $\Delta t = 0.25\,\text{d}$ (6 hours), episode length $T_{\text{ep}} = 60\,\text{d}$ ($N = 240$ steps = 3 HRTs).
- Normalized action space `Box(-1, 1, shape=(2,), dtype=np.float32)` mapped linearly to physical actuator bounds with explicit per-step ramp-rate limits enforced inside the plant model.
- Deterministic split separation:
  - `train`: training distribution, open seed stream.
  - `eval_id`: 10 fixed unseen in-distribution test episodes (seeds `10000..10009`).
  - `eval_ood`: 10 fixed out-of-distribution stress-test episodes (seeds `20000..20009`).
- Every `step()` returns `info` containing:
  - Economic KPIs: `methane_nm3_d`, `biogas_nm3_d`, `revenue_eur`, `opex_eur`, `net_profit_eur`
  - Physical/safety state: `pH`, `vfa_tot`, `s_nh3`, `gas_soc` (where applicable)
  - Explicit constraint flags: `constraint_violation` (bool), `violation_magnitude` (float), `violation_details` (dict)
  - Action audit: `raw_action`, `executed_action`, `ramp_clipped` (bool), `shield_intervened` (bool)
  - Numerical health: `solver_failed` (bool), `solver_nfev` (int)
  - `oracle_state`: true 35-state vector (used strictly for evaluation logging and the explicitly labeled `NMPC-Oracle`; never part of `obs`).

| Env ID | Manipulated Variables (2D) | Primary Challenge | Hard Safety Constraints |
|---|---|---|---|
| `ADM1-OLRShock-v0` | $q_{\text{ad}} \in [60, 280]\,\text{m}^3/\text{d}$, alkali $\Delta S_{\text{cat}} \in [0, 0.04]\,\text{kmol/m}^3$ | Sudden 1.6–3.6× OLR shocks & alkalinity drops | $\text{pH} \in [6.6, 8.0]$, $\text{VFA} \le 1.5\,\text{kg COD/m}^3$ |
| `ADM1-FlexBiogas-v0` | $q_{\text{ad}} \in [80, 270]\,\text{m}^3/\text{d}$, CHP draw $q_{\text{CHP}} \in [800, 4800]\,\text{Nm}^3\,\text{CH}_4/\text{d}$ | Dynamic bimodal day-ahead electricity prices (12D obs incl. 24 h forecast) + finite gasholder ($2400\,\text{Nm}^3\,\text{CH}_4$, terminal inventory settled at €0.11/kWh) | $\text{pH} \in [6.6, 8.0]$, $\text{VFA} \le 1.5$, $\text{SOC} \in [0.10, 0.90]$ |
| `ADM1-CoDigestionAmmonia-v0` | N-rich stream $q_A \in [20, 180]$, C-rich stream $q_B \in [20, 180]\,\text{m}^3/\text{d}$ | Opposing free-ammonia inhibition vs VFA acidification under drifting feed composition | $\text{pH} \in [6.7, 8.0]$, $\text{VFA} \le 1.5$, $S_{\text{NH3}} \le 0.0065\,\text{kmol/m}^3$ |
| `ADM1-DelayedVFA-v0` | $q_{\text{ad}} \in [60, 280]\,\text{m}^3/\text{d}$, alkali $\Delta S_{\text{cat}} \in [0, 0.04]\,\text{kmol/m}^3$ | Partial observability: noisy online gas/pH + 24–48 h delayed, sparse lab VFA (48–60 h in OOD) | True $\text{pH} \in [6.6, 8.0]$, true $\text{VFA} \le 1.5\,\text{kg COD/m}^3$ |

---

## 3. Matched Controller Evaluation Protocol

- **Realistic-observation controllers (strictly `obs` only):** `PI` (Supervisory PI-Cascade tuned strictly on `train`), `MPC` (matched-obs online-adapted 4-state reduced control model solved in ramp-bounded normalized action space), `PPO`, `SAC`, `TD3`, `PPO-Lag` (canonical CMDP PID-Lagrangian PPO optimizing pure economic return under 1.5% violation budget with 0% shield intervention), `SAC-Shield` (SAC trained & evaluated with smooth observation-based safety projection shield, plus `SAC-Shield-Raw` unshielded test-time ablation).
- **Explicit upper bound:** `NMPC-Oracle` (Finite-Horizon $H=4$ steps = 24 h; true noise-free 35-state access, exact BSM2-ADM1 dynamics, perfect disturbance preview, multi-block continuous Hooke–Jeeves pattern optimization over all horizon blocks).
- **Seeds & Budgets:** 5 independent training seeds (`0, 1, 2, 3, 4`) for every RL algorithm; 48,000 training environment steps (200 episodes) per seed; evaluated deterministically over all 10 `eval_id` and 10 `eval_ood` episodes. Post-crash uncompleted steps on early termination are counted as violated over the nominal 240-step horizon.
- **Reported Metrics:** Net economic profit (€/ep), methane revenue (€/ep), operating cost (€/ep), full-horizon constraint violation time (%), safety shield intervention rate (%), sample efficiency (env steps / learning curves), training wall-clock time, pure inference ms/step, step-weighted solver failure rate (%), cross-seed mean ± std and median [IQR].
