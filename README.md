# Linear Inverted Pendulum Control Simulation (`lipc-sim`)

Nonlinear cart-pole simulation in Python comparing full-state **LQR** against noisy, partial-sensing **LQG** (LQR + continuous-time Kalman filter) under $\pm 12\text{ N}$ actuator saturation at 100 Hz.

![LQG vs. LQR closed-loop recovery](results/lqg_vs_lqr.gif)

*Closed-loop recovery from $\theta_0 = 15^\circ$ at 0.5× speed (seed 42): noisy LQG output feedback initialized with a $5^\circ$ angle error (solid blue) vs. full-state LQR with matched process noise (dashed orange).*

---

## Key Results

| Controller | Peak \|x\| | min \|1 + L(jω)\| | Phase Margin | Delay Margin | Gain Window |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full-state LQR** | 0.312 ± 0.029 m | 1.0004 | 78.39° | 38.98 ms | 0.182 to ∞ |
| **LQG** | 0.287 ± 0.029 m | 0.5271 | 34.05° | 48.15 ms | 0.470 to 3.280 |

* Across a **40-seed Monte Carlo sweep**, all 40 LQG runs stayed balanced using only noisy position ($\sigma_x = 1.0\text{ mm}$) and angle ($\sigma_\theta = 0.1^\circ$) measurements.
* **Kalman velocity tracking (40 seeds):** cart velocity full-run RMS error of `0.0272 ± 0.0022 m/s`; pendulum angular velocity full-run RMS error of `6.38 ± 0.16 °/s` and steady-state ($t \ge 1\text{ s}$) RMS error of `1.62 ± 0.14 °/s`.
* **Nyquist trade-off:** adding the observer shrinks the gain window and phase margin (`78.39°` to `34.05°`), though continuous-time delay margin increases slightly (`38.98 ms` to `48.15 ms`) because the crossover frequency drops.

### Kalman Velocity Tracking
![Kalman filter velocity estimation](results/kalman_velocity_tracking.png)

### Open-Loop Nyquist Comparison (LQR vs. LQG)
![Open-loop Nyquist plot comparing LQR and LQG](results/lqr_vs_lqg_nyquist.png)

---

## Script Details

* `open_loop_analysis.py` — Physical parameters, linearized $(A, B, C, D)$ matrices, nonlinear EOM, RK4 integrator, controllability/observability checks, and open-loop free-fall comparison.
* `lqr_baseline.py` — Bryson's rule LQR design, linear vs. nonlinear closed-loop simulation, $R$-weight sensitivity sweep, and LQR Nyquist verification.
* `lqg_observer.py` — Continuous-time Kalman filter design, matched-noise A/B simulator (seed 42 + 40-seed Monte Carlo), and LQR vs. LQG Nyquist robustness comparison.

## How to Run

```bash
pip install numpy scipy matplotlib pillow
python open_loop_analysis.py
python lqr_baseline.py
python lqg_observer.py