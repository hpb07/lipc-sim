import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import linalg

from open_loop_analysis import A, B, C, l, nonlinear_eom, rk4_step
from lqr_baseline import K, Ts, u_max


# 1. Noise covariances & Kalman filter design ---------------------------------

sigma_x  = 0.001                 # Cart position sensor noise [m] (1.0 mm)
sigma_th = np.deg2rad(0.1)       # Pendulum angle sensor noise [rad] (0.1 deg)

R_n = np.diag([sigma_x**2, sigma_th**2])       # Per-sample measurement variance
Q_n = np.diag([1e-5, 1e-2, 1e-5, 1e-2])        # Process noise intensity [state^2 / s]


def compute_kalman_gain(A_mat, C_mat, Qn_mat, Rn_intensity):
    """Solve the continuous-time dual CARE for steady-state observer gain L."""
    # Dual CARE expects noise intensities: Q_n (state^2/s) and R_n * Ts (meas^2*s)
    P_e = linalg.solve_continuous_are(A_mat.T, C_mat.T, Qn_mat, Rn_intensity)
    L_mat = P_e @ C_mat.T @ linalg.inv(Rn_intensity)
    return L_mat, P_e


L, P_e = compute_kalman_gain(A, C, Q_n, R_n * Ts)
obs_eigs = np.linalg.eigvals(A - L @ C)


# 2. Observer & closed-loop simulators (shared process noise for fair A/B) ----

def observer_eom(x_hat, u, y_meas, L_mat):
    """Continuous-time Luenberger/Kalman observer state derivative."""
    innov = y_meas.reshape(2, 1) - C @ x_hat.reshape(4, 1)
    dx_hat = A @ x_hat.reshape(4, 1) + B * u + L_mat @ innov
    return dx_hat.flatten()


def rk4_step_obs(x_hat, u, y_meas, L_mat, dt):
    """Advance the observer state one step using 4th-order Runge-Kutta."""
    k1 = observer_eom(x_hat, u, y_meas, L_mat)
    k2 = observer_eom(x_hat + 0.5 * dt * k1, u, y_meas, L_mat)
    k3 = observer_eom(x_hat + 0.5 * dt * k2, u, y_meas, L_mat)
    k4 = observer_eom(x_hat + dt * k3, u, y_meas, L_mat)
    return x_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_lqr_noisy(eom_fn, K_mat, x0, t_arr, u_sat, seed=42):
    """Simulate full-state LQR with the same process noise sequence as LQG."""
    rng = np.random.default_rng(seed)
    dt_step = t_arr[1] - t_arr[0]
    N = len(t_arr)

    X = np.zeros((N, 4))
    U = np.zeros(N)
    X[0] = x0

    proc_std = np.sqrt(np.diag(Q_n) * dt_step)
    meas_std = np.array([sigma_x, sigma_th])

    for k in range(N - 1):
        # Advance rng identically to simulate_lqg so process kicks match sample-for-sample
        _ = rng.normal(0.0, meas_std)

        u_raw = float((-K_mat @ X[k].reshape(4, 1))[0, 0])
        u_cmd = np.clip(u_raw, -u_sat, u_sat)
        U[k] = u_cmd

        X[k+1] = rk4_step(eom_fn, X[k], u_cmd, dt_step) + rng.normal(0.0, proc_std)

    U[-1] = np.clip(float((-K_mat @ X[-1].reshape(4, 1))[0, 0]), -u_sat, u_sat)
    return X, U


def simulate_lqg(eom_fn, K_mat, L_mat, x0, x_hat0, t_arr, u_sat, seed=42):
    """Simulate partial-sensing LQG with sensor noise and process noise."""
    rng = np.random.default_rng(seed)
    dt_step = t_arr[1] - t_arr[0]
    N = len(t_arr)

    X     = np.zeros((N, 4))
    X_hat = np.zeros((N, 4))
    Y     = np.zeros((N, 2))
    U     = np.zeros(N)

    X[0]     = x0
    X_hat[0] = x_hat0

    proc_std = np.sqrt(np.diag(Q_n) * dt_step)
    meas_std = np.array([sigma_x, sigma_th])

    for k in range(N - 1):
        Y[k] = (C @ X[k].reshape(4, 1)).flatten() + rng.normal(0.0, meas_std)

        u_raw = float((-K_mat @ X_hat[k].reshape(4, 1))[0, 0])
        u_cmd = np.clip(u_raw, -u_sat, u_sat)
        U[k] = u_cmd

        X[k+1] = rk4_step(eom_fn, X[k], u_cmd, dt_step) + rng.normal(0.0, proc_std)
        X_hat[k+1] = rk4_step_obs(X_hat[k], u_cmd, Y[k], L_mat, dt_step)

    Y[-1] = (C @ X[-1].reshape(4, 1)).flatten() + rng.normal(0.0, meas_std)
    U[-1] = np.clip(float((-K_mat @ X_hat[-1].reshape(4, 1))[0, 0]), -u_sat, u_sat)
    return X, X_hat, Y, U


def compute_margins(omega_arr, L_jw):
    """Compute minimum phase margin [deg], delay margin [s], and gain window from L(jω)."""
    mag = np.abs(L_jw)
    phase_deg = np.rad2deg(np.angle(L_jw))

    # Phase margin & delay margin at gain crossover(s): |L(jω)| = 1
    pm_vals = []
    dm_vals = []
    gc_idx = np.where(np.diff(np.sign(mag - 1.0)) != 0)[0]
    for i in gc_idx:
        # Linear interpolation for phase and crossover frequency at |L| = 1
        frac = (1.0 - mag[i]) / (mag[i + 1] - mag[i])
        ph_c = phase_deg[i] + frac * (phase_deg[i + 1] - phase_deg[i])
        w_c = omega_arr[i] + frac * (omega_arr[i + 1] - omega_arr[i])
        pm = 180.0 + ph_c
        # Wrap to [-180, 180]
        pm = (pm + 180.0) % 360.0 - 180.0
        pm_abs = abs(pm)
        pm_vals.append(pm_abs)
        dm_vals.append(np.deg2rad(pm_abs) / w_c)
    pm_min = min(pm_vals) if pm_vals else float("nan")
    dm_min = min(dm_vals) if dm_vals else float("nan")

    # Gain margins at phase crossover(s): Im(L(jω)) = 0 with Re(L(jω)) < 0
    neg_re_crossings = []
    pc_idx = np.where(np.diff(np.sign(L_jw.imag)) != 0)[0]
    for i in pc_idx:
        frac = -L_jw.imag[i] / (L_jw.imag[i + 1] - L_jw.imag[i])
        re_c = L_jw.real[i] + frac * (L_jw.real[i + 1] - L_jw.real[i])
        if re_c < -1e-6:
            neg_re_crossings.append(-1.0 / re_c)

    lower_gm = [g for g in neg_re_crossings if g < 1.0]
    upper_gm = [g for g in neg_re_crossings if g > 1.0]
    gm_low = max(lower_gm) if lower_gm else 0.0
    gm_high = min(upper_gm) if upper_gm else float("inf")
    return pm_min, dm_min, gm_low, gm_high


if __name__ == "__main__":
    print("=== KALMAN OBSERVER GAIN MATRIX L (4x2, using R_n * Ts) ===")
    for row in L:
        print(f"  [{row[0]:+9.4f}, {row[1]:+9.4f}]")

    print("\n=== OBSERVER EIGENVALUES (A - LC) ===")
    for i, lam in enumerate(obs_eigs):
        print(f"  p_obs_{i+1} = {lam.real:+.4f} {lam.imag:+.4f}j")

    # 3. Single-seed comparison (seed 42) & 40-seed Monte Carlo sweep ---------

    t = np.arange(0.0, 5.0 + Ts, Ts)
    x0     = np.array([0.0, 0.0, np.deg2rad(15.0), 0.0])
    x_hat0 = np.array([0.0, 0.0, np.deg2rad(10.0), 0.0])  # 5-deg initial est. error

    X_lqr, U_lqr = simulate_lqr_noisy(nonlinear_eom, K, x0, t, u_max, seed=42)
    X_lqg, X_hat, Y_meas, U_lqg = simulate_lqg(
        nonlinear_eom, K, L, x0, x_hat0, t, u_max, seed=42
    )

    err_x_dot  = X_lqg[:, 1] - X_hat[:, 1]
    err_th_dot = np.rad2deg(X_lqg[:, 3] - X_hat[:, 3])
    ss_mask = t >= 1.0

    print("\n=== SEED 42 METRICS (MATCHED PROCESS NOISE, θ₀ = 15°, ±12 N) ===")
    print(f"  LQR peak |x|:             {np.max(np.abs(X_lqr[:, 0])):.3f} m")
    print(f"  LQG peak |x|:             {np.max(np.abs(X_lqg[:, 0])):.3f} m")
    print(f"  LQG RMS x_dot error:      {np.sqrt(np.mean(err_x_dot**2)):.4f} m/s")
    print(f"  LQG RMS th_dot error:     {np.sqrt(np.mean(err_th_dot**2)):.4f} deg/s")
    print(f"  LQG RMS th_dot (t>=1 s):  {np.sqrt(np.mean(err_th_dot[ss_mask]**2)):.4f} deg/s")

    n_seeds = 40
    mc_x_lqr, mc_x_lqg, mc_ex, mc_eth, mc_eth_ss = [], [], [], [], []
    for s in range(n_seeds):
        xr, _ = simulate_lqr_noisy(nonlinear_eom, K, x0, t, u_max, seed=s)
        xq, xh, _, _ = simulate_lqg(nonlinear_eom, K, L, x0, x_hat0, t, u_max, seed=s)
        mc_x_lqr.append(np.max(np.abs(xr[:, 0])))
        mc_x_lqg.append(np.max(np.abs(xq[:, 0])))
        mc_ex.append(np.sqrt(np.mean((xq[:, 1] - xh[:, 1])**2)))
        e_td = np.rad2deg(xq[:, 3] - xh[:, 3])
        mc_eth.append(np.sqrt(np.mean(e_td**2)))
        mc_eth_ss.append(np.sqrt(np.mean(e_td[ss_mask]**2)))

    print(f"\n=== MONTE CARLO SUMMARY ({n_seeds} SEEDS, MEAN ± STD) ===")
    print(f"  LQR peak |x|:            {np.mean(mc_x_lqr):.3f} ± {np.std(mc_x_lqr):.3f} m")
    print(f"  LQG peak |x|:            {np.mean(mc_x_lqg):.3f} ± {np.std(mc_x_lqg):.3f} m")
    print(f"  RMS x_dot error:         {np.mean(mc_ex):.4f} ± {np.std(mc_ex):.4f} m/s")
    print(f"  RMS th_dot error (all):  {np.mean(mc_eth):.2f} ± {np.std(mc_eth):.2f} deg/s")
    print(f"  RMS th_dot (t >= 1 s):   {np.mean(mc_eth_ss):.2f} ± {np.std(mc_eth_ss):.2f} deg/s")

    # Figure 1: LQG vs. Full-State LQR (matched process noise)
    fig1, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.5, 7.5), sharex=True)

    ax1.plot(t, np.rad2deg(X_lqg[:, 2]), label="LQG (process + sensor noise, x & θ only)", linewidth=1.8)
    ax1.plot(t, np.rad2deg(X_lqr[:, 2]), "--", label="Full-State LQR (matched process noise)", linewidth=1.8)
    ax1.set_ylabel("Angle θ [deg]")
    ax1.set_title("LQG vs. Full-State LQR — Matched Process Noise (Seed 42, θ₀ = 15°)")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    ax2.plot(t, X_lqg[:, 0], label="LQG", linewidth=1.8)
    ax2.plot(t, X_lqr[:, 0], "--", label="Full-State LQR", linewidth=1.8)
    ax2.set_ylabel("Cart Position x [m]")
    ax2.grid(True, alpha=0.3)

    ax3.plot(t, U_lqg, label="LQG", linewidth=1.4, alpha=0.9)
    ax3.plot(t, U_lqr, "--", label="Full-State LQR", linewidth=1.6)
    ax3.axhline( u_max, color="gray", linestyle=":", linewidth=1.2, label="±12 N limit")
    ax3.axhline(-u_max, color="gray", linestyle=":", linewidth=1.2)
    ax3.set_ylabel("Control Force u [N]")
    ax3.set_xlabel("Time [s]")
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    fig1.savefig("lqg_vs_lqr_response.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)
    print("\nSaved figure to lqg_vs_lqr_response.png")

    # Figure 2: Kalman filter velocity estimation tracking
    fig2, (ax_v, ax_w) = plt.subplots(2, 1, figsize=(8.5, 5.8), sharex=True)

    ax_v.plot(t, X_lqg[:, 1], label="True x_dot", linewidth=1.8)
    ax_v.plot(t, X_hat[:, 1], "--", label="Estimated x_dot (Kalman)", linewidth=1.6)
    ax_v.set_ylabel("Cart Velocity ẋ [m/s]")
    ax_v.set_title("Kalman Filter Estimation of Unmeasured Velocities (θ̂₀ = 10° vs. θ₀ = 15°)")
    ax_v.legend(loc="upper right")
    ax_v.grid(True, alpha=0.3)

    ax_w.plot(t, np.rad2deg(X_lqg[:, 3]), label="True θ_dot", linewidth=1.8)
    ax_w.plot(t, np.rad2deg(X_hat[:, 3]), "--", label="Estimated θ_dot (Kalman)", linewidth=1.6)
    ax_w.set_ylabel("Angular Velocity θ̇ [deg/s]")
    ax_w.set_xlabel("Time [s]")
    ax_w.legend(loc="lower right")
    ax_w.grid(True, alpha=0.3)

    plt.tight_layout()
    fig2.savefig("kalman_velocity_tracking.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print("Saved figure to kalman_velocity_tracking.png")

    # 4. Nyquist comparison: LQR vs. LQG loop transfer function ---------------

    A_comp = A - B @ K - L @ C

    omega = np.logspace(-2, 3, 2500)
    L_lqr = np.array([
        (K @ linalg.inv(1j * w * np.eye(4) - A) @ B)[0, 0]
        for w in omega
    ])
    L_lqg = np.array([
        ((K @ linalg.inv(1j * w * np.eye(4) - A_comp) @ L) @
         (C @ linalg.inv(1j * w * np.eye(4) - A) @ B))[0, 0]
        for w in omega
    ])

    min_dist_lqr = float(np.min(np.abs(1.0 + L_lqr)))
    min_dist_lqg = float(np.min(np.abs(1.0 + L_lqg)))
    pm_lqr, dm_lqr, gm_low_lqr, gm_high_lqr = compute_margins(omega, L_lqr)
    pm_lqg, dm_lqg, gm_low_lqg, gm_high_lqg = compute_margins(omega, L_lqg)

    print("\n=== NYQUIST ROBUSTNESS COMPARISON (LINEAR, UNSATURATED) ===")
    print(f"  LQR min |1 + L(jω)|:  {min_dist_lqr:.4f} (guarantee: >= 1.0000)")
    print(f"  LQR phase margin:     {pm_lqr:.2f} deg")
    print(f"  LQR delay margin:     {dm_lqr * 1000.0:.2f} ms (continuous-time)")
    print(f"  LQR gain window:      {gm_low_lqr:.3f}x to "
          f"{'∞' if np.isinf(gm_high_lqr) else f'{gm_high_lqr:.3f}x'}")
    print(f"  LQG min |1 + L(jω)|:  {min_dist_lqg:.4f} (no LQR margin guarantee)")
    print(f"  LQG phase margin:     {pm_lqg:.2f} deg")
    print(f"  LQG delay margin:     {dm_lqg * 1000.0:.2f} ms (continuous-time)")
    print(f"  LQG gain window:      {gm_low_lqg:.3f}x to "
          f"{'∞' if np.isinf(gm_high_lqg) else f'{gm_high_lqg:.3f}x'}")

    unit_th = np.linspace(0, 2 * np.pi, 400)

    fig3, ax_ny = plt.subplots(figsize=(6.8, 6.8))
    ax_ny.plot(L_lqr.real, L_lqr.imag, "--", color="#1f77b4", linewidth=1.8,
               label="LQR loop L(jω)")
    ax_ny.plot(L_lqg.real, L_lqg.imag, color="#d62728", linewidth=2.0,
               label="LQG loop L(jω)")
    ax_ny.plot(np.cos(unit_th), np.sin(unit_th), ":", color="gray",
               label="Unit circle |L| = 1")
    ax_ny.plot(-1.0 + np.cos(unit_th), np.sin(unit_th), "--", color="red",
               alpha=0.5, label="LQR exclusion circle (|1 + L| = 1)")
    ax_ny.plot(-1, 0, "rx", markersize=10, markeredgewidth=2,
               label="Critical point (-1, 0)")

    ax_ny.set_xlim(-2.5, 2.5)
    ax_ny.set_ylim(-2.5, 2.5)
    ax_ny.set_aspect("equal")
    ax_ny.set_xlabel("Real Axis")
    ax_ny.set_ylabel("Imaginary Axis")
    ax_ny.set_title("Open-Loop Nyquist Plot: Full-State LQR vs. LQG")
    ax_ny.legend(loc="upper right", fontsize=8.5)
    ax_ny.grid(True, alpha=0.3)

    plt.tight_layout()
    fig3.savefig("lqr_vs_lqg_nyquist.png", dpi=300, bbox_inches="tight")
    plt.close(fig3)
    print("Saved figure to lqr_vs_lqg_nyquist.png")

    # 5. Animate & export GIF: LQG vs. full-state LQR (seed 42) ---------------

    playback_speed = 0.5        # 0.5x real-time for readability
    fps = 25
    frame_skip = max(1, int(round((1.0 / (Ts * fps)) * playback_speed)))
    frame_indices = np.arange(0, len(t), frame_skip)

    hold_frames = int(fps * 1.0)
    frame_indices = np.concatenate([frame_indices, np.full(hold_frames, len(t) - 1)])

    cart_w = 0.16               # Cart width [m]
    cart_h = 0.08               # Cart height [m]

    fig_anim, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.set_xlim(-0.35, 0.55)
    ax.set_ylim(-0.20, 0.65)
    ax.set_aspect("equal")
    ax.axhline(0.0, color="black", linewidth=1.2)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Cart Position x [m]")
    ax.set_ylabel("Height [m]")
    ax.set_title(
        f"Closed-Loop Recovery: LQG vs. Full-State LQR (θ₀ = 15°) — {playback_speed:.1f}× Speed",
        pad=22
    )

    lqg_cart = plt.Rectangle((0, 0), cart_w, cart_h, fc="#1f77b4", ec="black", zorder=3)
    ax.add_patch(lqg_cart)
    lqg_rod, = ax.plot([], [], color="#1f77b4", linewidth=3.5, zorder=4,
                       label="LQG (noisy x, θ only)")
    lqg_bob, = ax.plot([], [], "o", color="#1f77b4", markersize=11, zorder=5)

    lqr_cart = plt.Rectangle((0, 0), cart_w, cart_h, fc="#ff7f0e", ec="#d95f02",
                             alpha=0.35, linestyle="--", linewidth=1.5, zorder=2)
    ax.add_patch(lqr_cart)
    lqr_rod, = ax.plot([], [], "--", color="#ff7f0e", linewidth=2.2, zorder=6,
                       label="Full-State LQR (matched process noise)")
    lqr_bob, = ax.plot([], [], "o", color="#ff7f0e", markersize=8, zorder=7)

    time_text = ax.text(
        0.5, 1.02, "",
        transform=ax.transAxes,
        ha="center", va="bottom",
        fontsize=10,
        family="monospace"
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True
    )

    fig_anim.subplots_adjust(top=0.84, bottom=0.20, left=0.10, right=0.95)

    def update(frame_idx):
        x_q, _, th_q, _ = X_lqg[frame_idx]
        lqg_cart.set_xy((x_q - 0.5 * cart_w, -0.5 * cart_h))
        bx_q = x_q + l * np.sin(th_q)
        by_q = l * np.cos(th_q)
        lqg_rod.set_data([x_q, bx_q], [0.0, by_q])
        lqg_bob.set_data([bx_q], [by_q])

        x_r, _, th_r, _ = X_lqr[frame_idx]
        lqr_cart.set_xy((x_r - 0.5 * cart_w, -0.5 * cart_h))
        bx_r = x_r + l * np.sin(th_r)
        by_r = l * np.cos(th_r)
        lqr_rod.set_data([x_r, bx_r], [0.0, by_r])
        lqr_bob.set_data([bx_r], [by_r])

        time_text.set_text(
            f"t = {t[frame_idx]:0.2f} s   |   "
            f"θ_LQG = {np.rad2deg(th_q):+5.1f}°   |   "
            f"θ_LQR = {np.rad2deg(th_r):+5.1f}°"
        )
        return lqg_cart, lqg_rod, lqg_bob, lqr_cart, lqr_rod, lqr_bob, time_text

    anim = FuncAnimation(fig_anim, update, frames=frame_indices, blit=True)
    anim.save("lqg_vs_lqr.gif", writer=PillowWriter(fps=fps))
    plt.close(fig_anim)
    print("Saved animation to lqg_vs_lqr.gif")
