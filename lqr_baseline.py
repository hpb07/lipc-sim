import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg

from open_loop_analysis import A, B, linear_eom, nonlinear_eom, rk4_step


# 1. LQR design via Bryson's rule ---------------------------------------------

Ts         = 0.01                # Control loop sample period [s] (100 Hz)
x_max      = 0.50                # Cart position limit [m]
x_dot_max  = 1.00                # Cart velocity limit [m/s]
th_max     = np.deg2rad(15.0)    # Pendulum angle limit [rad]
th_dot_max = 1.00                # Pendulum angular velocity limit [rad/s]
u_max      = 12.0                # Actuator force saturation limit [N]

Q = np.diag([
    1.0 / x_max**2,
    1.0 / x_dot_max**2,
    1.0 / th_max**2,
    1.0 / th_dot_max**2
])
R = np.array([[1.0 / u_max**2]])


def compute_lqr_gain(A_mat, B_mat, Q_mat, R_mat):
    """Solve the continuous-time CARE for full-state LQR gain matrix K."""
    P = linalg.solve_continuous_are(A_mat, B_mat, Q_mat, R_mat)
    K_mat = linalg.inv(R_mat) @ B_mat.T @ P
    return K_mat, P


K, P = compute_lqr_gain(A, B, Q, R)
cl_eigs = np.linalg.eigvals(A - B @ K)


def simulate(eom_fn, K_mat, x0, t_arr, u_sat):
    """Simulate full-state LQR feedback with symmetric actuator saturation."""
    dt_step = t_arr[1] - t_arr[0]
    X = np.zeros((len(t_arr), 4))
    U = np.zeros(len(t_arr))
    X[0] = x0

    for k in range(len(t_arr) - 1):
        u_raw = float((-K_mat @ X[k].reshape(4, 1))[0, 0])
        u_cmd = np.clip(u_raw, -u_sat, u_sat)
        U[k] = u_cmd
        X[k+1] = rk4_step(eom_fn, X[k], u_cmd, dt_step)

    U[-1] = np.clip(float((-K_mat @ X[-1].reshape(4, 1))[0, 0]), -u_sat, u_sat)
    return X, U


if __name__ == "__main__":
    print("=== LQR GAIN MATRIX K (u = -Kx) ===")
    print(f"  K = [{K[0,0]:+.4f}, {K[0,1]:+.4f}, {K[0,2]:+.4f}, {K[0,3]:+.4f}]")

    print("\n=== CLOSED-LOOP EIGENVALUES (A - BK) ===")
    for i, lam in enumerate(cl_eigs):
        print(f"  p_cl_{i+1} = {lam.real:+.4f} {lam.imag:+.4f}j")

    # 2. Closed-loop simulation: linear vs. nonlinear (100 Hz, ±12 N limit) ---

    t = np.arange(0.0, 5.0 + Ts, Ts)
    x0 = np.array([0.0, 0.0, np.deg2rad(15.0), 0.0])  # 15-deg initial lean

    X_lin, U_lin = simulate(linear_eom,    K, x0, t, u_max)
    X_nl,  U_nl  = simulate(nonlinear_eom, K, x0, t, u_max)
    u_req_base = float(np.max(np.abs(-K @ X_nl.T)))

    print("\n=== NONLINEAR BASELINE METRICS (θ₀ = 15°, u_max = ±12 N) ===")
    print(f"  Peak |θ|:         {np.rad2deg(np.max(np.abs(X_nl[:, 2]))):.2f} deg")
    print(f"  Peak |x|:         {np.max(np.abs(X_nl[:, 0])):.3f} m")
    print(f"  Peak |u| applied: {np.max(np.abs(U_nl)):.2f} N")
    print(f"  Peak |u| req:     {u_req_base:.2f} N (margin guarantee applies only when unsaturated)")

    # Plot 1: linear vs. nonlinear closed-loop response
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.5, 7.5), sharex=True)

    ax1.plot(t, np.rad2deg(X_nl[:, 2]), label="Nonlinear EOM", linewidth=2)
    ax1.plot(t, np.rad2deg(X_lin[:, 2]), "--", label="Linearized (A, B)", linewidth=2)
    ax1.set_ylabel("Angle θ [deg]")
    ax1.set_title("Full-State LQR Baseline (θ₀ = 15°, ±12 N Saturation)")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(t, X_nl[:, 0], label="Nonlinear EOM", linewidth=2)
    ax2.plot(t, X_lin[:, 0], "--", label="Linearized (A, B)", linewidth=2)
    ax2.set_ylabel("Cart Position x [m]")
    ax2.grid(True, alpha=0.3)

    ax3.plot(t, U_nl, label="Nonlinear EOM", linewidth=2)
    ax3.plot(t, U_lin, "--", label="Linearized (A, B)", linewidth=2)
    ax3.axhline( u_max, color="gray", linestyle=":", linewidth=1.2, label="±12 N limit")
    ax3.axhline(-u_max, color="gray", linestyle=":", linewidth=1.2)
    ax3.set_ylabel("Control Force u [N]")
    ax3.set_xlabel("Time [s]")
    ax3.legend(loc="upper right")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig("lqr_linear_vs_nonlinear.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved figure to lqr_linear_vs_nonlinear.png")

    # 3. R-sweep: control effort vs. settling tradeoff (nonlinear plant) ------

    R_multipliers = [0.1, 1.0, 10.0, 100.0]

    print("\n=== R-WEIGHT SENSITIVITY SWEEP (NONLINEAR PLANT) ===")
    fig_r, (ax_th, ax_u) = plt.subplots(2, 1, figsize=(8.5, 5.5), sharex=True)
    for mult in R_multipliers:
        R_test = R * mult
        K_test, _ = compute_lqr_gain(A, B, Q, R_test)
        X_test, U_test = simulate(nonlinear_eom, K_test, x0, t, u_max)
        u_req = float(np.max(np.abs(-K_test @ X_test.T)))
        x_pk  = float(np.max(np.abs(X_test[:, 0])))
        print(f"  R × {mult:<5g} -> u_peak_req = {u_req:6.1f} N, peak |x| = {x_pk:.3f} m")

        ax_th.plot(t, np.rad2deg(X_test[:, 2]), linewidth=1.8,
                   label=f"R × {mult:g} (u_peak_req = {u_req:.1f} N)")
        ax_u.plot(t, U_test, linewidth=1.8, label=f"R × {mult:g}")

    ax_th.set_ylabel("Angle θ [deg]")
    ax_th.set_title("LQR R-Weight Sensitivity Sweep (Nonlinear Plant, θ₀ = 15°)")
    ax_th.legend(loc="upper right", fontsize=9)
    ax_th.grid(True, alpha=0.3)

    ax_u.axhline( u_max, color="gray", linestyle=":", linewidth=1.2)
    ax_u.axhline(-u_max, color="gray", linestyle=":", linewidth=1.2)
    ax_u.set_ylabel("Force u [N]")
    ax_u.set_xlabel("Time [s]")
    ax_u.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_r.savefig("lqr_r_weight_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig_r)
    print("Saved figure to lqr_r_weight_sweep.png")

    # 4. Nyquist plot: verifying LQR's ≥60° phase margin guarantee ------------

    omega = np.logspace(-2, 3, 2000)
    L_jw = np.array([
        (K @ linalg.inv(1j * w * np.eye(4) - A) @ B)[0, 0]
        for w in omega
    ])

    min_dist = float(np.min(np.abs(1.0 + L_jw)))
    print("\n=== NYQUIST ROBUSTNESS CHECK (LINEAR, UNSATURATED) ===")
    print(f"  min |1 + L(jω)| across sweep: {min_dist:.4f} (LQR guarantee: >= 1.0000)")

    unit_th = np.linspace(0, 2 * np.pi, 400)

    fig_ny, ax_ny = plt.subplots(figsize=(6.8, 6.8))
    ax_ny.plot(L_jw.real, L_jw.imag, color="#1f77b4", linewidth=2,
               label="L(jω) = K(jωI - A)⁻¹B")
    ax_ny.plot(L_jw.real, -L_jw.imag, "--", color="#1f77b4", alpha=0.5,
               label="Conjugate branch")

    # Unit circle centered at (0, 0) for reading phase margin where |L| = 1
    ax_ny.plot(np.cos(unit_th), np.sin(unit_th), ":", color="gray",
               label="Unit circle |L| = 1")

    # LQR exclusion circle centered at (-1, 0): guarantees |1 + L(jω)| >= 1
    ax_ny.plot(-1.0 + np.cos(unit_th), np.sin(unit_th), "--", color="red",
               alpha=0.6, label="LQR exclusion circle (|1 + L| = 1)")
    ax_ny.plot(-1, 0, "rx", markersize=10, markeredgewidth=2,
               label="Critical point (-1, 0)")

    ax_ny.set_xlim(-2.5, 2.5)
    ax_ny.set_ylim(-2.5, 2.5)
    ax_ny.set_aspect("equal")
    ax_ny.set_xlabel("Real Axis")
    ax_ny.set_ylabel("Imaginary Axis")
    ax_ny.set_title("Open-Loop Nyquist Plot of Full-State LQR")
    ax_ny.legend(loc="upper right", fontsize=8.5)
    ax_ny.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_ny.savefig("lqr_nyquist.png", dpi=300, bbox_inches="tight")
    plt.close(fig_ny)
    print("Saved figure to lqr_nyquist.png")
