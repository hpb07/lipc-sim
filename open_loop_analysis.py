import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import signal

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Georgia", "DejaVu Serif"],
    "axes.unicode_minus": False,

    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.5,
    "legend.loc": "best",
})


# 1. Physical parameters (SI units: kg, m, s, N) -----------------------------

m_c = 1.00       # Cart mass [kg]
m_b = 0.20       # Pendulum bob mass [kg]
m_r = 0.10       # Uniform slender rod mass [kg]
l   = 0.50       # Rod length [m]
b   = 0.10       # Cart viscous friction [N*s/m]
c   = 0.005      # Pivot viscous damping [N*m*s/rad]
g   = 9.81       # Gravitational acceleration [m/s^2]

# Rotational inertia of a uniform slender rod about its center of mass G
I_G = (1.0 / 12.0) * m_r * l**2


# 2. Derived system constants -------------------------------------------------

m_tot = m_c + m_b + m_r
p     = (m_b + 0.5 * m_r) * l
I_tot = m_b * l**2 + 0.25 * m_r * l**2 + I_G

c_1 = 1.0 / (1.0 - (p**2) / (m_tot * I_tot))
c_2 = b / m_tot
c_3 = (p * c) / (m_tot * I_tot)
c_4 = (p**2 * g) / (m_tot * I_tot)
c_5 = (p * b) / (m_tot * I_tot)
c_6 = (p * g) / I_tot
c_7 = -c / I_tot

b_theta = -c_1 * (p / (m_tot * I_tot))


# 3. Linearized state-space matrices: x = [x, x_dot, theta, theta_dot]^T ------

A = np.array([
    [0.0,      1.0,       0.0,      0.0],
    [0.0, -c_1*c_2,  -c_1*c_4,  c_1*c_3],
    [0.0,      0.0,       0.0,      1.0],
    [0.0,  c_1*c_5,   c_1*c_6,  c_1*c_7]
])

B = np.array([
    [0.0],
    [c_1 / m_tot],
    [0.0],
    [b_theta]
])

# Partial-sensor output matrix measuring cart position x and pendulum angle theta
C = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0]
])

D = np.zeros((2, 1))


# 4. Plant equations & integrator (exported for downstream scripts) -----------

def linear_eom(state, u):
    """Linearized state derivative x_dot = Ax + Bu about the upright equilibrium."""
    return (A @ state.reshape(4, 1) + B * u).flatten()


def nonlinear_eom(state, u):
    """Nonlinear cart-pole state derivative solved in coupled mass-matrix form."""
    x, x_dot, th, th_dot = state
    s = np.sin(th)
    co = np.cos(th)

    # M(theta) * [x_ddot; th_ddot] = rhs
    M = np.array([
        [m_tot,   p * co],
        [p * co,  I_tot]
    ])
    rhs = np.array([
        u - b * x_dot + p * s * th_dot**2,
        p * g * s - c * th_dot
    ])
    x_ddot, th_ddot = np.linalg.solve(M, rhs)
    return np.array([x_dot, x_ddot, th_dot, th_ddot])


def rk4_step(f, state, u, dt):
    """Advance state one step using 4th-order Runge-Kutta."""
    k1 = f(state, u)
    k2 = f(state + 0.5 * dt * k1, u)
    k3 = f(state + 0.5 * dt * k2, u)
    k4 = f(state + dt * k3, u)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


if __name__ == "__main__":
    # 5. Open-loop analysis: poles, controllability, observability & RHP zero -

    eigvals, eigvecs = np.linalg.eig(A)

    C_mat = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(4)])
    rank_C = np.linalg.matrix_rank(C_mat)

    O_mat = np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(4)])
    rank_O = np.linalg.matrix_rank(O_mat)

    # Transfer function X(s)/U(s); zero out tiny residuals before trimming leading zeros
    num_x, den_x = signal.ss2tf(A, B, C[0:1, :], D[0:1, :])
    num_x_clean = np.where(np.abs(num_x[0]) > 1e-10, num_x[0], 0.0)
    zeros_x = np.roots(np.trim_zeros(num_x_clean, "f"))

    unstable_pole = np.max(eigvals.real)
    tau_fall = 1.0 / unstable_pole

    print("=== OPEN-LOOP EIGENVALUES (POLES) ===")
    for i, lam in enumerate(eigvals):
        print(f"  p_{i+1} = {lam.real:+.4f} {lam.imag:+.4f}j")
    print(f"Unstable fall time constant (tau_fall = 1/p_unstable): {tau_fall:.4f} s")

    print("\n=== RANK CHECKS ===")
    print(f"  Controllability rank: {rank_C} / 4")
    print(f"  Observability rank:   {rank_O} / 4")

    print("\n=== ZEROS OF X(s)/U(s) ===")
    for i, z in enumerate(zeros_x):
        print(f"  z_{i+1} = {z.real:+.4f} {z.imag:+.4f}j")

    # 6. Open-loop free-fall simulation: linear vs. nonlinear (u = 0) ---------

    dt = 0.005                                       # Integration step [s]
    t_f = 1.0                                        # Simulation length [s]
    t = np.arange(0.0, t_f, dt)
    x0 = np.array([0.0, 0.0, np.deg2rad(2.0), 0.0])  # Initial 2-deg lean

    X_lin = np.zeros((len(t), 4))
    X_nl  = np.zeros((len(t), 4))
    X_lin[0] = x0
    X_nl[0]  = x0

    for k in range(len(t) - 1):
        X_lin[k+1] = rk4_step(linear_eom,    X_lin[k], 0.0, dt)
        X_nl[k+1]  = rk4_step(nonlinear_eom, X_nl[k],  0.0, dt)

    print(f"\n=== FREE-FALL SIMULATION SUMMARY (t = 0 to {t_f:.1f} s, u = 0, θ₀ = 2°) ===")
    print(f"  Final θ_nl:  {np.rad2deg(X_nl[-1, 2]):.2f} deg")
    print(f"  Final θ_lin: {np.rad2deg(X_lin[-1, 2]):.2f} deg")
    print(f"  Final x_nl:  {X_nl[-1, 0]:.4f} m")

    # 6b. Quantify linear vs. nonlinear divergence ----------------------------

    th_nl_deg  = np.rad2deg(X_nl[:, 2])
    th_lin_deg = np.rad2deg(X_lin[:, 2])

    abs_err_deg = np.abs(th_lin_deg - th_nl_deg)
    rel_err_pct = 100.0 * abs_err_deg / np.maximum(np.abs(th_nl_deg), 1e-12)

    print("\n=== LINEAR VS. NONLINEAR DIVERGENCE THRESHOLDS (ANGLE θ) ===")
    for thresh in [1.0, 2.0, 5.0]:
        idx = np.where(abs_err_deg >= thresh)[0]
        if len(idx) > 0:
            i = idx[0]
            print(f"  |Δθ| >= {thresh:3.1f}° at t = {t[i]:.3f} s "
                  f"(θ_nl = {th_nl_deg[i]:5.2f}°, θ_lin = {th_lin_deg[i]:5.2f}°, "
                  f"rel err = {rel_err_pct[i]:.1f}%)")

    for pct in [5.0, 10.0]:
        idx = np.where(rel_err_pct >= pct)[0]
        if len(idx) > 0:
            i = idx[0]
            print(f"  Rel err >= {pct:4.1f}% at t = {t[i]:.3f} s "
                  f"(θ_nl = {th_nl_deg[i]:5.2f}°, |Δθ| = {abs_err_deg[i]:.2f}°)")

    # Check error at the 15° and 30° nonlinear angle landmarks
    for target in [15.0, 30.0]:
        i = np.argmin(np.abs(th_nl_deg - target))
        print(f"  At θ_nl ≈ {target:4.1f}° (t = {t[i]:.3f} s): "
              f"θ_lin = {th_lin_deg[i]:5.2f}°, |Δθ| = {abs_err_deg[i]:.2f}°, "
              f"rel err = {rel_err_pct[i]:.1f}%")

    # 7. Plot & save linear vs. nonlinear divergence --------------------------

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(t, np.rad2deg(X_nl[:, 2]),  label="Nonlinear EOM", linewidth=2)
    ax1.plot(t, np.rad2deg(X_lin[:, 2]), "--", label="Linearized (A, B)", linewidth=2)
    ax1.axhline(15, color="gray", linestyle=":", label="15° small-angle guide")
    ax1.set_ylabel("Angle θ [deg]")
    ax1.set_title("Open-Loop Free Fall (u = 0, θ₀ = 2°): Linear vs. Nonlinear")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(t, X_nl[:, 0],  label="Nonlinear EOM", linewidth=2)
    ax2.plot(t, X_lin[:, 0], "--", label="Linearized (A, B)", linewidth=2)
    ax2.set_ylabel("Cart Position x [m]")
    ax2.set_xlabel("Time [s]")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig("open_loop_free_fall.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved figure to open_loop_free_fall.png")

    # 8. Animate & export GIF: nonlinear vs. linearized cart-pole -------------

    playback_speed = 0.4        # 0.4x real-time for readability
    fps = 25
    frame_skip = max(1, int(round((1.0 / (dt * fps)) * playback_speed)))
    frame_indices = np.arange(0, len(t), frame_skip)

    # Hold the final frame for ~1 second before looping
    hold_frames = int(fps * 1.0)
    frame_indices = np.concatenate([frame_indices, np.full(hold_frames, len(t) - 1)])

    cart_w = 0.16               # Cart width [m]
    cart_h = 0.08               # Cart height [m]

    fig_anim, ax = plt.subplots(figsize=(8, 5.2))
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.62, 0.62)
    ax.set_aspect("equal")
    ax.axhline(0.0, color="black", linewidth=1.2)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Cart Position x [m]")
    ax.set_ylabel("Height [m]")
    ax.set_title(
        f"Open-Loop Free Fall (u = 0, θ₀ = 2°) — {playback_speed:.1f}× Speed",
        pad=22
    )

    nl_cart = plt.Rectangle((0, 0), cart_w, cart_h, fc="#1f77b4", ec="black", zorder=3)
    ax.add_patch(nl_cart)
    nl_rod, = ax.plot([], [], color="#1f77b4", linewidth=3.5, zorder=4, label="Nonlinear EOM")
    nl_bob, = ax.plot([], [], "o", color="#1f77b4", markersize=11, zorder=5)

    lin_cart = plt.Rectangle((0, 0), cart_w, cart_h, fc="#ff7f0e", ec="#d95f02",
                             alpha=0.35, linestyle="--", linewidth=1.5, zorder=2)
    ax.add_patch(lin_cart)
    lin_rod, = ax.plot([], [], "--", color="#ff7f0e", linewidth=2.2, zorder=6, label="Linearized (A, B)")
    lin_bob, = ax.plot([], [], "o", color="#ff7f0e", markersize=8, zorder=7)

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
        x_nl, _, th_nl, _ = X_nl[frame_idx]
        nl_cart.set_xy((x_nl - 0.5 * cart_w, -0.5 * cart_h))
        bob_x_nl = x_nl + l * np.sin(th_nl)
        bob_y_nl = l * np.cos(th_nl)
        nl_rod.set_data([x_nl, bob_x_nl], [0.0, bob_y_nl])
        nl_bob.set_data([bob_x_nl], [bob_y_nl])

        x_lin, _, th_lin, _ = X_lin[frame_idx]
        lin_cart.set_xy((x_lin - 0.5 * cart_w, -0.5 * cart_h))
        bob_x_lin = x_lin + l * np.sin(th_lin)
        bob_y_lin = l * np.cos(th_lin)
        lin_rod.set_data([x_lin, bob_x_lin], [0.0, bob_y_lin])
        lin_bob.set_data([bob_x_lin], [bob_y_lin])

        time_text.set_text(
            f"t = {t[frame_idx]:0.2f} s   |   "
            f"θ_nl = {np.rad2deg(th_nl):5.1f}°   |   "
            f"θ_lin = {np.rad2deg(th_lin):5.1f}°"
        )
        return nl_cart, nl_rod, nl_bob, lin_cart, lin_rod, lin_bob, time_text

    anim = FuncAnimation(fig_anim, update, frames=frame_indices, blit=True)
    anim.save("open_loop_free_fall.gif", writer=PillowWriter(fps=fps))
    plt.close(fig_anim)
    print("Saved animation to open_loop_free_fall.gif")
