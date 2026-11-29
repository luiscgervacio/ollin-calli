"""
core/solvers.py – Frequency-domain (FFT/IFFT), FRF/Impulse, Newmark-beta, and RK4 solvers.
No GUI imports. Pure NumPy and SciPy.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .loads import get_force_matrix, get_base_acceleration, _parse_floor_index


# ---------------------------------------------------------------------------
# Frequency Response Function (FRF) and Impulse Response
# ---------------------------------------------------------------------------

def compute_frf(sys: dict, freqs: np.ndarray, ref_target: str | int = 'top', base_type: str = 'accel') -> dict:
    """
    Compute receptance FRF matrix H(f) and impulse response h(t).
    Solves (-w^2*M + 1j*w*C + K) @ H_k = unit_load_vec for all frequencies.
    """
    M, C, K = sys['M'], sys['C'], sys['K']
    ndof = sys['ndof']
    n_freq = len(freqs)
    df = float(freqs[1] - freqs[0]) if n_freq > 1 else 1.0

    target_str = str(ref_target).lower().strip()
    b_type = str(base_type).lower().strip()
    masses = np.diag(M)

    H = np.zeros((ndof, n_freq), dtype=complex)

    for k in range(n_freq):
        w = 2.0 * np.pi * freqs[k]
        Z = -(w * w) * M + 1j * w * C + K

        if target_str == 'base':
            if b_type == 'accel':
                # P_eff = -M * {1} * a_g(t)
                unit_load = -masses
            elif b_type == 'disp':
                # P_eff = -M * {1} * (-w^2 * U_g) = +w^2 * M * {1} * U_g
                unit_load = (w * w) * masses
            else:
                raise ValueError("Unsupported base_type for fixed-base FRF; use 'accel' or 'disp'.")
        elif target_str in ('all', 'todos'):
            unit_load = np.ones(ndof, dtype=float)
        elif target_str in ('top', 'azotea', '-1'):
            unit_load = np.zeros(ndof, dtype=float)
            unit_load[-1] = 1.0
        else:
            unit_load = np.zeros(ndof, dtype=float)
            try:
                idx_0 = _parse_floor_index(target_str, ndof)
                unit_load[idx_0] = 1.0
            except (ValueError, TypeError, IndexError):
                unit_load[-1] = 1.0

        try:
            H[:, k] = np.linalg.solve(Z, unit_load)
        except np.linalg.LinAlgError:
            H[:, k], *_ = np.linalg.lstsq(Z, unit_load, rcond=None)

    H_mag = np.abs(H)
    H_phase = (np.angle(H) * 180.0) / np.pi

    n_fft = 2 * (n_freq - 1)
    if n_fft > 0 and df > 0.0:
        dt = 1.0 / (n_fft * df)
        h_imp = np.fft.irfft(H, n=n_fft, axis=1) / dt
    else:
        h_imp = np.zeros((ndof, 0), dtype=float)

    return {
        'H': H,
        'H_mag': H_mag,
        'H_phase': H_phase,
        'h_imp': h_imp,
        'freqs': freqs,
        'df': df,
    }


# ---------------------------------------------------------------------------
# Frequency-domain solver (FFT / IFFT)
# ---------------------------------------------------------------------------

def solve_fft(sys: dict, load: dict, n_fft: int = 2048, zero_pad: bool = True, **kwargs) -> dict:
    """
    Solve MDOF dynamics via FFT superposition in frequency domain.
    Uses physics-based zero-padding to eliminate circular wrap-around.
    """
    target = kwargs.get('target', kwargs.get('target_dof', load.get('target', 'top')))
    base_type = kwargs.get('base_type', load.get('base_type', 'accel'))
    P = get_force_matrix(sys, load, target=target, base_type=base_type)
    a_g = get_base_acceleration(load)

    M, C, K = sys['M'], sys['C'], sys['K']
    ndof = sys['ndof']
    n_sig = len(load['t'])
    dt = load['dt']

    # Physics-based zero-padding: pad by ~5 fundamental decay time constants
    # Cap N at 2^18 (262144) to avoid OOM on undamped/near-undamped systems
    w1 = float(sys['modal']['w'][0])
    zeta1 = max(float(sys['zeta_modes'][0]) / 100.0, 1e-4)
    t_decay = (5.0 / (zeta1 * w1)) if (zero_pad and w1 > 0.0) else 0.0
    n_decay = int(np.ceil(t_decay / dt))

    min_len = n_sig + n_decay if zero_pad else n_sig
    N = min(1 << 18, max(n_fft, 1 << int(np.ceil(np.log2(max(min_len, 2))))))
    df = 1.0 / (N * dt)

    freqs = np.fft.rfftfreq(N, d=dt)
    n_freq = len(freqs)
    w_vec = 2.0 * np.pi * freqs

    P_f = np.fft.rfft(P, n=N, axis=1)

    U_f = np.zeros((ndof, n_freq), dtype=complex)
    for k in range(n_freq):
        w = w_vec[k]
        Z = -(w * w) * M + 1j * w * C + K
        try:
            U_f[:, k] = np.linalg.solve(Z, P_f[:, k])
        except np.linalg.LinAlgError:
            U_f[:, k], *_ = np.linalg.lstsq(Z, P_f[:, k], rcond=None)

    V_f = 1j * w_vec[np.newaxis, :] * U_f
    A_f = -(w_vec[np.newaxis, :] ** 2) * U_f

    u = np.fft.irfft(U_f, n=N, axis=1)[:, :n_sig]
    v = np.fft.irfft(V_f, n=N, axis=1)[:, :n_sig]
    a = np.fft.irfft(A_f, n=N, axis=1)[:, :n_sig]
    a_abs = (a + a_g[np.newaxis, :]) if a_g is not None else a.copy()

    p_scalar_fft = np.fft.rfft(load['p'], n=N)
    P_mag = np.abs(p_scalar_fft) * dt
    U_mag = np.abs(U_f) * dt

    frf = compute_frf(sys, freqs, ref_target=target, base_type=base_type)

    return {
        't': load['t'],
        'u': u,
        'v': v,
        'a': a,
        'a_abs': a_abs,
        'freqs': freqs,
        'df': df,
        'P_mag': P_mag,
        'U_mag': U_mag,
        'H_mag': frf['H_mag'],
        'H_phase': frf['H_phase'],
        'h_imp': frf['h_imp'][:, :n_sig],
    }


# ---------------------------------------------------------------------------
# Newmark-beta direct integration
# ---------------------------------------------------------------------------

def solve_newmark(sys: dict, load: dict, gamma: float = 0.5, beta: float = 0.25, **kwargs) -> dict:
    """
    Unconditionally stable Newmark-beta time integration.
    Requires gamma >= 0.5 and beta >= 0.25 * (gamma + 0.5)^2.
    """
    if gamma < 0.5 or beta < 0.25 * (gamma + 0.5) ** 2:
        raise ValueError(
            "Unconditional Newmark stability requires gamma >= 0.5 and beta >= 0.25 * (gamma + 0.5)^2."
        )

    target = kwargs.get('target', kwargs.get('target_dof', load.get('target', 'top')))
    base_type = kwargs.get('base_type', load.get('base_type', 'accel'))
    P = get_force_matrix(sys, load, target=target, base_type=base_type)
    a_g = get_base_acceleration(load)

    M, C, K = sys['M'], sys['C'], sys['K']
    ndof = sys['ndof']
    t = load['t']
    dt = load['dt']
    n_steps = len(t)

    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = (dt / 2.0) * (gamma / beta - 2.0)
    a6 = dt * (1.0 - gamma)
    a7 = gamma * dt

    K_eff = K + a0 * M + a1 * C
    lu, piv = lu_factor(K_eff)

    u = np.zeros((ndof, n_steps), dtype=float)
    v = np.zeros((ndof, n_steps), dtype=float)
    a = np.zeros((ndof, n_steps), dtype=float)

    a[:, 0] = np.linalg.solve(M, P[:, 0])
    diverged = False

    for step in range(n_steps - 1):
        rhs = (P[:, step + 1]
               + M @ (a0 * u[:, step] + a2 * v[:, step] + a3 * a[:, step])
               + C @ (a1 * u[:, step] + a4 * v[:, step] + a5 * a[:, step]))

        u_next = lu_solve((lu, piv), rhs)
        a_next = a0 * (u_next - u[:, step]) - a2 * v[:, step] - a3 * a[:, step]
        v_next = v[:, step] + a6 * a[:, step] + a7 * a_next

        if not np.all(np.isfinite(u_next)):
            diverged = True
            break

        u[:, step + 1] = u_next
        v[:, step + 1] = v_next
        a[:, step + 1] = a_next

    a_abs = (a + a_g[np.newaxis, :]) if a_g is not None else a.copy()

    return {
        't': load['t'],
        'u': u,
        'v': v,
        'a': a,
        'a_abs': a_abs,
        'diverged': diverged,
    }


# ---------------------------------------------------------------------------
# Classical 4th-order Runge-Kutta (RK4) with Courant stability check
# ---------------------------------------------------------------------------

def solve_rk4(sys: dict, load: dict, **kwargs) -> dict:
    """
    Explicit 4th-order Runge-Kutta in 2*ndof state space.
    Performs Courant stability check (dt <= 2.828 / w_max).
    """
    target = kwargs.get('target', kwargs.get('target_dof', load.get('target', 'top')))
    base_type = kwargs.get('base_type', load.get('base_type', 'accel'))
    P = get_force_matrix(sys, load, target=target, base_type=base_type)
    a_g = get_base_acceleration(load)

    M, C, K = sys['M'], sys['C'], sys['K']
    ndof = sys['ndof']
    t = load['t']
    dt = load['dt']
    n_steps = len(t)

    w_max = float(sys['modal']['w'][-1])
    dt_crit = 2.828 / max(w_max, 1e-9)
    is_stable = bool(dt <= dt_crit)

    inv_m = np.diag(1.0 / np.diag(M))

    u = np.zeros((ndof, n_steps), dtype=float)
    v = np.zeros((ndof, n_steps), dtype=float)
    a = np.zeros((ndof, n_steps), dtype=float)

    def eval_accel(u_vec, v_vec, f_vec):
        f_int = C @ v_vec + K @ u_vec
        return inv_m @ (f_vec - f_int)

    a[:, 0] = eval_accel(u[:, 0], v[:, 0], P[:, 0])
    diverged = False

    for step in range(n_steps - 1):
        u_curr = u[:, step]
        v_curr = v[:, step]
        f_curr = P[:, step]
        f_next = P[:, step + 1]
        f_mid = 0.5 * (f_curr + f_next)

        k1_u = v_curr
        k1_v = eval_accel(u_curr, v_curr, f_curr)

        u2 = u_curr + 0.5 * dt * k1_u
        v2 = v_curr + 0.5 * dt * k1_v
        k2_u = v2
        k2_v = eval_accel(u2, v2, f_mid)

        u3 = u_curr + 0.5 * dt * k2_u
        v3 = v_curr + 0.5 * dt * k2_v
        k3_u = v3
        k3_v = eval_accel(u3, v3, f_mid)

        u4 = u_curr + dt * k3_u
        v4 = v_curr + dt * k3_v
        k4_u = v4
        k4_v = eval_accel(u4, v4, f_next)

        u_next = u_curr + (dt / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
        v_next = v_curr + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        if not np.all(np.isfinite(u_next)) or np.max(np.abs(u_next)) > 1e5:
            diverged = True
            u[:, step + 1:] = np.sign(u_next[:, np.newaxis] + 1e-12) * 1e5
            break

        u[:, step + 1] = u_next
        v[:, step + 1] = v_next
        a[:, step + 1] = eval_accel(u_next, v_next, f_next)

    a_abs = (a + a_g[np.newaxis, :]) if a_g is not None else a.copy()

    return {
        't': load['t'],
        'u': u,
        'v': v,
        'a': a,
        'a_abs': a_abs,
        'is_stable': is_stable,
        'diverged': diverged,
        'dt_crit': dt_crit,
    }


# ---------------------------------------------------------------------------
# Master solver wrapper
# ---------------------------------------------------------------------------

def run_analysis(sys: dict, load: dict, run_newmark: bool = True, **kwargs) -> dict:
    """
    Run frequency-domain and time-domain dynamic analysis.
    Computes per-DOF RMS percentage error between FFT and Newmark.
    """
    kwargs.pop('run_rk4', None)
    fft_res = solve_fft(sys, load, **kwargs)
    newmark_res = solve_newmark(sys, load, **kwargs) if run_newmark else None

    ndof = sys['ndof']
    rms_error_pct = np.zeros(ndof, dtype=float)

    if newmark_res is not None:
        for dof in range(ndof):
            diff = fft_res['u'][dof] - newmark_res['u'][dof]
            ref = newmark_res['u'][dof]
            denom = float(np.sum(ref ** 2))
            if denom > 1e-14:
                rms_error_pct[dof] = np.sqrt(np.sum(diff ** 2) / denom) * 100.0
            else:
                rms_error_pct[dof] = 0.0

    return {
        'fft': fft_res,
        'newmark': newmark_res,
        'rms_error_pct': rms_error_pct,
    }