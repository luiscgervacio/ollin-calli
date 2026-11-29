"""
tests/test_benchmarks.py – Analytical & physical verification suite for Ollin Calli.
Run with: python tests/test_benchmarks.py
"""

import numpy as np
from core.system import create_system
from core.loads import generate_load
from core.solvers import solve_fft, solve_newmark, solve_rk4, compute_frf


def run_all_benchmarks():
    # 1. Modal Mass Conservation & Caughey Orthogonality (3-DOF)
    sys_3 = create_system([12.0, 12.0, 10.0], [1800.0, 1500.0, 1200.0], mode='modal', zeta_pct=5.0)
    M, C = sys_3['M'], sys_3['C']
    phi = sys_3['modal']['phi']
    assert np.isclose(np.sum(sys_3['modal']['m_eff']), np.sum(np.diag(M)), rtol=1e-12)
    C_modal = phi.T @ C @ phi
    off_diag = C_modal - np.diag(np.diag(C_modal))
    assert np.max(np.abs(off_diag)) < 1e-10 * np.max(np.abs(C_modal))

    # 2. Static Deflection Benchmark (SDOF)
    m_val, k_val, F0 = 10.0, 1000.0, 100.0
    sys_1 = create_system([m_val], [k_val], mode='modal', zeta_pct=20.0)
    load_step = generate_load('box', fs=200.0, t_total=10.0, amp=F0, t0=0.0, td=10.0, target='top')
    res_nm_stat = solve_newmark(sys_1, load_step, target='top')
    assert np.isclose(res_nm_stat['u'][0, -1], F0 / k_val, rtol=1e-3)

    # 3. Undamped SDOF Step Load DAF = 2.0
    sys_undamp = create_system([m_val], [k_val], mode='modal', zeta_pct=0.0)
    load_step_u = generate_load('box', fs=500.0, t_total=2.0, amp=F0, t0=0.0, td=2.0, target='top')
    res_nm_u = solve_newmark(sys_undamp, load_step_u, target='top')
    res_rk_u = solve_rk4(sys_undamp, load_step_u, target='top')
    assert np.isclose(np.max(res_nm_u['u'][0]) / (F0 / k_val), 2.0, rtol=1e-3)
    assert np.isclose(np.max(res_rk_u['u'][0]) / (F0 / k_val), 2.0, rtol=1e-3)

    # 4. Harmonic Resonance Steady-State Amplitude
    zeta = 0.05
    sys_res = create_system([m_val], [k_val], mode='modal', zeta_pct=zeta * 100.0)
    f_n = float(sys_res['modal']['f'][0])
    load_harm = generate_load('harmonic', fs=200.0, t_total=25.0, amp=F0, f_exc=f_n, duration=25.0, target='top')
    res_fft_h = solve_fft(sys_res, load_harm, target='top')
    res_nm_h = solve_newmark(sys_res, load_harm, target='top')
    u_ss_exact = F0 / (2.0 * zeta * k_val)
    assert np.isclose(np.max(np.abs(res_nm_h['u'][0, -500:])), u_ss_exact, rtol=2e-2)
    assert np.isclose(np.max(np.abs(res_fft_h['u'][0, -500:])), u_ss_exact, rtol=2e-2)

    # 5. Base Acceleration FRF Sign Consistency
    frf_base = compute_frf(sys_1, np.array([0.0]), ref_target='base', base_type='accel')
    assert np.isclose(frf_base['H'][0, 0].real, -m_val / k_val, rtol=1e-12)

    # 6. Normalized Ricker Peak & Quake Guard
    ricker = generate_load('ricker', fs=200.0, t_total=4.0, amp=50.0, ts=2.0, fp=2.0)
    assert np.isclose(np.max(ricker['p']), 50.0, rtol=1e-6)
    quake = generate_load('quake', fs=100.0, t_total=5.0, record='el_centro', base_type='disp')
    assert quake['is_base_accel'] and not quake['is_base_disp']

    print("✓ All 6 structural dynamics benchmarks passed.")


if __name__ == '__main__':
    run_all_benchmarks()