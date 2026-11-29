"""
core/system.py – MDOF structural system modeling, units, and eigenproblem.
No GUI imports. Pure NumPy and SciPy.
"""

import numpy as np
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Unit system conversion factors
# ---------------------------------------------------------------------------

FORCE_UNITS = {
    'tonf': {'symbol': 'tonf', 'toN': 9806.65},
    'kgf':  {'symbol': 'kgf',  'toN': 9.80665},
    'kN':   {'symbol': 'kN',   'toN': 1000.0},
    'N':    {'symbol': 'N',    'toN': 1.0},
}

LENGTH_UNITS = {
    'm':  {'symbol': 'm',  'toM': 1.0,   'g': 9.80665},
    'cm': {'symbol': 'cm', 'toM': 0.01,  'g': 980.665},
    'mm': {'symbol': 'mm', 'toM': 0.001, 'g': 9806.65},
}


def get_unit_scale(f_unit: str = 'kN', l_unit: str = 'm') -> dict:
    """Return conversion factors and label strings for consistent units."""
    if f_unit not in FORCE_UNITS:
        raise ValueError(f"f_unit must be one of {list(FORCE_UNITS.keys())}")
    if l_unit not in LENGTH_UNITS:
        raise ValueError(f"l_unit must be one of {list(LENGTH_UNITS.keys())}")

    f = FORCE_UNITS[f_unit]
    l = LENGTH_UNITS[l_unit]

    return {
        'f_unit': f_unit,
        'l_unit': l_unit,
        'm_label': f"{f['symbol']}·s²/{l['symbol']}",
        'k_label': f"{f['symbol']}/{l['symbol']}",
        'c_label': f"{f['symbol']}·s/{l['symbol']}",
        'v_label': f"{l['symbol']}/s",
        'a_label': f"{l['symbol']}/s²",
        'g': float(l['g']),
        'to_n': float(f['toN']),
        'to_m': float(l['toM']),
    }


# ---------------------------------------------------------------------------
# Matrix assembly
# ---------------------------------------------------------------------------

def build_matrices(m: list, k: list) -> tuple[np.ndarray, np.ndarray]:
    """Assemble diagonal mass M and tridiagonal shear-building stiffness K."""
    m_arr = np.asarray(m, dtype=float)
    k_arr = np.asarray(k, dtype=float)

    if m_arr.ndim != 1 or k_arr.ndim != 1:
        raise ValueError("Mass and stiffness inputs must be 1D sequences.")

    ndof = m_arr.size
    if not (1 <= ndof == k_arr.size <= 5):
        raise ValueError("Degree of freedom must be between 1 and 5, with matching lengths.")

    if not np.all(np.isfinite(m_arr)) or np.any(m_arr <= 0.0):
        raise ValueError("Physical constraint violated: all story masses must be strictly positive (m > 0).")
    if not np.all(np.isfinite(k_arr)) or np.any(k_arr < 0.0):
        raise ValueError("Physical constraint violated: story stiffnesses cannot be negative (k >= 0).")

    M = np.diag(m_arr)
    K = np.zeros((ndof, ndof), dtype=float)

    for i in range(ndof):
        K[i, i] += k_arr[i]
        if i + 1 < ndof:
            K[i, i] += k_arr[i + 1]
            K[i, i + 1] -= k_arr[i + 1]
            K[i + 1, i] -= k_arr[i + 1]

    return M, K


# ---------------------------------------------------------------------------
# Modal analysis
# ---------------------------------------------------------------------------

def solve_modal(M: np.ndarray, K: np.ndarray) -> dict:
    """
    Solve generalized eigenproblem K phi = w^2 M phi.
    Normalizes mode shapes to unit roof displacement (phi[-1, j] = 1.0).
    """
    ndof = M.shape[0]
    eigvals, phi = eigh(K, M)

    # Guard against negative eigenvalues from invalid stiffness while allowing rigid-body zero modes
    tol = 1e-12 * max(1.0, float(np.max(np.abs(eigvals))))
    if np.any(eigvals < -tol):
        raise ValueError("Unstable stiffness matrix: negative eigenvalues detected.")

    w = np.sqrt(np.maximum(eigvals, 0.0))

    # Normalize mode shapes (unit roof displacement: phi[-1, j] = 1.0)
    for j in range(ndof):
        max_comp = float(np.max(np.abs(phi[:, j])))
        roof_val = float(phi[-1, j])

        if abs(roof_val) > 1e-12 * max_comp:
            # Scale mode shape so roof displacement equals +1.0
            phi[:, j] /= roof_val
        elif max_comp > 0.0:
            # Fallback to unit max amplitude if roof has zero participation
            sign_ref = 1.0 if phi[np.argmax(np.abs(phi[:, j])), j] >= 0.0 else -1.0
            phi[:, j] *= (sign_ref / max_comp)

    f = w / (2.0 * np.pi)
    T = np.full(ndof, np.inf, dtype=float)
    np.divide(1.0, f, out=T, where=f > 0.0)

    r = np.ones(ndof, dtype=float)
    total_mass = float(np.sum(np.diag(M)))

    gamma = np.zeros(ndof, dtype=float)
    m_eff = np.zeros(ndof, dtype=float)
    m_pct = np.zeros(ndof, dtype=float)

    for j in range(ndof):
        pj = phi[:, j]
        mj = float(pj @ M @ pj)      # Generalized modal mass M_n
        lj = float(pj @ M @ r)       # Modal excitation factor L_n
        gamma[j] = lj / mj           # Participation factor Gamma_n
        m_eff[j] = (lj * lj) / mj    # Effective modal mass M*_n
        m_pct[j] = (m_eff[j] / total_mass) * 100.0 if total_mass > 0.0 else 0.0

    return {
        'w': w,
        'f': f,
        'T': T,
        'phi': phi,
        'gamma': gamma,
        'm_eff': m_eff,
        'm_pct': m_pct,
    }


# ---------------------------------------------------------------------------
# Damping matrix assembly
# ---------------------------------------------------------------------------

def build_damping(M: np.ndarray, K: np.ndarray, mode: str = 'modal', **kwargs) -> tuple:
    """
    Assemble viscous damping matrix C.
    mode='modal': classical modal damping (constant critical damping ratio zeta_pct).
    mode='rayleigh': C = alpha*M + beta*K using standard presets.
    Returns: (C, modal_zetas_pct, alpha, beta)
    """
    ndof = M.shape[0]
    w = np.asarray(kwargs['w'], dtype=float)
    phi = np.asarray(kwargs['phi'], dtype=float)
    zeta_pct = float(kwargs.get('zeta_pct', kwargs.get('zeta', 5.0)))

    if zeta_pct < 0.0:
        raise ValueError("Physical constraint violated: damping ratio cannot be negative (zeta >= 0).")

    zeta = zeta_pct / 100.0
    mode_str = str(mode).lower()

    if 'modal' in mode_str:
        C = np.zeros((ndof, ndof), dtype=float)
        modal_zetas_pct = np.where(w > 0.0, zeta_pct, 0.0)
        for j in range(ndof):
            if w[j] <= 0.0:
                continue
            pj = phi[:, j]
            mj = float(pj @ M @ pj)
            coeff = (2.0 * zeta * w[j]) / mj
            mpj = M @ pj
            C += coeff * np.outer(mpj, mpj)
        return C, modal_zetas_pct, 0.0, 0.0

    if 'rayleigh' in mode_str:
        preset = str(kwargs.get('rayleigh_preset', kwargs.get('criterion', 'chopra_1_2'))).lower()

        if 'manual' in preset:
            alpha = float(kwargs.get('alpha', 0.25))
            beta = float(kwargs.get('beta', 0.005))
            if alpha < 0.0 or beta < 0.0:
                raise ValueError("Physical constraint violated: Rayleigh coefficients alpha and beta must be >= 0.")
        else:
            pos_w = w[w > 0.0]
            if pos_w.size == 0:
                alpha, beta = 0.0, 0.0
            elif 'wilson' in preset or pos_w.size == 1:
                alpha = 2.0 * zeta * pos_w[0]
                beta = 0.0
            elif 'clough' in preset:
                w1, w2 = pos_w[0], pos_w[-1]
                alpha = zeta * (2.0 * w1 * w2) / (w1 + w2)
                beta = (2.0 * zeta) / (w1 + w2)
            else:  # chopra_1_2
                w1, w2 = pos_w[0], pos_w[1]
                alpha = zeta * (2.0 * w1 * w2) / (w1 + w2)
                beta = (2.0 * zeta) / (w1 + w2)

        C = alpha * M + beta * K

        inv_w = np.zeros_like(w)
        np.divide(alpha, w, out=inv_w, where=w > 0.0)
        modal_zetas_pct = np.where(w > 0.0, 0.5 * (inv_w + beta * w) * 100.0, np.inf)

        return C, modal_zetas_pct, float(alpha), float(beta)

    raise ValueError(f"Unknown damping mode '{mode}'. Use 'modal' or 'rayleigh'.")


# ---------------------------------------------------------------------------
# System builder
# ---------------------------------------------------------------------------

def create_system(
    m: list,
    k: list,
    f_unit: str = 'kN',
    l_unit: str = 'm',
    input_is_weight: bool = False,
    **kwargs
) -> dict:
    """Orchestrate unit scale, matrix assembly, modal analysis, and damping."""
    units = get_unit_scale(f_unit, l_unit)

    m_vals = np.asarray(m, dtype=float)
    if input_is_weight:
        m_vals = m_vals / units['g']

    M, K = build_matrices(m_vals, k)
    modal = solve_modal(M, K)

    damp_kw = dict(kwargs)
    damp_kw.setdefault('w', modal['w'])
    damp_kw.setdefault('phi', modal['phi'])

    C, zeta_modes, alpha, beta = build_damping(M, K, **damp_kw)

    return {
        'M': M,
        'K': K,
        'C': C,
        'modal': modal,
        'units': units,
        'ndof': M.shape[0],
        'zeta_modes': zeta_modes,
        'alpha': alpha,
        'beta': beta,
    }