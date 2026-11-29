"""
core/loads.py – Time-history excitation generators and spatial force distribution.
No GUI imports. Pure NumPy.
"""

import os
import numpy as np


# ---------------------------------------------------------------------------
# Time vector builder
# ---------------------------------------------------------------------------

def build_time_vector(fs: float, t_total: float) -> tuple[np.ndarray, float]:
    """Return uniform time vector t in [0, t_total] and sampling interval dt."""
    if fs <= 0.0 or not np.isfinite(fs):
        raise ValueError("Sampling frequency fs must be strictly positive.")
    if t_total <= 0.0 or not np.isfinite(t_total):
        raise ValueError("Total duration t_total must be strictly positive.")

    dt = 1.0 / fs
    n_intervals = max(1, int(round(t_total * fs)))
    t = np.arange(n_intervals + 1, dtype=float) * dt
    return t, dt


# ---------------------------------------------------------------------------
# Synthetic historical earthquake records
# ---------------------------------------------------------------------------

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

_QUAKE_CSV_MAP = {
    'el_centro': ('el_centro_1940_ns.csv', 40.0),
    'mexico_sct': ('mexico_sct_1985_ew.csv', 180.0),
    'kobe_1995': ('kobe_1995_jma.csv', 40.0),
    'northridge_1994': ('northridge_1994.csv', 25.0),
}


def _resolve_builtin_quake_csv(record_id: str) -> tuple[str, float]:
    """Return (csv_filename, fallback_duration) for a built-in earthquake record."""
    rid = str(record_id).lower().replace(' ', '_').replace('sct_85', 'mexico_sct')
    for key, (fname, dur) in _QUAKE_CSV_MAP.items():
        if key in rid or (key == 'el_centro' and 'centro' in rid) or \
           (key == 'mexico_sct' and ('sct' in rid or 'mexico' in rid)) or \
           (key == 'kobe_1995' and 'kobe' in rid) or \
           (key == 'northridge_1994' and 'northridge' in rid):
            return fname, dur
    return 'el_centro_1940_ns.csv', 40.0


def _load_builtin_quake(record_id: str, t: np.ndarray) -> np.ndarray:
    """Load a built-in earthquake CSV from data/ and interpolate onto time grid t."""
    csv_file, _ = _resolve_builtin_quake_csv(record_id)
    filepath = os.path.join(_DATA_DIR, csv_file)
    return _load_csv_quake(filepath, t)


def get_csv_quake_info(filepath: str) -> dict:
    """Inspect a CSV/TXT accelerogram file and return {'fs', 't_total', 'n_pts', 'has_time'}."""
    try:
        data = np.loadtxt(filepath, comments='#', delimiter=',')
    except ValueError:
        data = np.loadtxt(filepath, comments='#', delimiter=None)

    if data.ndim == 2 and data.shape[1] >= 2 and len(data) >= 2:
        t_col = data[:, 0]
        t_total = float(t_col[-1] - t_col[0])
        diffs = np.diff(t_col)
        pos_diffs = diffs[diffs > 0]
        dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.02
        fs = round(1.0 / dt, 2) if dt > 0 else 50.0
        if t_total <= 0.0:
            t_total = round(len(data) * dt, 3)
        return {
            'fs': fs,
            't_total': round(t_total, 3),
            'n_pts': int(len(data)),
            'has_time': True,
        }

    n_pts = int(len(data)) if data.ndim == 1 else int(data.shape[0])
    return {
        'fs': None,
        't_total': None,
        'n_pts': n_pts,
        'has_time': False,
    }


def get_builtin_quake_info(record_id: str) -> dict:
    """Return {'fs', 't_total', 'n_pts', 'has_time'} from the built-in earthquake CSV."""
    csv_file, fallback_dur = _resolve_builtin_quake_csv(record_id)
    filepath = os.path.join(_DATA_DIR, csv_file)
    if os.path.isfile(filepath):
        return get_csv_quake_info(filepath)
    return {'fs': 50.0, 't_total': fallback_dur, 'n_pts': int(fallback_dur * 50), 'has_time': True}


def get_quake_duration(record_id: str) -> float:
    """Return the natural duration (seconds) of a built-in earthquake record."""
    _, dur = _resolve_builtin_quake_csv(record_id)
    return dur


def _load_csv_quake(filepath: str, t: np.ndarray) -> np.ndarray:
    """Read a 1- or 2-column CSV/TXT file and interpolate onto time grid t."""
    try:
        data = np.loadtxt(filepath, comments='#', delimiter=',')
    except ValueError:
        data = np.loadtxt(filepath, comments='#', delimiter=None)
    if data.ndim == 1:
        n = len(data)
        t_file = np.linspace(0.0, t[-1], n)
        p_file = data
    else:
        t_file = data[:, 0]
        p_file = data[:, 1]
    return np.interp(t, t_file, p_file, left=0.0, right=0.0)


# ---------------------------------------------------------------------------
# Excitation generation
# ---------------------------------------------------------------------------

def generate_load(load_type: str, fs: float, t_total: float, units: dict = None, **kwargs) -> dict:
    """Generate dynamic excitation time-history in consistent units."""
    t, dt = build_time_vector(fs, t_total)
    lt = str(load_type).lower().strip()
    is_base_accel = False
    is_base_disp = False
    label = load_type

    g_acc = float(units['g']) if units and 'g' in units else 9.80665
    f_nyq = 0.5 * fs

    # 1. Harmonic load
    if lt in ('harmonic', 'armónica', 'armonica'):
        amp = float(kwargs.get('amp', kwargs.get('F0', kwargs.get('amplitude', 50.0))))
        f_exc = float(kwargs.get('f_exc', kwargs.get('fExc', kwargs.get('freq', 1.50))))
        if f_exc >= f_nyq:
            raise ValueError(f"Nyquist aliasing: f_exc ({f_exc:.2f} Hz) must be < fs/2 ({f_nyq:.2f} Hz).")
        phase_deg = float(kwargs.get('phase', 0.0))
        duration = float(kwargs.get('duration', t_total))

        w_exc = 2.0 * np.pi * f_exc
        phase_rad = phase_deg * np.pi / 180.0
        p = np.where(t <= duration, amp * np.sin(w_exc * t + phase_rad), 0.0)
        label = f"Armónica ({f_exc:.2f} Hz)"

    # 2. Box / rectangular pulse
    elif lt in ('box', 'rectangular', 'pulso rectangular'):
        amp = float(kwargs.get('amp', kwargs.get('F0', kwargs.get('amplitude', 50.0))))
        t0 = max(0.0, float(kwargs.get('t0', kwargs.get('t_start', 1.0))))
        td = max(1e-6, float(kwargs.get('td', kwargs.get('duration', 2.0))))
        p = np.where((t >= t0) & (t <= t0 + td), amp, 0.0)
        label = "Pulso rectangular"

    # 3. Triangular pulse
    elif lt in ('triangular', 'pulso triangular'):
        amp = float(kwargs.get('amp', kwargs.get('F0', kwargs.get('amplitude', 50.0))))
        t0 = max(0.0, float(kwargs.get('t0', kwargs.get('t_start', 1.0))))
        td = max(1e-6, float(kwargs.get('td', kwargs.get('duration', 2.0))))
        tp = float(kwargs.get('tp', td / 2.0))
        tp = min(td, max(1e-6, tp))

        t_end = t0 + td
        t_peak = t0 + tp
        p = np.zeros_like(t)

        mask_rise = (t >= t0) & (t <= t_peak)
        p[mask_rise] = amp * ((t[mask_rise] - t0) / (t_peak - t0))

        mask_fall = (t > t_peak) & (t <= t_end)
        if t_end > t_peak:
            p[mask_fall] = amp * (1.0 - (t[mask_fall] - t_peak) / (t_end - t_peak))
        label = "Pulso triangular"

    # 4. Normal / Gaussian impulse: exp(-a^2), a = (pi / tp) * (t - ts)
    elif lt in ('gaussian', 'gaussiana', 'impulso gaussiano', 'normal'):
        amp = float(kwargs.get('amp', kwargs.get('F0', kwargs.get('amplitude', 50.0))))
        ts = float(kwargs.get('ts', kwargs.get('t0', kwargs.get('t_center', 1.0))))
        if 'tp' in kwargs:
            tp = max(1e-4, float(kwargs['tp']))
            a = (np.pi / tp) * (t - ts)
        else:
            sigma = max(1e-4, float(kwargs.get('sigma', 0.25)))
            a = (t - ts) / (np.sqrt(2.0) * sigma)

        p = amp * np.exp(-(a ** 2))
        label = "Pulso normal"

    # 5. Normalized Ricker wavelet: (1 - 2*a^2) * exp(-a^2), peak = +amp at t = ts
    elif lt in ('ricker', 'pulso de ricker'):
        amp = float(kwargs.get('amp', kwargs.get('F0', kwargs.get('amplitude', 50.0))))
        ts = float(kwargs.get('ts', kwargs.get('t0', kwargs.get('t_center', 1.0))))
        if 'tp' in kwargs:
            tp = max(1e-4, float(kwargs['tp']))
            fp = 1.0 / tp
        else:
            fp = max(1e-4, float(kwargs.get('fp', kwargs.get('f_peak', 2.0))))
            tp = 1.0 / fp

        if fp >= f_nyq:
            raise ValueError(f"Nyquist aliasing: Ricker f_p ({fp:.2f} Hz) must be < fs/2 ({f_nyq:.2f} Hz).")

        a = (np.pi / tp) * (t - ts)
        p = amp * (1.0 - 2.0 * (a ** 2)) * np.exp(-(a ** 2))
        label = f"Pulso de Ricker ({fp:.2f} Hz)"

    # 6. Historical earthquake / accelerogram
    elif lt in ('quake', 'seismic', 'sismo'):
        is_base_accel = True
        record = kwargs.get('record', kwargs.get('seismicRecord', kwargs.get('name', 'el_centro')))
        scale = float(kwargs.get('scale', kwargs.get('scaleFactor', 1.0)))
        csv_unit = str(kwargs.get('csv_unit', kwargs.get('customUnit', 'g'))).lower()
        filepath = kwargs.get('filepath', kwargs.get('file_path', ''))

        if filepath and os.path.isfile(filepath):
            ag_raw = _load_csv_quake(filepath, t)
            label = f"Registro: {os.path.basename(filepath)}"
        elif isinstance(record, str) and os.path.isfile(record):
            ag_raw = _load_csv_quake(record, t)
            label = f"Registro: {os.path.basename(record)}"
        else:
            rec_str = str(record).lower()
            ag_raw = _load_builtin_quake(rec_str, t)
            if 'centro' in rec_str:
                label = "El Centro 1940 NS"
            elif 'sct' in rec_str or 'mexico' in rec_str:
                label = "México SCT 1985 EW"
            elif 'kobe' in rec_str:
                label = "Kobe 1995 JMA"
            elif 'northridge' in rec_str:
                label = "Northridge 1994"
            else:
                label = "El Centro 1940 NS"

        if csv_unit == 'phys':
            p = ag_raw * scale
        else:
            p = ag_raw * scale * g_acc

    else:
        raise ValueError(f"Tipo de carga desconocido: '{load_type}'")

    # Guard: seismic records are always base acceleration regardless of hidden UI state
    if lt in ('quake', 'seismic', 'sismo'):
        target = 'base'
        base_type = 'accel'
        is_base_accel = True
        is_base_disp = False
    else:
        target = str(kwargs.get('target', 'top')).lower().strip()
        base_type = str(kwargs.get('base_type', 'accel')).lower().strip()
        if target == 'base':
            if base_type == 'accel':
                is_base_accel = True
                is_base_disp = False
                label += " [Acel. en base]"
            elif base_type == 'disp':
                is_base_accel = False
                is_base_disp = True
                label += " [Desplaz. en base]"
            else:
                raise ValueError(
                    "Invalid base_type for fixed-base shear building: use 'accel' or 'disp'. "
                    "Direct force on a fixed support produces zero structural deformation."
                )

    return {
        't': t,
        'dt': dt,
        'fs': fs,
        'p': p,
        'target': target,
        'base_type': base_type,
        'is_base_accel': is_base_accel,
        'is_base_disp': is_base_disp,
        'label': label,
    }


# ---------------------------------------------------------------------------
# Kinematic differentiation helper
# ---------------------------------------------------------------------------

def differentiate_twice(x: np.ndarray, dt: float) -> np.ndarray:
    """
    Compute second derivative d^2x/dt^2 using padded spectral differentiation
    to suppress boundary Gibbs ringing on non-periodic signals.
    """
    n = len(x)
    pad = max(32, n // 4)
    x_pad = np.pad(x, pad, mode='reflect', reflect_type='odd')
    n_pad = len(x_pad)

    X = np.fft.rfft(x_pad)
    freqs = np.fft.rfftfreq(n_pad, d=dt)
    w = 2.0 * np.pi * freqs
    X_dd = -(w ** 2) * X
    x_dd_pad = np.fft.irfft(X_dd, n=n_pad)

    return x_dd_pad[pad:pad + n]


# ---------------------------------------------------------------------------
# Force matrix distribution across DOFs
# ---------------------------------------------------------------------------

def _parse_floor_index(target_str: str, ndof: int) -> int:
    """Parse 1-based floor string ('floor_2', 'nivel_2', '2') into 0-based index."""
    if any(target_str.startswith(pfx) for pfx in ('floor_', 'nivel_', 'piso_', 'dof_')):
        idx = int(target_str.split('_')[1])
    else:
        idx = int(target_str)
    return max(0, min(ndof - 1, idx - 1))


def get_base_acceleration(load: dict) -> np.ndarray | None:
    """Return ground acceleration vector a_g(t) if base excitation is active, else None."""
    if load.get('is_base_accel', False):
        return load['p']
    if load.get('is_base_disp', False):
        return differentiate_twice(load['p'], load.get('dt', 0.01))
    return None


def get_force_matrix(sys: dict, load: dict, target: str | int = 'top', base_type: str = 'accel') -> np.ndarray:
    """
    Expand scalar excitation into full (ndof, n_steps) force matrix P(t).
    - Base acceleration: P_i = -m_i * a_g(t).
    - Base displacement: P_i = -m_i * d^2 u_g / dt^2.
    - Top: P_N = load['p'].
    - All: P_i = load['p'].
    - Specific floor index (1-based): P_i = load['p'].
    """
    ndof = sys['ndof']
    n_steps = len(load['p'])
    P = np.zeros((ndof, n_steps), dtype=float)
    masses = np.diag(sys['M'])
    dt = load.get('dt', 0.01)

    t_str = str(load.get('target', target)).lower().strip()
    b_type = str(load.get('base_type', base_type)).lower().strip()

    if load.get('is_base_accel', False) or (t_str == 'base' and b_type == 'accel'):
        P = -np.outer(masses, load['p'])
    elif load.get('is_base_disp', False) or (t_str == 'base' and b_type == 'disp'):
        a_g = differentiate_twice(load['p'], dt)
        P = -np.outer(masses, a_g)
    elif t_str == 'base':
        raise ValueError("Unsupported base_type for fixed-base model; use 'accel' or 'disp'.")
    elif t_str in ('top', 'azotea', '-1'):
        P[-1, :] = load['p']
    elif t_str in ('all', 'todos'):
        for i in range(ndof):
            P[i, :] = load['p']
    else:
        try:
            idx_0 = _parse_floor_index(t_str, ndof)
            P[idx_0, :] = load['p']
        except (ValueError, TypeError, IndexError):
            P[-1, :] = load['p']

    return P