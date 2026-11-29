#!/usr/bin/env python
"""
run_cli.py – Standalone CLI verification for Ollin Calli core backend.
Imports ONLY from core/ (zero GUI dependencies).
"""

import sys
import os
import numpy as np

# Ensure package root is in sys.path
_this_dir = os.path.dirname(os.path.abspath(__file__))
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

from core.system import create_system, get_unit_scale
from core.loads import generate_load, get_force_matrix
from core.solvers import run_analysis, compute_frf


def _section(title: str, width: int = 76) -> None:
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def _vec(label: str, v, fmt: str = ".4f") -> None:
    s = "  ".join(f"{x:{fmt}}" for x in v)
    print(f"  {label:.<32s} [ {s} ]")


def _mat(label: str, M, fmt: str = ".4f") -> None:
    print(f"  {label}:")
    for i, r in enumerate(M):
        s = "  ".join(f"{x:{fmt}}" for x in r)
        print(f"    Fila {i + 1}: [ {s} ]")


def main():
    # ------------------------------------------------------------------
    # 1. Definición del sistema estructural MDOF (3 GDL)
    # ------------------------------------------------------------------
    _section("1. DEFINICIÓN DEL SISTEMA ESTRUCTURAL (3 GDL)")

    m = [12.0, 12.0, 10.0]       # Masas por piso [kN·s²/m]
    k = [1800.0, 1500.0, 1200.0] # Rigideces de entrepiso [kN/m]
    f_unit = 'kN'
    l_unit = 'm'

    sys_dict = create_system(m, k, f_unit=f_unit, l_unit=l_unit,
                             mode='modal', zeta_pct=5.0)

    u = sys_dict['units']
    ndof = sys_dict['ndof']
    print(f"  Grados de libertad (GDL): {ndof}")
    print(f"  Unidades consistentes   : {u['f_unit']} - {u['l_unit']} - s")
    print(f"  Aceleración de gravedad : g = {u['g']:.4f} {u['a_label']}")
    _mat(f"Matriz de masa [M] ({u['m_label']})", sys_dict['M'])
    _mat(f"Matriz de rigidez [K] ({u['k_label']})", sys_dict['K'])
    _mat(f"Matriz de amortiguamiento [C] ({u['c_label']})", sys_dict['C'])

    # ------------------------------------------------------------------
    # 2. Análisis modal y masa modal efectiva
    # ------------------------------------------------------------------
    _section("2. PROPIEDADES MODALES Y MASA PARTICIPANTE")

    modal = sys_dict['modal']
    _vec("Frecuencias circulares ω [rad/s]", modal['w'])
    _vec("Frecuencias naturales f [Hz]", modal['f'])
    _vec("Periodos naturales T [s]", modal['T'])
    _vec("Factores de participación Γ", modal['gamma'])
    _vec(f"Masa efectiva M* ({u['m_label']})", modal['m_eff'])
    _vec("Masa participante modal (%)", modal['m_pct'], fmt=".2f")
    print(f"\n  Masa participante acumulada = {np.sum(modal['m_pct']):.2f} % (debe ser 100.00 %)")

    _mat("Matriz modal [Φ] (columnas normalizadas, techo positivo)", modal['phi'])

    # ------------------------------------------------------------------
    # 3. Caso A: Excitación armónica senoidal sintonizada en resonancia
    # ------------------------------------------------------------------
    f1 = float(modal['f'][0])
    _section(f"3. CASO A: EXCITACIÓN ARMÓNICA (f_exc = f₁ = {f1:.3f} Hz)")

    fs = 100.0
    t_total = 15.0

    load_harm = generate_load('harmonic', fs, t_total, units=u,
                              amp=50.0, f_exc=f1, phase=0.0, duration=12.0)

    print(f"  Tipo de excitación: {load_harm['label']}")
    print(f"  Muestreo          : fs = {fs} Hz  (Δt = {load_harm['dt']:.4f} s, {len(load_harm['t'])} puntos)")
    print(f"  Fuerza pico F₀    : {np.max(np.abs(load_harm['p'])):.2f} {u['f_unit']}")

    res_harm = run_analysis(sys_dict, load_harm, run_newmark=True, run_rk4=True, target='top')

    print("\n  Comparativa de respuesta máxima en azotea (Piso 3):")
    u_fft_max = np.max(np.abs(res_harm['fft']['u'][-1]))
    u_nm_max = np.max(np.abs(res_harm['newmark']['u'][-1]))
    u_rk_max = np.max(np.abs(res_harm['rk4']['u'][-1]))
    print(f"    Desplazamiento máximo FFT/IFFT : {u_fft_max:.6e} {u['l_unit']}")
    print(f"    Desplazamiento máximo Newmark  : {u_nm_max:.6e} {u['l_unit']}")
    print(f"    Desplazamiento máximo RK4      : {u_rk_max:.6e} {u['l_unit']}")
    _vec("Error RMS relativo FFT vs Newmark (%)", res_harm['rms_error_pct'], fmt=".3f")

    # ------------------------------------------------------------------
    # 4. Caso B: Sismo histórico El Centro 1940
    # ------------------------------------------------------------------
    _section("4. CASO B: SISMO HISTÓRICO EL CENTRO 1940")

    load_quake = generate_load('quake', fs, 20.0, units=u,
                               record='el_centro', scale=1.0)

    pga = np.max(np.abs(load_quake['p']))
    print(f"  Tipo de excitación: {load_quake['label']}")
    print(f"  Aceleración pico  : PGA = {pga:.4f} {u['a_label']} ({(pga / u['g']):.3f} g)")

    res_quake = run_analysis(sys_dict, load_quake, run_newmark=True, run_rk4=True)

    print("\n  Comparativa de respuesta máxima en azotea (Piso 3):")
    u_fft_q = np.max(np.abs(res_quake['fft']['u'][-1]))
    u_nm_q = np.max(np.abs(res_quake['newmark']['u'][-1]))
    u_rk_q = np.max(np.abs(res_quake['rk4']['u'][-1]))
    print(f"    Desplazamiento máximo FFT/IFFT : {u_fft_q:.6e} {u['l_unit']}")
    print(f"    Desplazamiento máximo Newmark  : {u_nm_q:.6e} {u['l_unit']}")
    print(f"    Desplazamiento máximo RK4      : {u_rk_q:.6e} {u['l_unit']}")
    _vec("Error RMS relativo FFT vs Newmark (%)", res_quake['rms_error_pct'], fmt=".3f")

    # ------------------------------------------------------------------
    # 5. Verificación de estabilidad Courant de RK4
    # ------------------------------------------------------------------
    _section("5. VERIFICACIÓN DE ESTABILIDAD COURANT (RK4)")
    dt_crit = res_quake['rk4']['dt_crit']
    is_stab = res_quake['rk4']['is_stable']
    print(f"  Paso de integración Δt = {load_quake['dt']:.5f} s")
    print(f"  Límite crítico RK4   = {dt_crit:.5f} s")
    print(f"  Condición Courant    : {'CUMPLE (Estable)' if is_stab else 'SUPERA (Inestable)'}")
    print(f"  Divergencia numérica : {res_quake['rk4']['diverged']}")

    print("\n  ✓ Verificación CLI completada con éxito.")


if __name__ == '__main__':
    main()
