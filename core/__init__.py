"""
core/__init__.py – Public API for Ollin Calli core backend.
"""

from .system import (
    FORCE_UNITS,
    LENGTH_UNITS,
    get_unit_scale,
    build_matrices,
    solve_modal,
    build_damping,
    create_system,
)
from .loads import (
    build_time_vector,
    generate_load,
    get_quake_duration,
    differentiate_twice,
    get_force_matrix,
)
from .solvers import (
    compute_frf,
    solve_fft,
    solve_newmark,
    run_analysis,
)