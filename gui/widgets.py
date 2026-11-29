"""
gui/widgets.py – Left-panel 3-tab controls, damping dialog, and summary card.
Localization: 100% Spanish in natural sentence case.
Academic theme: Professional Slate & Navy engineering suite.
"""

import os
import math
from core.loads import get_quake_duration, get_builtin_quake_info, get_csv_quake_info
from PySide6.QtCore import Signal, Qt, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout,
    QTabWidget, QGroupBox, QLabel, QComboBox, QSpinBox,
    QDoubleSpinBox, QCheckBox, QPushButton, QTableWidget,
    QTableWidgetItem, QStackedWidget, QFileDialog, QHeaderView,
    QSizePolicy, QFrame, QDialog, QRadioButton, QButtonGroup,
    QSlider,
)

from gui.theme import (
    CLR_BG, CLR_SURFACE, CLR_CARD, CLR_CARD_ELEVATED, CLR_BORDER, CLR_BORDER_LIGHT,
    CLR_TEXT, CLR_SUBTEXT, CLR_MUTED, CLR_PRIMARY, CLR_SECONDARY, CLR_SUCCESS,
    CLR_ROSE, CLR_INDIGO, CLR_PURPLE, CLR_TEAL,
    CLR_STATUS_STABLE_BG, CLR_STATUS_STABLE_BORDER, CLR_STATUS_STABLE_TEXT,
    CLR_STATUS_ALERT_BG, CLR_STATUS_ALERT_BORDER, CLR_STATUS_ALERT_TEXT,
    CLR_BTN_PRIMARY_BG, CLR_BTN_PRIMARY_HOVER, CLR_BTN_PRIMARY_BORDER,
)


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------

def _double_spin(vmin=0.0, vmax=1e9, value=0.0, decimals=4, step=0.01):
    sb = QDoubleSpinBox()
    sb.setRange(vmin, vmax)
    sb.setDecimals(decimals)
    sb.setSingleStep(step)
    sb.setValue(value)
    return sb


def _combo(items):
    cb = QComboBox()
    cb.addItems(items)
    return cb


# ---------------------------------------------------------------------------
# Modal Damping Configuration Dialog
# ---------------------------------------------------------------------------

class DampingDialog(QDialog):
    """Configuration dialog for classical modal vs. Rayleigh damping."""

    damping_applied = Signal(dict)

    def __init__(self, parent=None, damping_state=None, omegas=None):
        super().__init__(parent)
        self.setWindowTitle("Configuración de amortiguamiento estructural [C]")
        self.resize(500, 440)
        self.setModal(True)
        self.setStyleSheet(f"background-color: {CLR_BG}; color: {CLR_TEXT};")

        self._omegas = omegas if omegas is not None else [5.0, 15.0, 25.0]
        self._cfg = dict(damping_state or {
            'type': 'modal',
            'zeta_pct': 5.0,
            'rayleigh_preset': 'chopra_1_2',
            'alpha': 0.25,
            'beta': 0.005,
        })

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        header = QLabel("Amortiguamiento modal clásico vs. proporcional de Rayleigh")
        header.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px; font-weight: 500;")
        layout.addWidget(header)

        # Mode selection: Radio buttons
        btn_grp = QGroupBox("Modelo de amortiguamiento")
        bg_lay = QVBoxLayout(btn_grp)
        bg_lay.setContentsMargins(10, 12, 10, 10)
        bg_lay.setSpacing(6)

        self._rb_modal = QRadioButton("Modal constante (ζₙ = ζ)")
        self._rb_rayleigh = QRadioButton("Rayleigh [C] = α[M] + β[K]")

        if self._cfg['type'] == 'modal':
            self._rb_modal.setChecked(True)
        else:
            self._rb_rayleigh.setChecked(True)

        bg_lay.addWidget(self._rb_modal)
        bg_lay.addWidget(self._rb_rayleigh)
        layout.addWidget(btn_grp)

        # Panel 1: Modal constante
        self._panel_modal = QFrame()
        self._panel_modal.setStyleSheet(
            f"background-color: {CLR_SURFACE}; border: 1px solid {CLR_BORDER}; border-radius: 6px; padding: 6px;"
        )
        pm_lay = QFormLayout(self._panel_modal)
        pm_lay.setContentsMargins(8, 8, 8, 8)
        pm_lay.setSpacing(8)

        self._sp_modal_zeta = _double_spin(0.0, 50.0, self._cfg['zeta_pct'], 2, 0.5)
        pm_lay.addRow("Amortiguamiento crítico uniforme ζ (%):", self._sp_modal_zeta)

        formula_lbl = QLabel("[C] = [M] · Σ (2·ζ·ωₙ / Mₙ) · {φₙ}{φₙ}ᵀ · [M]")
        formula_lbl.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10px; padding-top: 4px;")
        pm_lay.addRow(formula_lbl)
        layout.addWidget(self._panel_modal)

        # Panel 2: Rayleigh
        self._panel_rayleigh = QFrame()
        self._panel_rayleigh.setStyleSheet(
            f"background-color: {CLR_SURFACE}; border: 1px solid {CLR_BORDER}; border-radius: 6px; padding: 6px;"
        )
        pr_lay = QVBoxLayout(self._panel_rayleigh)
        pr_lay.setContentsMargins(8, 8, 8, 8)
        pr_lay.setSpacing(8)

        pr_lay.addWidget(QLabel("Criterio recomendado para anclaje:"))
        self._cb_preset = _combo([
            "Chopra (anclaje en modos 1 y 2: ω₁, ω₂)",
            "Clough y Penzien (anclaje en modo 1 y último modo: ω₁, ωₙ)",
            "Wilson (proporcional solo a masa: β = 0, anclado en ω₁)",
            "Entrada manual de coeficientes α y β",
        ])
        preset_map = {
            'chopra_1_2': 0,
            'clough_1_n': 1,
            'wilson_mass': 2,
            'manual': 3,
        }
        self._cb_preset.setCurrentIndex(preset_map.get(self._cfg['rayleigh_preset'], 0))
        pr_lay.addWidget(self._cb_preset)

        coeff_lay = QGridLayout()
        coeff_lay.setSpacing(6)
        self._sp_alpha = _double_spin(0.0, 100.0, self._cfg['alpha'], 4, 0.01)
        self._sp_beta = _double_spin(0.0, 10.0, self._cfg['beta'], 5, 0.0005)

        coeff_lay.addWidget(QLabel("Coeficiente α (1/s):"), 0, 0)
        coeff_lay.addWidget(self._sp_alpha, 0, 1)
        coeff_lay.addWidget(QLabel("Coeficiente β (s):"), 1, 0)
        coeff_lay.addWidget(self._sp_beta, 1, 1)
        pr_lay.addLayout(coeff_lay)

        self._lbl_preview = QLabel("Amortiguamiento modal resultante: --")
        self._lbl_preview.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 10px;")
        pr_lay.addWidget(self._lbl_preview)
        layout.addWidget(self._panel_rayleigh)

        # Buttons
        btn_box = QHBoxLayout()
        btn_box.addStretch()
        self._btn_apply = QPushButton("Aplicar y recalcular")
        self._btn_apply.setStyleSheet(f"""
            QPushButton {{
                font-weight: 600; background-color: {CLR_BTN_PRIMARY_BG}; color: #ffffff;
                border: 1px solid {CLR_BTN_PRIMARY_BORDER}; border-radius: 6px; padding: 6px 14px;
            }}
            QPushButton:hover {{
                background-color: {CLR_BTN_PRIMARY_HOVER};
            }}
            QPushButton:pressed {{
                background-color: {CLR_BTN_PRIMARY_BORDER};
            }}
        """)
        self._btn_cancel = QPushButton("Cancelar")
        btn_box.addWidget(self._btn_cancel)
        btn_box.addWidget(self._btn_apply)
        layout.addLayout(btn_box)

        # Wiring
        self._rb_modal.toggled.connect(self._sync_visibility)
        self._rb_rayleigh.toggled.connect(self._sync_visibility)
        self._cb_preset.currentIndexChanged.connect(self._on_preset_changed)
        self._sp_modal_zeta.valueChanged.connect(self._update_preview)
        self._sp_alpha.valueChanged.connect(self._update_preview)
        self._sp_beta.valueChanged.connect(self._update_preview)

        self._btn_apply.clicked.connect(self._on_apply)
        self._btn_cancel.clicked.connect(self.reject)

        self._sync_visibility()
        self._update_preview()

    def set_omegas(self, omegas):
        self._omegas = omegas
        self._update_preview()

    def _sync_visibility(self):
        is_modal = self._rb_modal.isChecked()
        self._panel_modal.setVisible(is_modal)
        self._panel_rayleigh.setVisible(not is_modal)

    def _on_preset_changed(self, idx):
        if idx != 3:  # Not manual
            self._recalculate_rayleigh_from_preset()
        self._update_preview()

    def _recalculate_rayleigh_from_preset(self):
        idx = self._cb_preset.currentIndex()
        zeta = self._sp_modal_zeta.value() / 100.0
        w = self._omegas
        n = len(w)
        w1 = w[0]

        if idx == 2 or n == 1:  # Wilson
            alpha = 2.0 * zeta * w1
            beta = 0.0
        elif idx == 1:  # Clough (1 and n)
            w2 = w[-1]
            alpha = zeta * (2.0 * w1 * w2) / (w1 + w2)
            beta = (2.0 * zeta) / (w1 + w2)
        else:  # Chopra (1 and 2)
            w2 = w[1] if n > 1 else w[0]
            alpha = zeta * (2.0 * w1 * w2) / (w1 + w2)
            beta = (2.0 * zeta) / (w1 + w2)

        self._sp_alpha.blockSignals(True)
        self._sp_beta.blockSignals(True)
        self._sp_alpha.setValue(alpha)
        self._sp_beta.setValue(beta)
        self._sp_alpha.blockSignals(False)
        self._sp_beta.blockSignals(False)

    def _update_preview(self):
        alpha = self._sp_alpha.value()
        beta = self._sp_beta.value()
        parts = []
        for i, w_val in enumerate(self._omegas):
            if w_val > 0:
                zeta_i = 0.5 * (alpha / w_val + beta * w_val) * 100.0
                parts.append(f"ζ{i+1}={zeta_i:.2f}%")
        self._lbl_preview.setText(f"Amortiguamiento modal resultante: {', '.join(parts)}")

    def _on_apply(self):
        preset_keys = ['chopra_1_2', 'clough_1_n', 'wilson_mass', 'manual']
        cfg = {
            'type': 'modal' if self._rb_modal.isChecked() else 'rayleigh',
            'zeta_pct': self._sp_modal_zeta.value(),
            'rayleigh_preset': preset_keys[self._cb_preset.currentIndex()],
            'alpha': self._sp_alpha.value(),
            'beta': self._sp_beta.value(),
        }
        self.damping_applied.emit(cfg)
        self.accept()


# ---------------------------------------------------------------------------
# ControlPanel (Left column 3 tabs + summary card)
# ---------------------------------------------------------------------------

class ControlPanel(QWidget):
    """Left-panel controls with 3 tabs and persistent bottom summary card."""

    run_requested = Signal()
    params_changed = Signal()
    dof_count_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(320)
        self.setMaximumWidth(420)

        # Default dynamic parameters
        self._damping_state = {
            'type': 'modal',
            'zeta_pct': 5.0,
            'rayleigh_preset': 'chopra_1_2',
            'alpha': 0.25,
            'beta': 0.005,
        }
        self._custom_quake_path = ""
        self._custom_quake_data = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self._tabs = QTabWidget()
        self._build_tab_struct()
        self._build_tab_excitation()
        self._build_tab_sensor()
        self._build_tab_solver()
        layout.addWidget(self._tabs, stretch=1)

        # Persistent recalculate button outside tabs (always visible on dashboard)
        self._btn_apply = QPushButton("Aplicar y calcular")
        self._btn_apply.setToolTip("Recalcular respuesta estructural completa")
        self._btn_apply.setStyleSheet(f"""
            QPushButton {{
                background-color: {CLR_BTN_PRIMARY_BG};
                color: #ffffff;
                font-weight: 600;
                font-size: 11px;
                padding: 8px 12px;
                border: 1px solid {CLR_BTN_PRIMARY_BORDER};
                border-radius: 6px;
            }}
            QPushButton:hover {{
                background-color: {CLR_BTN_PRIMARY_HOVER};
                border-color: {CLR_BTN_PRIMARY_BORDER};
            }}
            QPushButton:pressed {{
                background-color: {CLR_BTN_PRIMARY_BORDER};
            }}
        """)
        layout.addWidget(self._btn_apply)

        self._connect_signals()

    # ===================================================================
    # Tab 1: Estructura
    # ===================================================================

    def _build_tab_struct(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        # GDL numeric selector buttons (1-5)
        grp_dof = QGroupBox("Grados de libertad (1–5 GDL)")
        dof_lay = QVBoxLayout(grp_dof)
        dof_lay.setContentsMargins(8, 12, 8, 8)
        dof_lay.setSpacing(6)

        self._dof_count = 3
        self._btn_dof_group = QButtonGroup(self)
        btn_bar = QHBoxLayout()
        btn_bar.setSpacing(4)
        self._dof_buttons = []
        for n in range(1, 6):
            b = QPushButton(str(n))
            b.setCheckable(True)
            if n == 3:
                b.setChecked(True)
            self._btn_dof_group.addButton(b, n)
            self._dof_buttons.append(b)
            btn_bar.addWidget(b)
        dof_lay.addLayout(btn_bar)
        lay.addWidget(grp_dof)

        # Mass & Stiffness Table
        grp_mk = QGroupBox("Propiedades por nivel")
        mk_lay = QVBoxLayout(grp_mk)
        mk_lay.setContentsMargins(8, 12, 8, 8)
        mk_lay.setSpacing(4)
        mk_lay.setAlignment(Qt.AlignmentFlag.AlignTop)

        self._tbl_units_header = QLabel("m [kgf·s²/cm] | k [kgf/cm]")
        self._tbl_units_header.setStyleSheet(f"color: {CLR_MUTED}; font-size: 10px; padding: 0px; margin: 0px;")
        self._tbl_units_header.setFixedHeight(16)
        mk_lay.addWidget(self._tbl_units_header)

        self._tbl_mk = QTableWidget()
        self._tbl_mk.setColumnCount(3)
        self._tbl_mk.setHorizontalHeaderLabels(["Nivel", "Masa mᵢ", "Rigidez kᵢ"])
        self._tbl_mk.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._tbl_mk.horizontalHeader().setFixedHeight(24)
        self._tbl_mk.verticalHeader().setVisible(False)
        self._tbl_mk.verticalHeader().setDefaultSectionSize(24)
        self._tbl_mk.setFixedHeight(148)
        mk_lay.addWidget(self._tbl_mk)
        lay.addWidget(grp_mk)

        self._populate_mk_table(3)

        # Damping section
        grp_damp = QGroupBox("Amortiguamiento estructural")
        damp_lay = QVBoxLayout(grp_damp)
        damp_lay.setContentsMargins(8, 8, 8, 8)
        damp_lay.setSpacing(6)

        modal_row = QHBoxLayout()
        modal_row.setSpacing(6)
        self._rb_dash_modal = QRadioButton("Modal constante (ζₙ = ζ)")
        self._rb_dash_modal.setChecked(True)
        self._sp_zeta = _double_spin(0.0, 50.0, 5.0, 1, 0.5)
        self._sp_zeta.setFixedWidth(72)
        modal_row.addWidget(self._rb_dash_modal, stretch=1)
        modal_row.addWidget(self._sp_zeta)
        modal_row.addWidget(QLabel("%"))
        damp_lay.addLayout(modal_row)

        ray_row = QHBoxLayout()
        ray_row.setSpacing(6)
        self._rb_dash_rayleigh = QRadioButton("Rayleigh [C] = α[M] + β[K]")
        self._btn_open_damping = QPushButton("Opciones...")
        self._btn_open_damping.setToolTip("Configurar criterios y coeficientes α, β de Rayleigh")
        self._btn_open_damping.clicked.connect(self._open_damping_dialog)
        ray_row.addWidget(self._rb_dash_rayleigh, stretch=1)
        ray_row.addWidget(self._btn_open_damping)
        damp_lay.addLayout(ray_row)

        self._lbl_damp_summary = QLabel("Modal constante: ζ = 5.0%")
        self._lbl_damp_summary.setStyleSheet(
            f"background-color: {CLR_BG}; border: 1px solid {CLR_BORDER}; border-radius: 4px; "
            f"padding: 4px 6px; color: {CLR_SUBTEXT}; font-size: 10px;"
        )
        damp_lay.addWidget(self._lbl_damp_summary)
        lay.addWidget(grp_damp)

        lay.addStretch()
        self._tabs.addTab(tab, "Estructura")

    def _populate_mk_table(self, ndof):
        self._tbl_mk.blockSignals(True)
        self._tbl_mk.setRowCount(ndof)
        defaults_m = [29.7655, 27.9307, 39.1437]
        defaults_k = [64851.0, 153722.0, 153722.0]

        for i in range(ndof):
            floor_num = i + 1
            it_lvl = QTableWidgetItem(f"Nivel {floor_num}")
            it_lvl.setFlags(it_lvl.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_lvl.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._tbl_mk.setItem(i, 0, it_lvl)

            m_val = defaults_m[i] if i < len(defaults_m) else 30.0
            it_m = QTableWidgetItem(f"{m_val:.4f}")
            it_m.setTextAlignment(Qt.AlignmentFlag.AlignRight)
            self._tbl_mk.setItem(i, 1, it_m)

            k_val = defaults_k[i] if i < len(defaults_k) else 150000.0
            it_k = QTableWidgetItem(f"{k_val:.2f}")
            it_k.setTextAlignment(Qt.AlignmentFlag.AlignRight)
            self._tbl_mk.setItem(i, 2, it_k)

        self._tbl_mk.blockSignals(False)

    def _open_damping_dialog(self):
        omegas = None
        parent_win = self.window()
        if hasattr(parent_win, '_sys') and parent_win._sys is not None:
            omegas = list(parent_win._sys['modal']['w'])
        dlg = DampingDialog(self, damping_state=self._damping_state, omegas=omegas)
        dlg.damping_applied.connect(self._on_damping_applied)
        dlg.exec()

    def _on_damping_applied(self, cfg):
        self._damping_state = cfg
        self._sp_zeta.blockSignals(True)
        self._sp_zeta.setValue(cfg['zeta_pct'])
        self._sp_zeta.blockSignals(False)

        self._rb_dash_modal.blockSignals(True)
        self._rb_dash_rayleigh.blockSignals(True)
        self._rb_dash_modal.setChecked(cfg['type'] == 'modal')
        self._rb_dash_rayleigh.setChecked(cfg['type'] == 'rayleigh')
        self._rb_dash_modal.blockSignals(False)
        self._rb_dash_rayleigh.blockSignals(False)

        if cfg['type'] == 'modal':
            self._lbl_damp_summary.setText(f"Modal constante: ζ = {cfg['zeta_pct']:.1f}%")
        else:
            self._lbl_damp_summary.setText(f"α = {cfg['alpha']:.4f} 1/s  |  β = {cfg['beta']:.5f} s")

        self.run_requested.emit()

    # ===================================================================
    # Tab 2: Excitación
    # ===================================================================

    def _build_tab_excitation(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        lay.addWidget(QLabel("Tipo de carga dinámica:"))
        self._cb_load_type = _combo([
            "1. Carga armónica senoidal",
            "2. Pulso caja / rectangular",
            "3. Pulso triangular",
            "4. Pulso normal: exp(-a²)",
            "5. Pulso de Ricker: (a² - ½)·exp(-a²)",
            "6. Sismo histórico / acelerograma",
        ])
        lay.addWidget(self._cb_load_type)

        # Node target selector (hidden for seismic)
        self._grp_target = QWidget()
        target_lay = QVBoxLayout(self._grp_target)
        target_lay.setContentsMargins(0, 0, 0, 0)
        target_lay.setSpacing(4)
        target_lay.addWidget(QLabel("Nodo de aplicación de fuerza / excitación:"))
        self._cb_target = QComboBox()
        target_lay.addWidget(self._cb_target)

        # Base excitation nature selector (visible when target is "base")
        self._grp_base_opt = QFrame()
        self._grp_base_opt.setObjectName("grpBaseOpt")
        self._grp_base_opt.setStyleSheet(
            f"#grpBaseOpt {{ background-color: {CLR_BG}; border: 1px solid {CLR_BORDER}; border-radius: 5px; padding: 6px; }}"
        )
        base_opt_lay = QVBoxLayout(self._grp_base_opt)
        base_opt_lay.setContentsMargins(6, 6, 6, 6)
        base_opt_lay.setSpacing(4)
        base_lbl = QLabel("Tipo de excitación en la base:")
        base_lbl.setStyleSheet(f"color: {CLR_TEXT}; font-weight: 700; font-size: 10.5px; background: transparent; border: none;")
        base_opt_lay.addWidget(base_lbl)

        self._cb_base_type = _combo([
            "Aceleración a_g(t) [Pᵢ = -mᵢ · a_g]",
            "Desplazamiento u_g(t) [Pᵢ = -mᵢ · ü_g]",
        ])
        self._cb_base_type.setItemData(0, "accel")
        self._cb_base_type.setItemData(1, "disp")

        base_opt_lay.addWidget(self._cb_base_type)

        target_lay.addWidget(self._grp_base_opt)
        self._grp_base_opt.setVisible(False)

        lay.addWidget(self._grp_target)

        self._rebuild_target_combo(3)

        # Parameter Stacked Widget
        self._stack_params = QStackedWidget()

        # 0. Armónica
        p0 = QWidget()
        fl0 = QFormLayout(p0)
        fl0.setContentsMargins(0, 4, 0, 0)
        fl0.setSpacing(6)
        self._sp_harm_amp = _double_spin(0.01, 1e7, 0.4*981, 2, 5.0)
        self._sp_harm_freq = _double_spin(0.05, 50.0, 1.50, 2, 0.05)
        self._sp_harm_phase = _double_spin(0.0, 360.0, 0.0, 1, 15.0)
        self._sp_harm_dur = _double_spin(0.1, 1000.0, 15.0, 1, 1.0)
        fl0.addRow("Amplitud F₀:", self._sp_harm_amp)
        fl0.addRow("Frecuencia f_exc (Hz):", self._sp_harm_freq)
        fl0.addRow("Fase φ (°):", self._sp_harm_phase)
        fl0.addRow("Duración (s):", self._sp_harm_dur)
        self._stack_params.addWidget(p0)

        # 1. Caja
        p1 = QWidget()
        fl1 = QFormLayout(p1)
        fl1.setContentsMargins(0, 4, 0, 0)
        fl1.setSpacing(6)
        self._sp_box_amp = _double_spin(0.01, 1e7, 50.0, 2, 5.0)
        self._sp_box_t0 = _double_spin(0.0, 1000.0, 1.0, 2, 0.1)
        self._sp_box_td = _double_spin(0.01, 1000.0, 2.0, 2, 0.1)
        fl1.addRow("Amplitud F₀:", self._sp_box_amp)
        fl1.addRow("Tiempo inicio t₀ (s):", self._sp_box_t0)
        fl1.addRow("Duración pulso t_d (s):", self._sp_box_td)
        self._stack_params.addWidget(p1)

        # 2. Triangular
        p2 = QWidget()
        fl2 = QFormLayout(p2)
        fl2.setContentsMargins(0, 4, 0, 0)
        fl2.setSpacing(6)
        self._sp_tri_amp = _double_spin(0.01, 1e7, 50.0, 2, 5.0)
        self._sp_tri_t0 = _double_spin(0.0, 1000.0, 1.0, 2, 0.1)
        self._sp_tri_tp = _double_spin(0.01, 1000.0, 0.5, 2, 0.1)
        self._sp_tri_td = _double_spin(0.02, 1000.0, 2.0, 2, 0.1)
        fl2.addRow("Amplitud pico F₀:", self._sp_tri_amp)
        fl2.addRow("Tiempo inicio t₀ (s):", self._sp_tri_t0)
        fl2.addRow("Tiempo ascenso t_p (s):", self._sp_tri_tp)
        fl2.addRow("Duración total t_d (s):", self._sp_tri_td)
        self._stack_params.addWidget(p2)

        # 3. Pulso normal
        p3 = QWidget()
        lay3 = QVBoxLayout(p3)
        lay3.setContentsMargins(0, 4, 0, 0)
        lay3.setSpacing(6)

        fl3 = QFormLayout()
        fl3.setContentsMargins(0, 2, 0, 0)
        fl3.setSpacing(6)
        self._sp_gauss_amp = _double_spin(0.01, 1e7, 50.0, 2, 5.0)
        self._sp_gauss_ts = _double_spin(0.0, 1000.0, 1.0, 2, 0.1)
        self._sp_gauss_tp = _double_spin(0.01, 1000.0, 0.50, 3, 0.05)
        self._sp_gauss_t0 = self._sp_gauss_ts
        self._sp_gauss_sigma = self._sp_gauss_tp

        fl3.addRow("Amplitud pico F₀:", self._sp_gauss_amp)
        fl3.addRow("Tiempo central t_s (s):", self._sp_gauss_ts)
        fl3.addRow("Periodo caract. t_p (s):", self._sp_gauss_tp)
        lay3.addLayout(fl3)
        self._stack_params.addWidget(p3)

        # 4. Pulso de Ricker
        p4 = QWidget()
        lay4 = QVBoxLayout(p4)
        lay4.setContentsMargins(0, 4, 0, 0)
        lay4.setSpacing(6)

        fl4 = QFormLayout()
        fl4.setContentsMargins(0, 2, 0, 0)
        fl4.setSpacing(6)
        self._sp_ricker_amp = _double_spin(0.01, 1e7, 50.0, 2, 5.0)
        self._sp_ricker_ts = _double_spin(0.0, 1000.0, 1.0, 2, 0.1)
        self._sp_ricker_tp = _double_spin(0.01, 1000.0, 0.50, 3, 0.05)
        self._sp_ricker_fp = _double_spin(0.1, 50.0, 2.0, 2, 0.1)
        self._sp_ricker_t0 = self._sp_ricker_ts

        fl4.addRow("Amplitud pico F₀:", self._sp_ricker_amp)
        fl4.addRow("Tiempo central t_s (s):", self._sp_ricker_ts)
        fl4.addRow("Periodo caract. t_p (s):", self._sp_ricker_tp)
        fl4.addRow("Frecuencia f_p = 1/t_p (Hz):", self._sp_ricker_fp)
        lay4.addLayout(fl4)
        self._stack_params.addWidget(p4)

        def _sync_ricker_from_tp():
            val = self._sp_ricker_tp.value()
            if val > 1e-6:
                self._sp_ricker_fp.blockSignals(True)
                self._sp_ricker_fp.setValue(round(1.0 / val, 2))
                self._sp_ricker_fp.blockSignals(False)

        def _sync_ricker_from_fp():
            val = self._sp_ricker_fp.value()
            if val > 1e-6:
                self._sp_ricker_tp.blockSignals(True)
                self._sp_ricker_tp.setValue(round(1.0 / val, 3))
                self._sp_ricker_tp.blockSignals(False)

        self._sp_ricker_tp.valueChanged.connect(_sync_ricker_from_tp)
        self._sp_ricker_fp.valueChanged.connect(_sync_ricker_from_fp)

        # 5. Sismo
        p5 = QWidget()
        p5_lay = QVBoxLayout(p5)
        p5_lay.setContentsMargins(0, 4, 0, 0)
        p5_lay.setSpacing(6)

        grp_quake = QGroupBox("Parámetros del acelerograma")
        fl5 = QVBoxLayout(grp_quake)
        fl5.setContentsMargins(8, 12, 8, 8)
        fl5.setSpacing(6)

        fl5.addWidget(QLabel("Registro sísmico:"))
        self._cb_quake_rec = _combo([
            "El Centro 1940 NS (0.35g)",
            "México SCT 1985 EW (T≈2.0s)",
            "Kobe 1995 JMA (0.82g)",
            "Northridge 1994 (0.60g)",
            "Archivo externo (.csv / .txt)...",
        ])
        fl5.addWidget(self._cb_quake_rec)

        form_q = QFormLayout()
        form_q.setContentsMargins(0, 2, 0, 2)
        form_q.setSpacing(6)
        self._sp_quake_scale = _double_spin(0.01, 50.0, 1.0, 2, 0.1)
        self._cb_csv_unit = _combo(["Fracción de g", "Consistente (L/s²)"])
        form_q.addRow("Factor de escala:", self._sp_quake_scale)
        form_q.addRow("Unidades CSV:", self._cb_csv_unit)
        fl5.addLayout(form_q)

        self._btn_upload_quake = QPushButton("+ Subir acelerograma (.csv / .txt)")
        self._btn_upload_quake.clicked.connect(self._on_upload_quake)
        fl5.addWidget(self._btn_upload_quake)

        self._lbl_quake_file = QLabel("Ningún archivo cargado")
        self._lbl_quake_file.setStyleSheet(f"color: {CLR_MUTED}; font-size: 10px; font-style: italic;")
        fl5.addWidget(self._lbl_quake_file)

        p5_lay.addWidget(grp_quake)
        p5_lay.addStretch()

        self._stack_params.addWidget(p5)

        lay.addWidget(self._stack_params)
        lay.addStretch()

        self._tabs.addTab(tab, "Excitación")

    def _rebuild_target_combo(self, ndof):
        cur_target = self._cb_target.currentData() if self._cb_target.count() > 0 else "base"
        self._cb_target.blockSignals(True)
        self._cb_target.clear()
        self._cb_target.addItem(f"Azotea (nivel {ndof})", "top")
        self._cb_target.addItem("Todos los niveles (distribuida)", "all")
        for i in range(ndof - 1, -1, -1):
            self._cb_target.addItem(f"Solo nivel {i + 1}", f"floor_{i + 1}")
        self._cb_target.addItem("Base (apoyo / cimiento)", "base")

        idx = self._cb_target.findData(cur_target)
        if idx >= 0:
            self._cb_target.setCurrentIndex(idx)
        else:
            self._cb_target.setCurrentIndex(0)
        self._cb_target.blockSignals(False)

        self._on_target_changed()

    def _on_target_changed(self, *args):
        target = self._cb_target.currentData()
        is_base = (target == "base")
        if hasattr(self, '_grp_base_opt'):
            self._grp_base_opt.setVisible(is_base)
        self.params_changed.emit()

    def _emit_params_changed(self, *args):
        self.params_changed.emit()

    def _on_upload_quake(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar acelerograma", "", "Archivos de texto (*.csv *.txt *.dat);;Todos (*)"
        )
        if path:
            self._custom_quake_path = path
            self._lbl_quake_file.setText(os.path.basename(path))
            self._cb_quake_rec.blockSignals(True)
            self._cb_quake_rec.setCurrentIndex(4)
            self._cb_quake_rec.blockSignals(False)
            self._sync_quake_sensor()
            self.params_changed.emit()

    # ===================================================================
    # Tab 3: Sensor y solver
    # ===================================================================

    def _build_tab_sensor(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        grp_samp = QGroupBox("Adquisición de sensor")
        s_lay = QVBoxLayout(grp_samp)
        s_lay.setContentsMargins(8, 12, 8, 8)
        s_lay.setSpacing(6)

        fs_row = QHBoxLayout()
        fs_row.addWidget(QLabel("Tasa muestreo fₛ (Hz):"))
        self._sp_fs = _double_spin(10.0, 5000.0, 100.0, 1, 10.0)
        fs_row.addWidget(self._sp_fs)
        s_lay.addLayout(fs_row)

        # Quick preset buttons (highlighted in blue when active)
        btn_fs = QHBoxLayout()
        btn_fs.setSpacing(4)
        self._fs_buttons = {}
        for fsv in [50, 100, 200, 500]:
            b = QPushButton(f"{fsv} Hz")
            b.setCheckable(True)
            b.setChecked(fsv == 100)
            b.clicked.connect(lambda _, v=fsv: self._sp_fs.setValue(v))
            self._fs_buttons[fsv] = b
            btn_fs.addWidget(b)
        s_lay.addLayout(btn_fs)

        tt_row = QHBoxLayout()
        tt_row.addWidget(QLabel("Duración total (s):"))
        self._sp_ttotal = _double_spin(1.0, 300.0, 20.0, 1, 1.0)
        tt_row.addWidget(self._sp_ttotal)
        s_lay.addLayout(tt_row)

        fft_row = QHBoxLayout()
        fft_row.addWidget(QLabel("Ventana N_FFT:"))
        self._cb_nfft = _combo(["512", "1024", "2048", "4096"])
        self._cb_nfft.setCurrentText("2048")
        fft_row.addWidget(self._cb_nfft)
        s_lay.addLayout(fft_row)

        self._chk_zeropad = QCheckBox("Zero-padding (2×)")
        self._chk_zeropad.setChecked(True)
        s_lay.addWidget(self._chk_zeropad)

        self._lbl_sensor_info = QLabel("N = 2000 pts | Δf = 0.049 Hz | f_Nyq = 50 Hz")
        self._lbl_sensor_info.setStyleSheet(
            f"background-color: {CLR_BG}; border: 1px solid {CLR_BORDER}; border-radius: 4px; "
            f"padding: 5px; color: {CLR_SUBTEXT}; font-size: 10px;"
        )
        s_lay.addWidget(self._lbl_sensor_info)
        lay.addWidget(grp_samp)
        lay.addStretch()
        self._tabs.addTab(tab, "Sensor")

    def _build_tab_solver(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        # Numerical comparison group
        grp_comp = QGroupBox("Comparativa numérica")
        c_lay = QVBoxLayout(grp_comp)
        c_lay.setContentsMargins(8, 12, 8, 8)
        c_lay.setSpacing(6)

        self._chk_newmark = QCheckBox("Newmark-β (γ=0.5, β=0.25)")
        self._chk_newmark.setChecked(True)
        c_lay.addWidget(self._chk_newmark)
        lay.addWidget(grp_comp)

        lay.addStretch()
        self._tabs.addTab(tab, "Solver")

    # ===================================================================
    # Summary Card (Bottom)
    # ===================================================================

    def _build_summary_card(self):
        self._summary_frame = QFrame()
        self._summary_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self._summary_frame.setStyleSheet(
            f"background-color: {CLR_SURFACE}; border: 1px solid {CLR_BORDER}; border-radius: 8px; padding: 6px;"
        )

        lay = QVBoxLayout(self._summary_frame)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        top = QHBoxLayout()
        title = QLabel("Métricas clave del sistema")
        title.setStyleSheet(f"font-weight: 600; font-size: 11px; color: {CLR_TEXT};")
        self._lbl_summary_tag = QLabel("Nivel 3")
        self._lbl_summary_tag.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 10px; font-weight: 600;")
        top.addWidget(title)
        top.addStretch()
        top.addWidget(self._lbl_summary_tag)
        lay.addLayout(top)

        grid = QGridLayout()
        grid.setSpacing(6)

        self._card_f1 = QLabel("-- Hz")
        self._card_f1.setStyleSheet(f"font-weight: bold; color: {CLR_TEXT}; font-size: 11px;")
        self._card_t1 = QLabel("T₁ = -- s")
        self._card_t1.setStyleSheet(f"color: {CLR_MUTED}; font-size: 9.5px;")

        self._card_umax = QLabel("--")
        self._card_umax.setStyleSheet(f"font-weight: bold; color: {CLR_TEXT}; font-size: 11px;")
        self._card_umax_unit = QLabel("m")
        self._card_umax_unit.setStyleSheet(f"color: {CLR_MUTED}; font-size: 9.5px;")

        self._card_rms = QLabel("0.00 %")
        self._card_rms.setStyleSheet(f"font-weight: bold; color: {CLR_TEXT}; font-size: 11px;")
        self._card_rms_sub = QLabel("Ref. Newmark")
        self._card_rms_sub.setStyleSheet(f"color: {CLR_MUTED}; font-size: 9.5px;")

        # Subboxes
        def _make_box(t_title, l_main, l_sub):
            f = QFrame()
            f.setStyleSheet(f"background-color: {CLR_BG}; border: 1px solid {CLR_BORDER}; border-radius: 5px; padding: 4px;")
            vl = QVBoxLayout(f)
            vl.setContentsMargins(4, 4, 4, 4)
            vl.setSpacing(2)
            t = QLabel(t_title)
            t.setStyleSheet(f"color: {CLR_MUTED}; font-size: 9px; font-weight: 500;")
            vl.addWidget(t)
            vl.addWidget(l_main)
            vl.addWidget(l_sub)
            return f

        grid.addWidget(_make_box("Frec. fund. f₁", self._card_f1, self._card_t1), 0, 0)
        grid.addWidget(_make_box("Desplaz. máx. u_max", self._card_umax, self._card_umax_unit), 0, 1)
        grid.addWidget(_make_box("Error RMS (FFT/Num)", self._card_rms, self._card_rms_sub), 0, 2)
        lay.addLayout(grid)

    # ===================================================================
    # Wiring & Event Handlers
    # ===================================================================

    def _connect_signals(self):
        # GDL numeric buttons
        self._btn_dof_group.idClicked.connect(self._on_btn_dof_clicked)

        # Damping radio buttons
        self._rb_dash_modal.toggled.connect(self._on_damping_mode_toggled)
        self._rb_dash_rayleigh.toggled.connect(self._on_damping_mode_toggled)

        # Load type combo -> stack
        self._cb_load_type.currentIndexChanged.connect(self._on_load_type_changed)

        # Persistent calculate button
        self._btn_apply.clicked.connect(self.run_requested.emit)

        # Excitation parameters triggers
        self._cb_target.currentIndexChanged.connect(self._on_target_changed)
        self._cb_base_type.currentIndexChanged.connect(self._emit_params_changed)
        self._sp_harm_amp.valueChanged.connect(self._emit_params_changed)
        self._sp_harm_freq.valueChanged.connect(self._emit_params_changed)
        self._sp_harm_phase.valueChanged.connect(self._emit_params_changed)
        self._sp_harm_dur.valueChanged.connect(self._emit_params_changed)

        self._sp_box_amp.valueChanged.connect(self._emit_params_changed)
        self._sp_box_t0.valueChanged.connect(self._emit_params_changed)
        self._sp_box_td.valueChanged.connect(self._emit_params_changed)

        self._sp_tri_amp.valueChanged.connect(self._emit_params_changed)
        self._sp_tri_t0.valueChanged.connect(self._emit_params_changed)
        self._sp_tri_tp.valueChanged.connect(self._emit_params_changed)
        self._sp_tri_td.valueChanged.connect(self._emit_params_changed)

        self._sp_gauss_amp.valueChanged.connect(self._emit_params_changed)
        self._sp_gauss_ts.valueChanged.connect(self._emit_params_changed)
        self._sp_gauss_tp.valueChanged.connect(self._emit_params_changed)

        self._sp_ricker_amp.valueChanged.connect(self._emit_params_changed)
        self._sp_ricker_ts.valueChanged.connect(self._emit_params_changed)
        self._sp_ricker_tp.valueChanged.connect(self._emit_params_changed)
        self._sp_ricker_fp.valueChanged.connect(self._emit_params_changed)

        self._cb_quake_rec.currentIndexChanged.connect(self._on_quake_rec_changed)
        self._sp_quake_scale.valueChanged.connect(self._emit_params_changed)
        self._cb_csv_unit.currentIndexChanged.connect(self._emit_params_changed)

        # Triggers
        self._sp_zeta.valueChanged.connect(self._on_zeta_spin_changed)
        self._sp_fs.valueChanged.connect(self._on_fs_changed)
        self._sp_ttotal.valueChanged.connect(self._emit_params_changed)
        self._cb_nfft.currentIndexChanged.connect(self._emit_params_changed)
        self._chk_zeropad.stateChanged.connect(self._emit_params_changed)
        self._chk_newmark.stateChanged.connect(self._emit_params_changed)
        self._tbl_mk.cellChanged.connect(self._emit_params_changed)

    def set_dof(self, val: int):
        self._dof_count = val
        b = self._btn_dof_group.button(val)
        if b:
            b.setChecked(True)
        self._populate_mk_table(val)
        self._rebuild_target_combo(val)
        self.dof_count_changed.emit(val)
        self.params_changed.emit()

    def _on_btn_dof_clicked(self, val):
        self.set_dof(val)

    def _on_damping_mode_toggled(self):
        is_ray = self._rb_dash_rayleigh.isChecked()
        self._damping_state['type'] = 'rayleigh' if is_ray else 'modal'
        if is_ray:
            if not self._damping_state.get('rayleigh_preset'):
                self._damping_state['rayleigh_preset'] = 'chopra_1_2'
        else:
            self._lbl_damp_summary.setText(f"Modal constante: ζ = {self._damping_state['zeta_pct']:.1f}%")
        self.params_changed.emit()

    def _on_load_type_changed(self, idx):
        self._stack_params.setCurrentIndex(idx)
        self._grp_target.setVisible(idx != 5)
        if idx == 5:
            self._sync_quake_sensor()
        self.params_changed.emit()

    def _sync_quake_sensor(self):
        """Sync sensor sampling rate and total duration from the selected accelerogram CSV."""
        rec_idx = self._cb_quake_rec.currentIndex()
        rec_keys = ['el_centro', 'mexico_sct', 'kobe_1995', 'northridge_1994']
        info = None
        if rec_idx < len(rec_keys):
            info = get_builtin_quake_info(rec_keys[rec_idx])
        elif rec_idx == 4 and self._custom_quake_path and os.path.isfile(self._custom_quake_path):
            try:
                info = get_csv_quake_info(self._custom_quake_path)
            except Exception:
                info = None

        if not info:
            return

        if info.get('fs') is not None:
            fs_val = max(self._sp_fs.minimum(), min(self._sp_fs.maximum(), float(info['fs'])))
            self._sp_fs.blockSignals(True)
            self._sp_fs.setValue(fs_val)
            self._sp_fs.blockSignals(False)
            for fsv, btn in self._fs_buttons.items():
                btn.setChecked(abs(fs_val - fsv) < 1e-3)
            f_max = max(0.05, 0.45 * fs_val)
            self._sp_harm_freq.setMaximum(f_max)
            self._sp_ricker_fp.setMaximum(f_max)

        if info.get('t_total') is not None:
            t_val = float(info['t_total'])
            if t_val > self._sp_ttotal.maximum():
                self._sp_ttotal.setMaximum(math.ceil(t_val))
            t_val = max(self._sp_ttotal.minimum(), t_val)
            self._sp_ttotal.blockSignals(True)
            self._sp_ttotal.setValue(t_val)
            self._sp_ttotal.blockSignals(False)

    def _on_quake_rec_changed(self, idx):
        if self._cb_load_type.currentIndex() == 5:
            self._sync_quake_sensor()
        self._emit_params_changed()

    def _on_zeta_spin_changed(self, val):
        self._damping_state['zeta_pct'] = val
        if self._damping_state['type'] == 'modal':
            self._lbl_damp_summary.setText(f"Modal constante: ζ = {val:.1f}%")
        self.params_changed.emit()

    def _on_fs_changed(self, fs_val: float):
        """Clamp excitation frequencies below Nyquist limit (0.45 * fs) and highlight preset button."""
        for fsv, btn in self._fs_buttons.items():
            btn.setChecked(abs(fs_val - fsv) < 1e-3)
        f_max = max(0.05, 0.45 * fs_val)
        self._sp_harm_freq.setMaximum(f_max)
        self._sp_ricker_fp.setMaximum(f_max)
        self.params_changed.emit()
    # ===================================================================
    # Getters
    # ===================================================================

    def get_dof(self) -> int:
        return self._dof_count

    def get_masses_and_stiffnesses(self) -> tuple[list[float], list[float]]:
        ndof = self.get_dof()
        masses = []
        stiffnesses = []
        for i in range(ndof):
            m_it = self._tbl_mk.item(i, 1)
            k_it = self._tbl_mk.item(i, 2)
            masses.append(float(m_it.text()) if m_it else 10.0)
            stiffnesses.append(float(k_it.text()) if k_it else 1000.0)
        return masses, stiffnesses

    def set_masses_and_stiffnesses(self, masses: list[float], stiffnesses: list[float]):
        ndof = len(masses)
        self._tbl_mk.blockSignals(True)
        self._tbl_mk.setRowCount(ndof)
        for i in range(ndof):
            self._tbl_mk.setItem(i, 0, QTableWidgetItem(f"Nivel {i+1}"))
            self._tbl_mk.setItem(i, 1, QTableWidgetItem(f"{masses[i]:.4f}"))
            self._tbl_mk.setItem(i, 2, QTableWidgetItem(f"{stiffnesses[i]:.4f}"))
        self._tbl_mk.blockSignals(False)

    def get_damping_config(self) -> dict:
        return dict(self._damping_state)

    def get_load_config(self) -> dict:
        idx = self._cb_load_type.currentIndex()
        types = ['harmonic', 'box', 'triangular', 'gaussian', 'ricker', 'quake']
        lt = types[idx]

        target_data = self._cb_target.currentData() if hasattr(self, '_cb_target') else 'top'
        base_type = self._cb_base_type.currentData() if hasattr(self, '_cb_base_type') else 'accel'
        params = {
            'load_type': lt,
            'target': target_data if lt != 'quake' else 'base',
            'base_type': 'accel' if lt == 'quake' else base_type,
        }

        if lt == 'harmonic':
            params['amp'] = self._sp_harm_amp.value()
            params['f_exc'] = self._sp_harm_freq.value()
            params['phase'] = self._sp_harm_phase.value()
            params['duration'] = self._sp_harm_dur.value()
        elif lt == 'box':
            params['amp'] = self._sp_box_amp.value()
            params['t0'] = self._sp_box_t0.value()
            params['td'] = self._sp_box_td.value()
        elif lt == 'triangular':
            params['amp'] = self._sp_tri_amp.value()
            params['t0'] = self._sp_tri_t0.value()
            params['tp'] = self._sp_tri_tp.value()
            params['td'] = self._sp_tri_td.value()
        elif lt == 'gaussian':
            params['amp'] = self._sp_gauss_amp.value()
            params['ts'] = self._sp_gauss_ts.value()
            params['tp'] = self._sp_gauss_tp.value()
            # Retrocompatibilidad
            params['t0'] = self._sp_gauss_ts.value()
            params['sigma'] = self._sp_gauss_tp.value() / (math.pi * math.sqrt(2.0))
        elif lt == 'ricker':
            params['amp'] = self._sp_ricker_amp.value()
            params['ts'] = self._sp_ricker_ts.value()
            params['tp'] = self._sp_ricker_tp.value()
            params['fp'] = self._sp_ricker_fp.value()
            # Retrocompatibilidad
            params['t0'] = self._sp_ricker_ts.value()
        elif lt == 'quake':
            rec_idx = self._cb_quake_rec.currentIndex()
            rec_keys = ['el_centro', 'mexico_sct', 'kobe_1995', 'northridge_1994', 'custom']
            params['record'] = rec_keys[rec_idx]
            params['scale'] = self._sp_quake_scale.value()
            params['csv_unit'] = 'phys' if self._cb_csv_unit.currentIndex() == 1 else 'g'
            if rec_idx == 4 and self._custom_quake_path:
                params['filepath'] = self._custom_quake_path

        return params

    def get_solver_config(self) -> dict:
        return {
            'fs': self._sp_fs.value(),
            't_total': self._sp_ttotal.value(),
            'n_fft': int(self._cb_nfft.currentText()),
            'zero_pad': self._chk_zeropad.isChecked(),
            'run_newmark': self._chk_newmark.isChecked(),
        }

    def update_summary(self, f1: float, t1: float, u_max: float, rms_err_pct: float,
                       node_idx: int, l_unit: str = "m"):
        self._lbl_summary_tag.setText(f"Nivel {node_idx + 1}")
        self._card_f1.setText(f"{f1:.2f} Hz")
        self._card_t1.setText(f"T₁ = {t1:.2f} s")
        self._card_umax.setText(f"{u_max:.2e}")
        self._card_umax_unit.setText(l_unit)
        self._card_rms.setText(f"{rms_err_pct:.2f} %")
        if rms_err_pct < 5.0:
            self._card_rms.setStyleSheet(f"font-weight: bold; color: {CLR_TEXT}; font-size: 11px;")
        else:
            self._card_rms.setStyleSheet(f"font-weight: bold; color: {CLR_ROSE}; font-size: 11px;")

    def update_sensor_info(self, n_pts: int, df: float, fs: float):
        f_nyq = fs / 2.0
        self._lbl_sensor_info.setText(f"N = {n_pts} pts | Δf = {df:.3f} Hz | f_Nyq = {f_nyq:.1f} Hz")
    
    def sync_damping_summary(self, alpha: float, beta: float):
        if self._damping_state['type'] == 'rayleigh':
            self._damping_state['alpha'] = alpha
            self._damping_state['beta'] = beta
            self._lbl_damp_summary.setText(f"α = {alpha:.4f} 1/s  |  β = {beta:.5f} s")
