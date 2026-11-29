"""
gui/app_window.py – Main desktop window for Ollin Calli.
"""

import sys
import os
import json
import csv
import numpy as np

from PySide6.QtCore import Qt, QTimer, Slot, QSize, QPointF
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QSplitter, QTabWidget, QVBoxLayout,
    QHBoxLayout, QGridLayout, QFormLayout, QMenuBar, QMenu,
    QFileDialog, QMessageBox, QLabel, QComboBox, QPushButton, QToolButton,
    QSlider, QCheckBox, QTextEdit, QFrame, QApplication,
    QSizePolicy, QGroupBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QButtonGroup, QRadioButton,
)
from PySide6.QtGui import QPalette, QColor, QAction, QFont, QIcon, QPixmap, QPainter, QPen, QBrush, QPolygonF

import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)

from core.system import create_system, get_unit_scale, FORCE_UNITS, LENGTH_UNITS
from core.loads import generate_load
from core.solvers import run_analysis, compute_frf
from gui.theme import (
    CLR_BG, CLR_SURFACE, CLR_CARD, CLR_CARD_ELEVATED, CLR_BORDER, CLR_BORDER_LIGHT,
    CLR_TEXT, CLR_SUBTEXT, CLR_MUTED, CLR_PRIMARY, CLR_SECONDARY, CLR_SUCCESS,
    CLR_ROSE, CLR_INDIGO, CLR_PURPLE, CLR_TEAL,
    CLR_STATUS_STABLE_BG, CLR_STATUS_STABLE_BORDER, CLR_STATUS_STABLE_TEXT,
    CLR_STATUS_ALERT_BG, CLR_STATUS_ALERT_BORDER, CLR_STATUS_ALERT_TEXT,
    CLR_BTN_PRIMARY_BG, CLR_BTN_PRIMARY_HOVER, CLR_BTN_PRIMARY_BORDER,
    APP_STYLESHEET, style_fig, style_axes,
)
from gui.widgets import ControlPanel, DampingDialog

# Aliases for backwards compatibility within file
CLR_CYAN = CLR_PRIMARY
CLR_AMBER = CLR_SECONDARY
CLR_EMERALD = CLR_SUCCESS
_style_fig = style_fig
_style_axes = style_axes


def _combo(items):
    cb = QComboBox()
    cb.addItems(items)
    return cb


def _make_toolstrip_icon(kind: str) -> QIcon:
    """Draw crisp MATLAB-Toolstrip-style 24x24 icons using QPainter."""
    size = 24
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if kind == "play":
        # Classic MATLAB green Play triangle
        p.setPen(QPen(QColor("#2e7d32"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(QBrush(QColor("#77ac30")))
        poly = QPolygonF([QPointF(6.0, 4.0), QPointF(19.5, 12.0), QPointF(6.0, 20.0)])
        p.drawPolygon(poly)
    elif kind == "pause":
        # Classic MATLAB blue Pause bars
        p.setPen(QPen(QColor("#004b87"), 1.3))
        p.setBrush(QBrush(QColor("#0072bd")))
        p.drawRoundedRect(5, 5, 5, 14, 1.0, 1.0)
        p.drawRoundedRect(14, 5, 5, 14, 1.0, 1.0)
    elif kind == "stop":
        # Classic MATLAB burgundy/red Stop square
        p.setPen(QPen(QColor("#7a0e22"), 1.4))
        p.setBrush(QBrush(QColor("#a2142f")))
        p.drawRoundedRect(5, 5, 14, 14, 1.5, 1.5)
    elif kind == "reset":
        # Classic MATLAB blue circular restart arrow
        p.setPen(QPen(QColor("#0072bd"), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(5, 5, 14, 14, 45 * 16, 275 * 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#0072bd")))
        arrow = QPolygonF([QPointF(16.5, 3.5), QPointF(20.5, 8.5), QPointF(14.5, 9.5)])
        p.drawPolygon(arrow)

    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------------------
# Interactive Crosshair Helper
# ---------------------------------------------------------------------------

class Crosshair:
    """Interactive crosshair lines and coordinate readout on Matplotlib canvas."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.enabled = True
        self.lines = {}    # ax -> (vline, hline, text_annot)
        self.twins = {}    # twin_ax -> primary_ax
        self.cid_move = canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.cid_leave = canvas.mpl_connect("axes_leave_event", self._on_axes_leave)

    def register_axes(self, axes_list, twin_pairs=None):
        """
        Register axes for crosshair tracking.
        twin_pairs: list of tuples (primary_ax, twin_ax)
        """
        self.lines = {}
        self.twins = {}
        if twin_pairs:
            for prim, twin in twin_pairs:
                self.twins[twin] = prim

        all_target_axes = list(axes_list)
        if twin_pairs:
            for prim, twin in twin_pairs:
                if twin not in all_target_axes:
                    all_target_axes.append(twin)

        for ax in all_target_axes:
            vl = ax.axvline(x=0, color=CLR_PRIMARY, linestyle="--", linewidth=0.9, alpha=0.85, visible=False)
            hl = ax.axhline(y=0, color=CLR_PRIMARY, linestyle="--", linewidth=0.9, alpha=0.85, visible=False)
            # Position at top-left (0.02, 0.93) to avoid overlapping legends at upper-right
            txt = ax.text(
                0.02, 0.93, "", transform=ax.transAxes,
                color=CLR_TEXT, fontsize=8, fontfamily="Arial", fontweight="bold",
                horizontalalignment="left", verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=CLR_SURFACE, edgecolor=CLR_BORDER, alpha=0.94),
                visible=False
            )
            self.lines[ax] = (vl, hl, txt)

    def _on_mouse_move(self, event):
        if not self.enabled or event.inaxes is None or event.inaxes not in self.lines:
            self._hide_all()
            return

        target_ax = event.inaxes
        x_val = event.xdata
        y_val = event.ydata

        if x_val is None or y_val is None:
            self._hide_all()
            return

        xlabel = target_ax.get_xlabel().lower() if target_ax.get_xlabel() else ""
        ylabel = target_ax.get_ylabel() if target_ax.get_ylabel() else ""

        # Handle twin axis in Tab 3 (receptance & phase)
        if target_ax in self.twins:
            prim_ax = self.twins[target_ax]
            mag_str = ""
            for line in prim_ax.get_lines():
                xd, yd = line.get_xdata(), line.get_ydata()
                if len(xd) > 1 and xd[0] <= x_val <= xd[-1]:
                    y_mag = np.interp(x_val, xd, yd)
                    mag_str = f"|H|={y_mag:.2e} | "
                    break
            badge_text = f"f={x_val:.3f} Hz | {mag_str}φ={y_val:.1f}°"
        elif "tiempo" in xlabel:
            y_fmt = f"{y_val:.3e}" if (abs(y_val) >= 1000 or (abs(y_val) < 0.005 and y_val != 0)) else f"{y_val:.4f}"
            badge_text = f"t={x_val:.3f} s | {ylabel}={y_fmt}" if ylabel else f"t={x_val:.3f} s | y={y_fmt}"
        elif "frecuencia" in xlabel:
            y_fmt = f"{y_val:.3e}" if (abs(y_val) >= 1000 or (abs(y_val) < 0.005 and y_val != 0)) else f"{y_val:.4f}"
            badge_text = f"f={x_val:.3f} Hz | {ylabel}={y_fmt}" if ylabel else f"f={x_val:.3f} Hz | y={y_fmt}"
        else:
            y_fmt = f"{y_val:.3e}" if (abs(y_val) >= 1000 or (abs(y_val) < 0.005 and y_val != 0)) else f"{y_val:.4f}"
            badge_text = f"x={x_val:.3f} | y={y_fmt}"

        for ax, (vl, hl, txt) in self.lines.items():
            if ax == target_ax:
                vl.set_xdata([x_val, x_val])
                hl.set_ydata([y_val, y_val])
                vl.set_visible(True)
                hl.set_visible(True)
                txt.set_text(badge_text)
                txt.set_visible(True)
            else:
                vl.set_visible(False)
                hl.set_visible(False)
                txt.set_visible(False)

        self.canvas.draw_idle()

    def _on_axes_leave(self, event):
        self._hide_all()

    def _hide_all(self):
        changed = False
        for ax, (vl, hl, txt) in self.lines.items():
            if vl.get_visible() or hl.get_visible() or txt.get_visible():
                vl.set_visible(False)
                hl.set_visible(False)
                txt.set_visible(False)
                changed = True
        if changed:
            self.canvas.draw_idle()

    def set_enabled(self, state: bool):
        self.enabled = state
        if not state:
            self._hide_all()


# ---------------------------------------------------------------------------
# MainWindow
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """Main desktop application window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Ollin Calli")
        self.resize(1440, 900)

        # Simulation & UI State
        self._f_unit = 'kgf'
        self._l_unit = 'cm'
        self._auto_convert = True
        self._selected_node = 2       # 0-based index of inspected floor (roof for 3 GDL)
        self._kinematic = 'disp'      # 'disp' | 'vel' | 'acc'
        self._frf_log = False
        self._show_grid = True
        self._show_cursor = True
        self._log_spec = False

        # Results caches
        self._sys = None
        self._load = None
        self._res = None

        # Building animation state
        self._is_playing = True
        self._anim_frame_idx = 0
        self._anim_speed = 1.0
        self._def_scale_mode = 'auto'
        self._clickable_floors = []
        self._hovered_node = None

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)  # ~30 FPS
        self._anim_timer.timeout.connect(self._on_anim_tick)

        # Mode shapes animation state (Tab 5)
        self._is_modal_playing = True
        self._modal_amp_scale = 1.0
        self._modal_phase = 0.0
        self._mode_artists = []
        self._modal_timer = QTimer(self)
        self._modal_timer.setInterval(40)
        self._modal_timer.timeout.connect(self._on_modal_tick)

        # Build UI
        self._apply_theme()
        self._build_menu()
        self._build_ui()

        # Run initial calculation
        self._run_simulation()
        self._anim_timer.start()

        # Open in full screen / maximized
        self.showMaximized()

    # ===================================================================
    # Academic Theme Application
    # ===================================================================

    def closeEvent(self, event):
        self._anim_timer.stop()
        self._modal_timer.stop()
        super().closeEvent(event)

    def _apply_theme(self):
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(CLR_BG))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(CLR_TEXT))
        palette.setColor(QPalette.ColorRole.Base, QColor(CLR_SURFACE))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(CLR_CARD_ELEVATED))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(CLR_SURFACE))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor(CLR_TEXT))
        palette.setColor(QPalette.ColorRole.Text, QColor(CLR_TEXT))
        palette.setColor(QPalette.ColorRole.Button, QColor(CLR_SURFACE))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(CLR_TEXT))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(CLR_PRIMARY))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        self.setPalette(palette)
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.setPalette(palette)
        self.setStyleSheet(APP_STYLESHEET)

    # ===================================================================
    # Menu Bar
    # ===================================================================

    def _build_menu(self):
        mbar = self.menuBar()

        # Archivo
        m_file = mbar.addMenu("Archivo")
        act_reset = QAction("Restablecer modelo base", self)
        act_reset.triggered.connect(self._reset_base_model)
        m_file.addAction(act_reset)
        m_file.addSeparator()

        act_csv = QAction("Exportar series temporales (.csv)", self)
        act_csv.triggered.connect(self._export_csv)
        m_file.addAction(act_csv)

        act_json = QAction("Exportar reporte modal (.json)", self)
        act_json.triggered.connect(self._export_json)
        m_file.addAction(act_json)
        m_file.addSeparator()

        act_exit = QAction("Salir", self)
        act_exit.triggered.connect(self.close)
        m_file.addAction(act_exit)

        # Opciones
        m_opt = mbar.addMenu("Opciones")
        act_damp = QAction("Amortiguamiento Rayleigh / modal...", self)
        act_damp.triggered.connect(self._on_menu_open_damping)
        m_opt.addAction(act_damp)

        act_sensor = QAction("Configuración de sensor y solver...", self)
        act_sensor.triggered.connect(self._on_menu_jump_sensor)
        m_opt.addAction(act_sensor)

        # Ver
        m_view = mbar.addMenu("Ver")
        self._act_grid = QAction("Cuadrícula en gráficas", self, checkable=True)
        self._act_grid.setChecked(True)
        self._act_grid.triggered.connect(self._on_toggle_grid)
        m_view.addAction(self._act_grid)

        self._act_cursor = QAction("Cursores interactivos (crosshair)", self, checkable=True)
        self._act_cursor.setChecked(True)
        self._act_cursor.triggered.connect(self._on_toggle_cursor)
        m_view.addAction(self._act_cursor)

        self._act_log_spec = QAction("Escala logarítmica en espectros", self, checkable=True)
        self._act_log_spec.setChecked(False)
        self._act_log_spec.triggered.connect(self._on_toggle_log_spec)
        m_view.addAction(self._act_log_spec)

    # ===================================================================
    # UI Layout: Header Bar + 3 Columns
    # ===================================================================

    def _build_ui(self):
        root = QWidget()
        v_root = QVBoxLayout(root)
        v_root.setContentsMargins(8, 6, 8, 8)
        v_root.setSpacing(8)

        # 3-Column Splitter (Responsive and proportional on all screens)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(4)

        # Col 1: Left panel
        self._ctrl_panel = ControlPanel(self)
        self._ctrl_panel.setMinimumWidth(320)
        self._ctrl_panel.setMaximumWidth(400)
        self._ctrl_panel.run_requested.connect(self._run_simulation)
        self._ctrl_panel.params_changed.connect(self._run_simulation)
        self._ctrl_panel.dof_count_changed.connect(self._on_dof_count_changed)
        splitter.addWidget(self._ctrl_panel)

        # Col 2: Center 5 tabs
        center_widget = self._build_center_column()
        splitter.addWidget(center_widget)

        # Col 3: Right persistent animation (compact width)
        right_widget = self._build_right_column()
        right_widget.setMinimumWidth(240)
        right_widget.setMaximumWidth(360)
        splitter.addWidget(right_widget)

        # Proportional stretch: Center gets primary, Right stays compact, Left stays stable
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 5)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([340, 1140, 300])

        v_root.addWidget(splitter, stretch=1)

        # Bottom Bar: Key System Metrics (left) + Unit Selectors (right)
        footer_frame = QFrame()
        footer_frame.setObjectName("footerFrame")
        footer_frame.setStyleSheet(f"""
            #footerFrame {{
                background-color: {CLR_SURFACE};
                border: 1px solid {CLR_BORDER};
                border-radius: 6px;
                padding: 4px 10px;
            }}
        """)
        bot_bar = QHBoxLayout(footer_frame)
        bot_bar.setContentsMargins(10, 4, 10, 4)
        bot_bar.setSpacing(14)

        # Key System Metrics strip on the left
        m_lbl = QLabel("Métricas:")
        m_lbl.setStyleSheet(f"font-weight: 700; color: {CLR_TEXT}; font-size: 11px;")
        bot_bar.addWidget(m_lbl)

        self._bot_node_tag = QLabel("Nivel 3")
        self._bot_node_tag.setStyleSheet(f"font-weight: 600; color: {CLR_TEXT}; font-size: 10.5px;")
        bot_bar.addWidget(self._bot_node_tag)

        self._bot_f1 = QLabel("f₁ = -- Hz (T₁ = -- s)")
        self._bot_f1.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10.5px;")
        bot_bar.addWidget(self._bot_f1)

        sep1 = QLabel("|")
        sep1.setStyleSheet(f"color: {CLR_BORDER};")
        bot_bar.addWidget(sep1)

        self._bot_umax = QLabel("u_max = -- cm")
        self._bot_umax.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10.5px;")
        bot_bar.addWidget(self._bot_umax)

        sep2 = QLabel("|")
        sep2.setStyleSheet(f"color: {CLR_BORDER};")
        bot_bar.addWidget(sep2)

        self._bot_rms = QLabel("Error RMS = 0.00 %")
        self._bot_rms.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10.5px;")
        bot_bar.addWidget(self._bot_rms)

        bot_bar.addStretch(1)

        # Units selector box on the right
        u_box = QHBoxLayout()
        u_box.setSpacing(6)
        u_lbl = QLabel("Sistema de unidades:")
        u_lbl.setStyleSheet(f"font-weight: 600; color: {CLR_SUBTEXT}; font-size: 11px;")
        u_box.addWidget(u_lbl)

        u_box.addWidget(QLabel("Fuerza:"))
        self._cb_f_unit = _combo(["tonf", "kgf", "kN", "N"])
        self._cb_f_unit.setCurrentText("kgf")
        self._cb_f_unit.currentIndexChanged.connect(self._on_unit_changed)
        u_box.addWidget(self._cb_f_unit)

        u_box.addWidget(QLabel("Longitud:"))
        self._cb_l_unit = _combo(["m", "cm", "mm"])
        self._cb_l_unit.setCurrentText("cm")
        self._cb_l_unit.currentIndexChanged.connect(self._on_unit_changed)
        u_box.addWidget(self._cb_l_unit)

        self._chk_auto_conv = QCheckBox("Convertir auto")
        self._chk_auto_conv.setChecked(True)
        self._chk_auto_conv.stateChanged.connect(lambda s: setattr(self, '_auto_convert', s == 2))
        u_box.addWidget(self._chk_auto_conv)
        bot_bar.addLayout(u_box)

        v_root.addWidget(footer_frame)
        self.setCentralWidget(root)

    # ===================================================================
    # Center Column (5 Tabs)
    # ===================================================================

    def _build_center_column(self) -> QWidget:
        col = QWidget()
        lay = QVBoxLayout(col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self._center_tabs = QTabWidget()
        lay.addWidget(self._center_tabs)

        # 1. Respuesta dinámica
        self._tab1_w = self._build_tab1()
        self._center_tabs.addTab(self._tab1_w, "1. Respuesta dinámica")

        # 2. Excitación
        self._tab2_w = self._build_tab2()
        self._center_tabs.addTab(self._tab2_w, "2. Excitación")

        # 3. Función de transferencia
        self._tab3_w = self._build_tab3()
        self._center_tabs.addTab(self._tab3_w, "3. Función de transferencia")

        # 4. Comparativa
        self._tab4_w = self._build_tab4()
        self._center_tabs.addTab(self._tab4_w, "4. Comparativa")

        # 5. Modos y frecuencias
        self._tab5_w = self._build_tab5()
        self._center_tabs.addTab(self._tab5_w, "5. Modos y frecuencias")

        self._center_tabs.currentChanged.connect(self._on_main_tab_changed)
        return col

    # ---- Tab 1: Respuesta dinámica ----
    def _build_tab1(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Kinematic selector
        top_lay = QHBoxLayout()
        self._lbl_t1_title = QLabel("Respuesta en el tiempo — Nivel 3")
        self._lbl_t1_title.setStyleSheet(f"font-weight: 600; color: {CLR_TEXT}; font-size: 12px;")
        top_lay.addWidget(self._lbl_t1_title)
        top_lay.addStretch()

        self._btn_kin_disp = QPushButton("Desplaz. u(t)")
        self._btn_kin_disp.setCheckable(True)
        self._btn_kin_disp.setChecked(True)
        self._btn_kin_vel = QPushButton("Veloc. v(t)")
        self._btn_kin_vel.setCheckable(True)
        self._btn_kin_acc = QPushButton("Acel. a(t)")
        self._btn_kin_acc.setCheckable(True)

        self._kin_group = QButtonGroup(self)
        self._kin_group.addButton(self._btn_kin_disp, 0)
        self._kin_group.addButton(self._btn_kin_vel, 1)
        self._kin_group.addButton(self._btn_kin_acc, 2)
        self._kin_group.idClicked.connect(self._on_kinematic_changed)

        top_lay.addWidget(self._btn_kin_disp)
        top_lay.addWidget(self._btn_kin_vel)
        top_lay.addWidget(self._btn_kin_acc)
        top_lay.addSpacing(8)
        top_lay.addWidget(self._create_scale_toggle())
        lay.addLayout(top_lay)

        # Figure with 2 subplots (Time and Frequency)
        self._fig1 = Figure(tight_layout=True)
        _style_fig(self._fig1)
        self._ax1_time = self._fig1.add_subplot(2, 1, 1)
        self._ax1_freq = self._fig1.add_subplot(2, 1, 2)
        _style_axes(self._ax1_time, "Tiempo (s)", "Desplazamiento (m)", "Respuesta temporal")
        _style_axes(self._ax1_freq, "Frecuencia (Hz)", "Amplitud espectral", "Espectro de Fourier |U(f)|")

        self._canvas1 = FigureCanvas(self._fig1)
        self._canvas1.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._crosshair1 = Crosshair(self._canvas1)
        self._toolbar1 = self._make_mpl_toolbar(self._canvas1, w)
        lay.addWidget(self._toolbar1)
        lay.addWidget(self._canvas1, stretch=1)
        return w

    # ---- Tab 2: Excitación ----
    def _build_tab2(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        top_lay = QHBoxLayout()
        self._lbl_t2_title = QLabel("Excitación en el tiempo")
        self._lbl_t2_title.setStyleSheet(f"font-weight: 600; color: {CLR_TEXT}; font-size: 12px;")
        top_lay.addWidget(self._lbl_t2_title)
        top_lay.addStretch()

        self._badge_exc_peak = QLabel("Pico: --")
        self._badge_exc_peak.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10px; background: {CLR_SURFACE}; padding: 3px 8px; border: 1px solid {CLR_BORDER}; border-radius: 4px;")
        self._badge_exc_rms = QLabel("RMS: --")
        self._badge_exc_rms.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10px; background: {CLR_SURFACE}; padding: 3px 8px; border: 1px solid {CLR_BORDER}; border-radius: 4px;")
        self._badge_exc_domf = QLabel("Frec. dom: -- Hz")
        self._badge_exc_domf.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10px; background: {CLR_SURFACE}; padding: 3px 8px; border: 1px solid {CLR_BORDER}; border-radius: 4px;")

        top_lay.addWidget(self._badge_exc_peak)
        top_lay.addWidget(self._badge_exc_rms)
        top_lay.addWidget(self._badge_exc_domf)
        top_lay.addSpacing(8)
        top_lay.addWidget(self._create_scale_toggle())
        lay.addLayout(top_lay)

        self._fig2 = Figure(tight_layout=True)
        _style_fig(self._fig2)
        self._ax2_time = self._fig2.add_subplot(2, 1, 1)
        self._ax2_freq = self._fig2.add_subplot(2, 1, 2)
        _style_axes(self._ax2_time, "Tiempo (s)", "Fuerza / Aceleración", "Historial temporal de excitación")
        _style_axes(self._ax2_freq, "Frecuencia (Hz)", "|P(f)|", "Espectro de Fourier de la excitación")

        self._canvas2 = FigureCanvas(self._fig2)
        self._canvas2.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._crosshair2 = Crosshair(self._canvas2)
        self._toolbar2 = self._make_mpl_toolbar(self._canvas2, w)
        lay.addWidget(self._toolbar2)
        lay.addWidget(self._canvas2, stretch=1)
        return w

    # ---- Tab 3: Función de transferencia ----
    def _build_tab3(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        top_lay = QHBoxLayout()
        self._lbl_t3_title = QLabel("Respuesta impulsiva h(t) y receptancia H(f)")
        self._lbl_t3_title.setStyleSheet(f"font-weight: 600; color: {CLR_TEXT}; font-size: 12px;")
        top_lay.addWidget(self._lbl_t3_title)
        top_lay.addStretch()

        self._badge_daf = QLabel("DAF_max ≈ --")
        self._badge_daf.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10px; font-weight: bold; background: {CLR_SURFACE}; padding: 3px 8px; border: 1px solid {CLR_BORDER}; border-radius: 4px;")
        top_lay.addWidget(self._badge_daf)
        top_lay.addSpacing(8)
        top_lay.addWidget(self._create_scale_toggle())
        lay.addLayout(top_lay)

        self._fig3 = Figure(tight_layout=True)
        _style_fig(self._fig3)
        self._ax3_imp = self._fig3.add_subplot(2, 1, 1)
        self._ax3_mag = self._fig3.add_subplot(2, 1, 2)
        self._ax3_phase = self._ax3_mag.twinx()  # Twin axis for phase phi(f)
        _style_axes(self._ax3_imp, "Tiempo (s)", "h(t)", "Respuesta al impulso unitario h_{i,N}(t)")
        _style_axes(self._ax3_mag, "Frecuencia (Hz)", "|H(f)|", "Receptancia dinámica |H(f)| y fase φ(f)")

        self._canvas3 = FigureCanvas(self._fig3)
        self._canvas3.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._crosshair3 = Crosshair(self._canvas3)
        self._toolbar3 = self._make_mpl_toolbar(self._canvas3, w)
        lay.addWidget(self._toolbar3)
        lay.addWidget(self._canvas3, stretch=1)
        return w

    # ---- Tab 4: Comparativa ----
    def _build_tab4(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Checkboxes for spectral curves
        chk_bar = QHBoxLayout()
        filter_lbl = QLabel("Filtrado espectral: |U(f)| = |H(f)| · |P(f)|")
        filter_lbl.setStyleSheet(f"color: {CLR_SUBTEXT}; font-weight: 500;")
        chk_bar.addWidget(filter_lbl)
        chk_bar.addStretch()

        self._chk_cmp_p = QCheckBox("Entrada |P(f)|")
        self._chk_cmp_p.setChecked(True)
        self._chk_cmp_p.stateChanged.connect(self._update_tab4)
        chk_bar.addWidget(self._chk_cmp_p)

        self._chk_cmp_h = QCheckBox("Transferencia |H(f)|")
        self._chk_cmp_h.setChecked(True)
        self._chk_cmp_h.stateChanged.connect(self._update_tab4)
        chk_bar.addWidget(self._chk_cmp_h)

        self._chk_cmp_u = QCheckBox("Salida |U(f)|")
        self._chk_cmp_u.setChecked(True)
        self._chk_cmp_u.stateChanged.connect(self._update_tab4)
        chk_bar.addWidget(self._chk_cmp_u)
        chk_bar.addSpacing(8)
        chk_bar.addWidget(self._create_scale_toggle())

        lay.addLayout(chk_bar)

        self._fig4 = Figure(tight_layout=True)
        _style_fig(self._fig4)
        self._ax4_time = self._fig4.add_subplot(2, 1, 1)
        self._ax4_freq = self._fig4.add_subplot(2, 1, 2)
        _style_axes(self._ax4_time, "Tiempo (s)", "Normalizado [-1, 1]", "Entrada normalizada vs. respuesta")
        _style_axes(self._ax4_freq, "Frecuencia (Hz)", "Amplitud normalizada [0, 1]", "Superposición espectral normalizada")

        self._canvas4 = FigureCanvas(self._fig4)
        self._canvas4.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._crosshair4 = Crosshair(self._canvas4)
        self._toolbar4 = self._make_mpl_toolbar(self._canvas4, w)
        lay.addWidget(self._toolbar4)
        lay.addWidget(self._canvas4, stretch=1)
        return w

    def _make_mpl_toolbar(self, canvas, parent) -> NavigationToolbar:
        tb = NavigationToolbar(canvas, parent)
        tb.setIconSize(QSize(16, 16))
        tb.setStyleSheet(f"""
            QToolBar {{
                background-color: #f6f6f6;
                border: 1px solid {CLR_BORDER};
                border-radius: 4px;
                spacing: 2px;
                padding: 1px 4px;
            }}
            QToolButton {{
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 3px;
                padding: 2px;
            }}
            QToolButton:hover {{
                background-color: #e5f1fb;
                border: 1px solid #99c8eb;
            }}
            QToolButton:checked {{
                background-color: #dcebf7;
                border: 1px solid {CLR_PRIMARY};
            }}
        """)
        return tb

    # ---- Tab 5: Modos y frecuencias ----
    def _build_tab5(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Top Controls: Amplitude & Play/Pause
        top_bar = QHBoxLayout()
        top_lbl = QLabel("Formas modales naturales {φₙ} — animación lateral")
        top_lbl.setStyleSheet(f"font-weight: 600; color: {CLR_TEXT}; font-size: 11px;")
        top_bar.addWidget(top_lbl)
        top_bar.addStretch()

        top_bar.addWidget(QLabel("Amplitud:"))
        self._slider_modal_amp = QSlider(Qt.Orientation.Horizontal)
        self._slider_modal_amp.setRange(3, 16)
        self._slider_modal_amp.setValue(10)
        self._slider_modal_amp.valueChanged.connect(lambda v: setattr(self, '_modal_amp_scale', v / 10.0))
        top_bar.addWidget(self._slider_modal_amp)

        self._btn_modal_play = QPushButton("Pausar modos")
        self._btn_modal_play.clicked.connect(self._toggle_modal_play)
        top_bar.addWidget(self._btn_modal_play)
        lay.addLayout(top_bar)

        # Top: Mode shapes figure canvas
        self._fig5_modes = Figure(tight_layout=True)
        _style_fig(self._fig5_modes)
        self._canvas5_modes = FigureCanvas(self._fig5_modes)
        self._canvas5_modes.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(self._canvas5_modes, stretch=3)

        # Bottom: Inspector matrices and modal properties (both as tables)
        lbl_bot = QLabel("Información adicional:")
        lbl_bot.setStyleSheet(f"font-weight: 600; color: {CLR_TEXT}; font-size: 11px;")
        lay.addWidget(lbl_bot)
        bottom_split = QHBoxLayout()
        bottom_split.setSpacing(8)

        # Modal Table Group
        modal_grp = QGroupBox("Propiedades modales dinámicas")
        modal_lay = QVBoxLayout(modal_grp)
        modal_lay.setContentsMargins(6, 10, 6, 6)
        self._tbl_modal_props = QTableWidget()
        self._tbl_modal_props.setColumnCount(9)
        self._tbl_modal_props.setHorizontalHeaderLabels([
            "Modo", "ωₙ (rad/s)", "fₙ (Hz)", "Tₙ (s)", "ζₙ (%)", "Γₙ", "M*ₙ", "Masa %", "Acum. %"
        ])
        self._tbl_modal_props.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._tbl_modal_props.verticalHeader().setVisible(False)
        modal_lay.addWidget(self._tbl_modal_props)
        bottom_split.addWidget(modal_grp, stretch=7)

        # Matrix Inspector Table Group
        mat_grp = QGroupBox("Matrices estructurales")
        mat_lay = QVBoxLayout(mat_grp)
        mat_lay.setContentsMargins(6, 10, 6, 6)
        mat_lay.setSpacing(6)

        mat_hdr = QHBoxLayout()
        mat_hdr.addWidget(QLabel("Matriz:"))
        self._cb_matrix_sel = _combo([
            "Masa [M]",
            "Rigidez [K]",
            "Amortiguamiento [C]",
            "Modos [Φ]"
        ])
        self._cb_matrix_sel.currentIndexChanged.connect(self._refresh_matrix_table)
        mat_hdr.addWidget(self._cb_matrix_sel)
        mat_hdr.addStretch()

        self._lbl_mat_unit = QLabel("Unidad: --")
        self._lbl_mat_unit.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 10px;")
        mat_hdr.addWidget(self._lbl_mat_unit)
        mat_lay.addLayout(mat_hdr)

        self._tbl_matrix = QTableWidget()
        self._tbl_matrix.verticalHeader().setVisible(False)
        mat_lay.addWidget(self._tbl_matrix)
        bottom_split.addWidget(mat_grp, stretch=6)

        lay.addLayout(bottom_split, stretch=2)
        return w

    # ===================================================================
    # Right Column: Persistent Building Animation
    # ===================================================================

    def _build_right_column(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("rightAnimPanel")
        panel.setStyleSheet(
            f"#rightAnimPanel {{ background-color: {CLR_SURFACE}; border: 1px solid {CLR_BORDER}; border-radius: 4px; }}"
        )
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        header = QLabel("Animación estructural")
        header.setStyleSheet(f"font-weight: 700; color: {CLR_TEXT}; font-size: 12px;")
        lay.addWidget(header)

        # MATLAB Toolstrip-style transport bar (Play / Pause / Stop / Reiniciar)
        strip = QFrame()
        strip.setObjectName("animToolstrip")
        strip.setStyleSheet(f"""
            #animToolstrip {{
                background-color: #f6f6f6;
                border: 1px solid {CLR_BORDER};
                border-radius: 5px;
            }}
            QToolButton {{
                background-color: transparent;
                color: {CLR_TEXT};
                border: 1px solid transparent;
                border-radius: 4px;
                padding: 4px 6px;
                font-family: "Arial", "Helvetica", sans-serif;
                font-size: 10.5px;
                font-weight: 500;
            }}
            QToolButton:hover {{
                background-color: #e5f1fb;
                border: 1px solid #99c8eb;
            }}
            QToolButton:pressed {{
                background-color: #cce4f7;
                border: 1px solid {CLR_PRIMARY};
            }}
            QToolButton:checked {{
                background-color: #dcebf7;
                border: 1px solid {CLR_PRIMARY};
                font-weight: 700;
            }}
        """)
        btn_row = QHBoxLayout(strip)
        btn_row.setContentsMargins(4, 4, 4, 4)
        btn_row.setSpacing(4)

        def _make_strip_btn(text: str, icon_kind: str, tip: str, checkable: bool = False) -> QToolButton:
            b = QToolButton()
            b.setText(text)
            b.setIcon(_make_toolstrip_icon(icon_kind))
            b.setIconSize(QSize(22, 22))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.setCheckable(checkable)
            b.setToolTip(tip)
            return b

        self._btn_play = _make_strip_btn("Play", "play", "Reproducir animación", checkable=True)
        self._btn_play.setChecked(True)
        self._btn_play.clicked.connect(self._play_anim)

        self._btn_pause = _make_strip_btn("Pause", "pause", "Pausar en el instante actual", checkable=True)
        self._btn_pause.clicked.connect(self._pause_anim)

        self._btn_stop = _make_strip_btn("Stop", "stop", "Detener y volver a t = 0")
        self._btn_stop.clicked.connect(self._stop_anim)

        self._btn_reset = _make_strip_btn("Reiniciar", "reset", "Reiniciar reproducción desde t = 0")
        self._btn_reset.clicked.connect(self._reset_anim)

        btn_row.addWidget(self._btn_play)
        btn_row.addWidget(self._btn_pause)
        btn_row.addWidget(self._btn_stop)
        btn_row.addWidget(self._btn_reset)
        lay.addWidget(strip)

        # Scrubber
        t_row = QHBoxLayout()
        t_row.addWidget(QLabel("Línea de tiempo:"))
        t_row.addStretch()
        self._lbl_time_val = QLabel("0.00 / 20.0 s")
        self._lbl_time_val.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10px; font-weight: bold;")
        t_row.addWidget(self._lbl_time_val)
        lay.addLayout(t_row)

        self._slider_time = QSlider(Qt.Orientation.Horizontal)
        self._slider_time.setRange(0, 1000)
        self._slider_time.setValue(0)
        self._slider_time.valueChanged.connect(self._on_scrubber_moved)
        lay.addWidget(self._slider_time)

        # Speed and Def Scale
        ctrl_grid = QGridLayout()
        ctrl_grid.setSpacing(6)
        ctrl_grid.addWidget(QLabel("Velocidad:"), 0, 0)
        self._cb_speed = _combo(["0.2x", "0.5x", "1.0x", "1.5x", "2.0x", "2.5x"])
        self._cb_speed.setCurrentText("1.0x")
        self._cb_speed.currentIndexChanged.connect(self._on_speed_changed)
        ctrl_grid.addWidget(self._cb_speed, 0, 1)

        ctrl_grid.addWidget(QLabel("Escala def.:"), 1, 0)
        self._cb_scale = _combo(["Auto", "1x", "5x", "10x", "25x", "50x"])
        self._cb_scale.setCurrentText("Auto")
        self._cb_scale.currentIndexChanged.connect(self._on_scale_mode_changed)
        ctrl_grid.addWidget(self._cb_scale, 1, 1)
        lay.addLayout(ctrl_grid)

        # Level Selector (ComboBox + clickable canvas)
        lvl_row = QHBoxLayout()
        lvl_row.setSpacing(6)
        lvl_row.addWidget(QLabel("Nivel inspeccionado:"))
        self._cb_level_sel = QComboBox()
        self._cb_level_sel.currentIndexChanged.connect(self._on_level_combo_changed)
        lvl_row.addWidget(self._cb_level_sel, stretch=1)
        lay.addLayout(lvl_row)

        # Animation overlay toggles (Arrows & Displacement Labels)
        chk_anim_row = QHBoxLayout()
        chk_anim_row.setSpacing(10)
        self._chk_anim_arrows = QCheckBox("Flechas")
        self._chk_anim_arrows.setChecked(True)
        self._chk_anim_arrows.stateChanged.connect(self._draw_building_frame)
        self._chk_anim_labels = QCheckBox("Etiquetas uᵢ")
        self._chk_anim_labels.setChecked(True)
        self._chk_anim_labels.stateChanged.connect(self._draw_building_frame)
        chk_anim_row.addWidget(self._chk_anim_arrows)
        chk_anim_row.addWidget(self._chk_anim_labels)
        chk_anim_row.addStretch()
        lay.addLayout(chk_anim_row)

        # Canvas for Shear Building (no tight_layout so axes box never shifts/zooms)
        self._fig_bldg = Figure()
        _style_fig(self._fig_bldg)
        self._fig_bldg.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.03)
        self._ax_bldg = self._fig_bldg.add_subplot(1, 1, 1)
        _style_axes(self._ax_bldg)
        self._canvas_bldg = FigureCanvas(self._fig_bldg)
        self._canvas_bldg.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._canvas_bldg.mpl_connect("button_press_event", self._on_building_canvas_click)
        self._canvas_bldg.mpl_connect("motion_notify_event", self._on_building_canvas_hover)
        self._canvas_bldg.mpl_connect("axes_leave_event", self._on_building_canvas_leave)
        lay.addWidget(self._canvas_bldg, stretch=1)

        note = QLabel("-- Posición indeformada inicial (guía)")
        note.setStyleSheet(f"color: {CLR_MUTED}; font-size: 9px; background: transparent; border: none;")
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(note)

        return panel

    # ===================================================================
    # Dynamic Simulation Workflow
    # ===================================================================

    @Slot()
    def _run_simulation(self):
        """Assemble system, generate load, solve, and refresh views."""
        try:
            masses, stiffnesses = self._ctrl_panel.get_masses_and_stiffnesses()
            ndof = len(masses)
            damp_cfg = self._ctrl_panel.get_damping_config()
            load_cfg = self._ctrl_panel.get_load_config()
            solver_cfg = self._ctrl_panel.get_solver_config()

            # Ensure valid selected node
            if self._selected_node >= ndof:
                self._selected_node = ndof - 1

            # 1. System creation
            self._sys = create_system(
                masses, stiffnesses,
                f_unit=self._f_unit, l_unit=self._l_unit,
                mode=damp_cfg['type'],
                zeta_pct=damp_cfg['zeta_pct'],
                rayleigh_preset=damp_cfg['rayleigh_preset'],
                alpha=damp_cfg['alpha'],
                beta=damp_cfg['beta'],
            )

            self._ctrl_panel.sync_damping_summary(self._sys['alpha'], self._sys['beta'])

            # 2. Excitation generation
            self._load = generate_load(
                fs=solver_cfg['fs'],
                t_total=solver_cfg['t_total'],
                units=self._sys['units'],
                **load_cfg
            )

            # 3. Solver execution
            self._res = run_analysis(
                self._sys, self._load,
                run_newmark=solver_cfg['run_newmark'],
                n_fft=solver_cfg['n_fft'],
                zero_pad=solver_cfg['zero_pad'],
                target=load_cfg.get('target', 'top'),
                base_type=load_cfg.get('base_type', 'accel'),
            )

            # 4. Synchronize UI indicators
            f1 = float(self._sys['modal']['f'][0])
            t1 = float(self._sys['modal']['T'][0])
            u_max = float(np.max(np.abs(self._res['fft']['u'][self._selected_node])))
            rms_err = float(self._res['rms_error_pct'][self._selected_node])
            self._update_bottom_metrics(f1, t1, u_max, rms_err, self._selected_node, self._l_unit)

            self._ctrl_panel.update_sensor_info(
                len(self._load['t']), self._res['fft']['df'], solver_cfg['fs']
            )

            self._rebuild_quick_node_buttons(ndof)

            # 5. Redraw all plots
            self._update_all_tabs()
            self._draw_building_frame()

        except Exception as e:
            QMessageBox.critical(self, "Error en el análisis dinámico", f"Ocurrió un error al resolver el modelo:\n{str(e)}")

    def _on_dof_count_changed(self, ndof):
        if self._selected_node >= ndof:
            self._selected_node = ndof - 1

    def _rebuild_quick_node_buttons(self, ndof):
        self._cb_level_sel.blockSignals(True)
        self._cb_level_sel.clear()
        for i in range(ndof):
            suffix = " (Azotea)" if i == ndof - 1 else ""
            self._cb_level_sel.addItem(f"Nivel {i + 1}{suffix}", i)
        if 0 <= self._selected_node < ndof:
            self._cb_level_sel.setCurrentIndex(self._selected_node)
        self._cb_level_sel.blockSignals(False)

    def _on_level_combo_changed(self, idx):
        if idx >= 0:
            self._select_node(idx)

    def _select_node(self, idx):
        self._selected_node = idx

        # Sync level selector combo
        if hasattr(self, '_cb_level_sel') and 0 <= idx < self._cb_level_sel.count():
            self._cb_level_sel.blockSignals(True)
            self._cb_level_sel.setCurrentIndex(idx)
            self._cb_level_sel.blockSignals(False)

        # Update summary card
        if self._sys and self._res:
            f1 = float(self._sys['modal']['f'][0])
            t1 = float(self._sys['modal']['T'][0])
            u_max = float(np.max(np.abs(self._res['fft']['u'][self._selected_node])))
            rms_err = float(self._res['rms_error_pct'][self._selected_node])
            self._update_bottom_metrics(f1, t1, u_max, rms_err, self._selected_node, self._l_unit)

        self._update_all_tabs()
        self._draw_building_frame()

    def _update_bottom_metrics(self, f1: float, t1: float, u_max: float, rms_err_pct: float,
                               node_idx: int, l_unit: str = "cm"):
        self._bot_node_tag.setText(f"Nivel {node_idx + 1}")
        self._bot_f1.setText(f"f₁ = {f1:.2f} Hz (T₁ = {t1:.2f} s)")
        self._bot_umax.setText(f"u_max = {u_max:.2e} {l_unit}")
        self._bot_rms.setText(f"Error RMS = {rms_err_pct:.2f} %")
        if rms_err_pct < 5.0:
            self._bot_rms.setStyleSheet(f"color: {CLR_TEXT}; font-size: 10.5px;")
        else:
            self._bot_rms.setStyleSheet(f"color: {CLR_ROSE}; font-weight: 600; font-size: 10.5px;")

    # ===================================================================
    # Visualizations Updates across 5 Tabs
    # ===================================================================

    def _update_all_tabs(self):
        # Update tabs 1 to 4 to guarantee all time and frequency plots & crosshairs are fresh
        self._update_tab1()
        self._update_tab2()
        self._update_tab3()
        self._update_tab4()
        if self._center_tabs.currentIndex() == 4:
            self._update_tab5()

    def _on_main_tab_changed(self, idx):
        if idx == 4:
            self._update_tab5()
            self._modal_timer.start()
        else:
            self._modal_timer.stop()

    def _on_kinematic_changed(self, idx):
        kins = ['disp', 'vel', 'acc']
        self._kinematic = kins[idx]
        self._update_tab1()

    def _create_scale_toggle(self) -> QWidget:
        """Create a clear segmented toggle [Lineal | Log] for spectrum scale selection."""
        if not hasattr(self, '_scale_toggles'):
            self._scale_toggles = []

        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)

        lbl = QLabel("Escala espectro:")
        lbl.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 10.5px; font-weight: 500;")
        lay.addWidget(lbl)

        btn_lin = QPushButton("Lineal")
        btn_lin.setCheckable(True)
        btn_lin.setChecked(not self._log_spec)
        btn_lin.setToolTip("Escala lineal en el eje vertical del espectro")

        btn_log = QPushButton("Log")
        btn_log.setCheckable(True)
        btn_log.setChecked(self._log_spec)
        btn_log.setToolTip("Escala logarítmica en el eje vertical del espectro")

        btn_lin.clicked.connect(lambda: self._set_spec_scale(False))
        btn_log.clicked.connect(lambda: self._set_spec_scale(True))

        lay.addWidget(btn_lin)
        lay.addWidget(btn_log)
        self._scale_toggles.append((btn_lin, btn_log))
        return box

    def _sync_scale_buttons(self):
        for btn_lin, btn_log in getattr(self, '_scale_toggles', []):
            btn_lin.blockSignals(True)
            btn_log.blockSignals(True)
            btn_lin.setChecked(not self._log_spec)
            btn_log.setChecked(self._log_spec)
            btn_lin.blockSignals(False)
            btn_log.blockSignals(False)

    def _set_spec_scale(self, is_log: bool):
        self._log_spec = is_log
        self._frf_log = is_log
        if hasattr(self, '_act_log_spec'):
            self._act_log_spec.blockSignals(True)
            self._act_log_spec.setChecked(is_log)
            self._act_log_spec.blockSignals(False)
        self._sync_scale_buttons()
        self._update_all_tabs()

    def _on_menu_open_damping(self):
        if hasattr(self, '_ctrl_panel'):
            self._ctrl_panel._open_damping_dialog()

    def _on_menu_jump_sensor(self):
        if hasattr(self, '_ctrl_panel'):
            self._ctrl_panel._tabs.setCurrentIndex(2)

    def _on_toggle_grid(self, checked):
        self._show_grid = checked
        self._update_all_tabs()

    def _on_toggle_cursor(self, checked):
        self._show_cursor = checked
        if hasattr(self, '_crosshair1'):
            self._crosshair1.set_enabled(checked)
        if hasattr(self, '_crosshair2'):
            self._crosshair2.set_enabled(checked)
        if hasattr(self, '_crosshair3'):
            self._crosshair3.set_enabled(checked)
        if hasattr(self, '_crosshair4'):
            self._crosshair4.set_enabled(checked)

    def _on_toggle_log_spec(self, checked):
        self._log_spec = checked
        self._frf_log = checked
        self._sync_scale_buttons()
        self._update_all_tabs()

    # ---- TAB 1 RENDER ----
    def _update_tab1(self):
        if self._res is None or self._sys is None:
            return
        node = self._selected_node
        self._lbl_t1_title.setText(f"Respuesta en el tiempo — Nivel {node + 1}")

        t = self._res['fft']['t']
        freqs = self._res['fft']['freqs']
        u_cfg = self._sys['units']

        if self._kinematic == 'disp':
            y_fft = self._res['fft']['u'][node]
            y_nm = self._res['newmark']['u'][node] if self._res['newmark'] is not None else None
            u_label = f"Desplazamiento [{u_cfg['l_unit']}]"
            spec_mag = self._res['fft']['U_mag'][node]
        elif self._kinematic == 'vel':
            y_fft = self._res['fft']['v'][node]
            y_nm = self._res['newmark']['v'][node] if self._res['newmark'] is not None else None
            u_label = f"Velocidad [{u_cfg['v_label']}]"
            spec_mag = (2.0 * np.pi * freqs) * self._res['fft']['U_mag'][node]
        else:
            is_base = self._load.get('is_base_accel', False) or self._load.get('is_base_disp', False)
            key = 'a_abs' if is_base else 'a'
            y_fft = self._res['fft'][key][node]
            y_nm = self._res['newmark'][key][node] if self._res['newmark'] is not None else None
            frame_tag = "absoluta" if is_base else "total"
            u_label = f"Aceleración {frame_tag} [{u_cfg['a_label']}]"
            spec_mag = np.abs(np.fft.rfft(y_fft, n=len(freqs) * 2 - 2)) * self._load['dt']

        # Top Time
        self._ax1_time.clear()
        _style_axes(self._ax1_time, "Tiempo (s)", u_label, f"Respuesta temporal en Nivel {node + 1}")
        self._ax1_time.grid(self._show_grid, color=CLR_BORDER, linestyle=":")
        self._ax1_time.plot(t, y_fft, color=CLR_PRIMARY, label="Fourier (IFFT)", linewidth=2.2)

        if y_nm is not None:
            self._ax1_time.plot(t, y_nm, color=CLR_SECONDARY, linestyle="--", label="Newmark-β", linewidth=2.0)

        # Time marker
        if 0 <= self._anim_frame_idx < len(t):
            self._ax1_time.axvline(t[self._anim_frame_idx], color=CLR_SUBTEXT, alpha=0.5, linewidth=1)

        self._ax1_time.legend(loc="upper right", facecolor=CLR_SURFACE, edgecolor=CLR_BORDER, fontsize=8, labelcolor=CLR_TEXT)

        # Bottom Frequency
        self._ax1_freq.clear()
        _style_axes(self._ax1_freq, "Frecuencia (Hz)", "Amplitud espectral", f"Espectro de Fourier en Nivel {node + 1}")
        self._ax1_freq.grid(self._show_grid, color=CLR_BORDER, linestyle=":")

        f_max_view = min(freqs[-1], max(8.0, float(self._sys['modal']['f'][-1]) * 1.65))
        mask = freqs <= f_max_view

        if self._log_spec:
            self._ax1_freq.semilogy(freqs[mask], np.maximum(spec_mag[mask], 1e-12), color=CLR_PRIMARY, linewidth=2.2)
        else:
            self._ax1_freq.plot(freqs[mask], spec_mag[mask], color=CLR_PRIMARY, linewidth=2.2)

        # Natural frequency markers
        for idx_m, fn in enumerate(self._sys['modal']['f']):
            if fn <= f_max_view:
                self._ax1_freq.axvline(fn, color=CLR_ROSE, linestyle="--", linewidth=1.1, alpha=0.8)
                self._ax1_freq.text(fn, float(np.max(spec_mag[mask])) * 0.85, f" f{idx_m+1}",
                                    color=CLR_ROSE, fontsize=8, rotation=90)

        # Excitation frequency marker if harmonic
        if self._load['label'].startswith("Armónica"):
            f_exc = float(self._ctrl_panel._sp_harm_freq.value())
            if f_exc <= f_max_view:
                self._ax1_freq.axvline(f_exc, color=CLR_INDIGO, linestyle=":", linewidth=1.4)

        if hasattr(self, '_crosshair1'):
            self._crosshair1.register_axes([self._ax1_time, self._ax1_freq])
        self._canvas1.draw_idle()

    # ---- TAB 2 RENDER ----
    def _update_tab2(self):
        if self._load is None or self._sys is None:
            return

        t = self._load['t']
        p = self._load['p']
        freqs = self._res['fft']['freqs']
        P_mag = self._res['fft']['P_mag']

        p_max = float(np.max(np.abs(p)))
        p_rms = float(np.sqrt(np.mean(p ** 2)))

        self._badge_exc_peak.setText(f"Pico: {p_max:.2e}")
        self._badge_exc_rms.setText(f"RMS: {p_rms:.2e}")

        # Dominant frequency
        k_dom = int(np.argmax(P_mag[1:])) + 1 if len(P_mag) > 1 else 0
        dom_f = float(freqs[k_dom])
        self._badge_exc_domf.setText(f"Frec. dom: {dom_f:.2f} Hz")

        if self._load.get('is_base_accel', False):
            unit_str = f"Aceleración [{self._sys['units']['a_label']}]"
            ylabel_freq = "|A_g(f)|"
        elif self._load.get('is_base_disp', False):
            unit_str = f"Desplazamiento [{self._sys['units']['l_unit']}]"
            ylabel_freq = "|U_g(f)|"
        else:
            unit_str = f"Fuerza [{self._sys['units']['f_unit']}]"
            ylabel_freq = "|P(f)|"

        self._ax2_time.clear()
        _style_axes(self._ax2_time, "Tiempo (s)", unit_str, f"Excitación: {self._load['label']}")
        self._ax2_time.grid(self._show_grid, color=CLR_BORDER, linestyle=":")
        self._ax2_time.plot(t, p, color=CLR_INDIGO, linewidth=2.2)

        self._ax2_freq.clear()
        _style_axes(self._ax2_freq, "Frecuencia (Hz)", ylabel_freq, "Espectro de Fourier de la excitación")
        self._ax2_freq.grid(self._show_grid, color=CLR_BORDER, linestyle=":")

        f_max_view = min(freqs[-1], max(8.0, float(self._sys['modal']['f'][-1]) * 1.65))
        mask = freqs <= f_max_view

        if self._log_spec:
            self._ax2_freq.semilogy(freqs[mask], np.maximum(P_mag[mask], 1e-12), color=CLR_INDIGO, linewidth=2.2)
        else:
            self._ax2_freq.plot(freqs[mask], P_mag[mask], color=CLR_INDIGO, linewidth=2.2)

        for idx_m, fn in enumerate(self._sys['modal']['f']):
            if fn <= f_max_view:
                self._ax2_freq.axvline(fn, color=CLR_ROSE, linestyle="--", linewidth=1.1, alpha=0.8)

        if hasattr(self, '_crosshair2'):
            self._crosshair2.register_axes([self._ax2_time, self._ax2_freq])
        self._canvas2.draw_idle()

    # ---- TAB 3 RENDER ----
    def _update_tab3(self):
        if self._res is None or self._sys is None:
            return

        node = self._selected_node
        t = self._res['fft']['t']
        freqs = self._res['fft']['freqs']
        h_imp = self._res['fft']['h_imp'][node]
        H_mag = self._res['fft']['H_mag'][node]
        H_phase = self._res['fft']['H_phase'][node]

        # DAF max
        h_peak = float(np.max(H_mag))
        h_static = float(H_mag[0])
        if h_static > 1e-9 * max(h_peak, 1e-12):
            daf = h_peak / h_static
            self._badge_daf.setText(f"DAF_max ≈ {daf:.1f}×")
        else:
            self._badge_daf.setText("DAF_max: N/A (H(0)=0)")

        # Impulse response
        self._ax3_imp.clear()
        _style_axes(self._ax3_imp, "Tiempo (s)", "h(t)", f"Respuesta al impulso unitario en Nivel {node + 1}")
        self._ax3_imp.grid(self._show_grid, color=CLR_BORDER, linestyle=":")
        self._ax3_imp.plot(t, h_imp, color=CLR_TEAL, linewidth=2.2)

        # Receptance & Phase
        self._ax3_mag.clear()
        self._ax3_phase.clear()
        _style_axes(self._ax3_mag, "Frecuencia (Hz)", "|H(f)|", f"Receptancia dinámica y fase en Nivel {node + 1}")
        self._ax3_mag.grid(self._show_grid, color=CLR_BORDER, linestyle=":")

        f_max_view = min(freqs[-1], max(8.0, float(self._sys['modal']['f'][-1]) * 1.65))
        mask = freqs <= f_max_view

        if self._frf_log:
            self._ax3_mag.semilogy(freqs[mask], np.maximum(H_mag[mask], 1e-12), color=CLR_TEAL, linewidth=2.3, label="|H(f)|")
        else:
            self._ax3_mag.plot(freqs[mask], H_mag[mask], color=CLR_TEAL, linewidth=2.3, label="|H(f)|")

        # Phase on twin axis
        self._ax3_phase.plot(freqs[mask], H_phase[mask], color=CLR_PURPLE, linestyle="--", linewidth=1.8, alpha=0.9, label="Fase φ")
        self._ax3_phase.set_ylabel("Fase (°)", color=CLR_PURPLE, fontsize=8)
        self._ax3_phase.tick_params(colors=CLR_PURPLE, labelsize=8)
        self._ax3_phase.set_ylim(-185, 185)

        for fn in self._sys['modal']['f']:
            if fn <= f_max_view:
                self._ax3_mag.axvline(fn, color=CLR_ROSE, linestyle="--", linewidth=1.1, alpha=0.7)

        if hasattr(self, '_crosshair3'):
            self._crosshair3.register_axes(
                [self._ax3_imp, self._ax3_mag],
                twin_pairs=[(self._ax3_mag, self._ax3_phase)]
            )
        self._canvas3.draw_idle()

    # ---- TAB 4 RENDER ----
    def _update_tab4(self):
        if self._res is None or self._sys is None:
            return

        node = self._selected_node
        t = self._res['fft']['t']
        freqs = self._res['fft']['freqs']

        p = self._load['p']
        u = self._res['fft']['u'][node]
        h_imp = self._res['fft']['h_imp'][node]

        # Normalized time signals [-1, 1]
        p_norm = p / (np.max(np.abs(p)) + 1e-12)
        h_norm = h_imp / (np.max(np.abs(h_imp)) + 1e-12)
        u_norm = u / (np.max(np.abs(u)) + 1e-12)

        self._ax4_time.clear()
        _style_axes(self._ax4_time, "Tiempo (s)", "Normalizado [-1, 1]", f"Comparativa temporal en Nivel {node + 1}")
        self._ax4_time.grid(self._show_grid, color=CLR_BORDER, linestyle=":")
        if self._chk_cmp_p.isChecked():
            self._ax4_time.plot(t, p_norm, color=CLR_INDIGO, linestyle="--", linewidth=2.0, label="Entrada P(t)/P_max")
        if self._chk_cmp_h.isChecked():
            self._ax4_time.plot(t, h_norm, color=CLR_TEAL, linestyle="-.", linewidth=2.1, label="Transferencia h(t)/h_max")
        if self._chk_cmp_u.isChecked():
            self._ax4_time.plot(t, u_norm, color=CLR_PRIMARY, linewidth=2.4, label=f"Respuesta u_{node+1}(t)/u_max")
        if self._chk_cmp_p.isChecked() or self._chk_cmp_h.isChecked() or self._chk_cmp_u.isChecked():
            self._ax4_time.legend(loc="upper right", facecolor=CLR_SURFACE, edgecolor=CLR_BORDER, fontsize=8, labelcolor=CLR_TEXT)

        # Spectral overlay [0, 1]
        self._ax4_freq.clear()
        _style_axes(self._ax4_freq, "Frecuencia (Hz)", "Amplitud normalizada [0, 1]", "Filtrado espectral normalizado")
        self._ax4_freq.grid(self._show_grid, color=CLR_BORDER, linestyle=":")

        f_max_view = min(freqs[-1], max(8.0, float(self._sys['modal']['f'][-1]) * 1.65))
        mask = freqs <= f_max_view

        P_norm = self._res['fft']['P_mag'][mask] / (np.max(self._res['fft']['P_mag'][mask]) + 1e-12)
        H_norm = self._res['fft']['H_mag'][node][mask] / (np.max(self._res['fft']['H_mag'][node][mask]) + 1e-12)
        U_norm = self._res['fft']['U_mag'][node][mask] / (np.max(self._res['fft']['U_mag'][node][mask]) + 1e-12)

        plot_fn = self._ax4_freq.semilogy if self._log_spec else self._ax4_freq.plot
        if self._chk_cmp_p.isChecked():
            y_p = np.maximum(P_norm, 1e-6) if self._log_spec else P_norm
            plot_fn(freqs[mask], y_p, color=CLR_INDIGO, linestyle="--", linewidth=2.0, label="Entrada |P(f)|")
        if self._chk_cmp_h.isChecked():
            y_h = np.maximum(H_norm, 1e-6) if self._log_spec else H_norm
            plot_fn(freqs[mask], y_h, color=CLR_TEAL, linewidth=2.2, label="Transferencia |H(f)|")
        if self._chk_cmp_u.isChecked():
            y_u = np.maximum(U_norm, 1e-6) if self._log_spec else U_norm
            plot_fn(freqs[mask], y_u, color=CLR_PRIMARY, linewidth=2.4, label="Salida |U(f)|")

        for fn in self._sys['modal']['f']:
            if fn <= f_max_view:
                self._ax4_freq.axvline(fn, color=CLR_ROSE, linestyle=":", alpha=0.6)

        self._ax4_freq.legend(loc="upper right", facecolor=CLR_SURFACE, edgecolor=CLR_BORDER, fontsize=8, labelcolor=CLR_TEXT)
        if hasattr(self, '_crosshair4'):
            self._crosshair4.register_axes([self._ax4_time, self._ax4_freq])
        self._canvas4.draw_idle()

    # ---- TAB 5 RENDER ----
    def _update_tab5(self):
        if self._sys is None:
            return

        ndof = self._sys['ndof']
        modal = self._sys['modal']

        # 1. Fill Table
        self._tbl_modal_props.blockSignals(True)
        self._tbl_modal_props.setRowCount(ndof)
        cum_pct = 0.0

        for j in range(ndof):
            cum_pct += float(modal['m_pct'][j])
            vals = [
                f"Modo {j + 1}",
                f"{modal['w'][j]:.3f}",
                f"{modal['f'][j]:.3f}",
                f"{modal['T'][j]:.3f}",
                f"{self._sys['zeta_modes'][j]:.2f}%",
                f"{modal['gamma'][j]:.3f}",
                f"{modal['m_eff'][j]:.2f}",
                f"{modal['m_pct'][j]:.1f}%",
                f"{cum_pct:.1f}%",
            ]
            for col, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter if col == 0 else Qt.AlignmentFlag.AlignRight)
                self._tbl_modal_props.setItem(j, col, it)
        self._tbl_modal_props.blockSignals(False)

        # 2. Matrix table
        self._refresh_matrix_table()

        # 3. Setup Mode animation subplots (constructed ONCE, fixed axes, no jitter)
        self._fig5_modes.clear()
        self._mode_axes = []
        self._mode_artists = []
        y_floors = np.arange(1, ndof + 1)
        mode_colors = [CLR_PRIMARY, CLR_SECONDARY, CLR_SUCCESS, CLR_ROSE, CLR_PURPLE]

        for j in range(ndof):
            ax = self._fig5_modes.add_subplot(1, ndof, j + 1)
            # Display mass participation in the mode graph header (only "Modo j+1" bold)
            title_str = (
                r"$\mathbf{Modo\ " + f"{j+1}" + r"}$" + "\n"
                f"f = {modal['f'][j]:.2f} Hz | T = {modal['T'][j]:.2f} s\n"
                f"Part. masa M* = {modal['m_pct'][j]:.1f}%"
            )
            _style_axes(ax)
            ax.set_title(title_str, color=CLR_TEXT, fontsize=9.5, fontweight="normal", fontfamily="Arial", pad=6)
            max_phi = max(1.0, float(np.max(np.abs(modal['phi']))))
            x_lim = max_phi * 1.45
            ax.set_xlim(-x_lim, x_lim)
            ax.set_ylim(-0.3, ndof + 0.6)
            ax.set_yticks(y_floors)
            ax.set_yticklabels([f"P{i}" for i in y_floors])

            # Static undeformed centerline reference
            ax.axvline(0.0, color=CLR_SUBTEXT, alpha=0.35, linestyle="--", linewidth=1.2)

            # Static horizontal floor guide lines
            for y in y_floors:
                ax.plot([-0.12, 0.12], [y, y], color=CLR_SUBTEXT, alpha=0.25, linewidth=1)

            # Static base
            ax.plot([-0.45, 0.45], [0, 0], color=CLR_BORDER_LIGHT, linewidth=2.0)

            c = mode_colors[j % len(mode_colors)]
            line, = ax.plot([], [], color=c, linewidth=2.4)
            pts, = ax.plot([], [], marker="o", markersize=6, color=c, markeredgecolor=CLR_BG, linestyle="None")

            txt_labels = []
            for y in y_floors:
                txt = ax.text(0, y, "", color=CLR_TEXT, fontsize=8, fontfamily="Arial", verticalalignment="center")
                txt_labels.append(txt)

            self._mode_axes.append(ax)
            self._mode_artists.append({
                'line': line,
                'pts': pts,
                'txts': txt_labels,
                'color': c,
            })

        self._render_mode_animation_frame()

    def _refresh_matrix_table(self):
        if self._sys is None or not hasattr(self, '_cb_matrix_sel'):
            return
        ndof = self._sys['ndof']
        idx = self._cb_matrix_sel.currentIndex()
        u = self._sys['units']

        if idx == 0:
            mat = self._sys['M']
            unit_text = f"Unidad: {u['m_label']}"
            col_prefix = "N"
            dec = 3
        elif idx == 1:
            mat = self._sys['K']
            unit_text = f"Unidad: {u['k_label']}"
            col_prefix = "N"
            dec = 1
        elif idx == 2:
            mat = self._sys['C']
            unit_text = f"Unidad: {u['c_label']}"
            col_prefix = "N"
            dec = 3
        else:
            mat = self._sys['modal']['phi']
            unit_text = "Adimensional"
            col_prefix = "Modo "
            dec = 4

        self._lbl_mat_unit.setText(f"{unit_text} | Dim: {ndof}×{ndof}")
        self._tbl_matrix.blockSignals(True)
        self._tbl_matrix.setRowCount(ndof)
        self._tbl_matrix.setColumnCount(ndof + 1)

        col_headers = ["Nivel"] + [f"{col_prefix}{j+1}" if col_prefix == "Modo " else f"N{j+1}" for j in range(ndof)]
        self._tbl_matrix.setHorizontalHeaderLabels(col_headers)
        self._tbl_matrix.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        for r in range(ndof):
            lvl_it = QTableWidgetItem(f"Nivel {r + 1}")
            lvl_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            lvl_it.setFlags(lvl_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._tbl_matrix.setItem(r, 0, lvl_it)
            for c in range(ndof):
                val = float(mat[r, c])
                it = QTableWidgetItem(f"{val:.{dec}f}")
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._tbl_matrix.setItem(r, c + 1, it)
        self._tbl_matrix.blockSignals(False)

    def _render_mode_animation_frame(self):
        if self._sys is None or not hasattr(self, '_mode_artists') or len(self._mode_artists) != self._sys['ndof']:
            return

        ndof = self._sys['ndof']
        modal = self._sys['modal']
        phi = modal['phi']
        y_floors = np.arange(1, ndof + 1)

        for j in range(ndof):
            art = self._mode_artists[j]
            freq_factor = 1.0 + j * 0.35
            osc = np.sin(self._modal_phase * freq_factor) if self._is_modal_playing else 1.0
            amp = 0.85 * self._modal_amp_scale
            disp = phi[:, j] * amp * osc

            x_line = np.insert(disp, 0, 0.0)
            y_line = np.insert(y_floors, 0, 0.0)

            art['line'].set_data(x_line, y_line)
            art['pts'].set_data(disp, y_floors)

            for i in range(ndof):
                val = phi[i, j]
                sign_str = f"+{val:.2f}" if val >= 0 else f"{val:.2f}"
                align = "left" if disp[i] >= 0 else "right"
                offset = 0.08 if disp[i] >= 0 else -0.08
                art['txts'][i].set_position((disp[i] + offset, y_floors[i]))
                art['txts'][i].set_text(sign_str)
                art['txts'][i].set_horizontalalignment(align)

        self._canvas5_modes.draw_idle()

    @Slot()
    def _on_modal_tick(self):
        self._modal_phase += 0.14
        if self._modal_phase > 2.0 * np.pi:
            self._modal_phase -= 2.0 * np.pi
        self._render_mode_animation_frame()

    def _toggle_modal_play(self):
        self._is_modal_playing = not self._is_modal_playing
        self._btn_modal_play.setText("Pausar modos" if self._is_modal_playing else "Animar modos")

    # ===================================================================
    # Right Column: Persistent Building Animation
    # ===================================================================

    def _draw_building_frame(self):
        if self._sys is None or self._res is None or self._load is None:
            return

        ndof = self._sys['ndof']
        disp = self._res['fft']['u']
        t = self._res['fft']['t']
        n_steps = len(t)
        frame = self._anim_frame_idx % n_steps

        self._lbl_time_val.setText(f"{t[frame]:.2f} / {t[-1]:.1f} s")
        self._slider_time.blockSignals(True)
        self._slider_time.setValue(int(round((frame / max(1, n_steps - 1)) * 1000)))
        self._slider_time.blockSignals(False)

        bay_w = 3.0
        story_h = 1.35

        max_all_u = np.max(np.abs(disp))
        if self._def_scale_mode == 'auto':
            scale = (0.26 * bay_w) / max(max_all_u, 1e-12)
        else:
            mult = float(self._def_scale_mode.replace('x', ''))
            scale = mult

        u_frame = disp[:, frame] * scale

        ax = self._ax_bldg
        ax.clear()
        _style_axes(ax)
        ax.set_axis_off()

        y_levels = [i * story_h for i in range(ndof + 1)]

        # Subtle undeformed reference shadow (no center vertical line)
        for i in range(1, ndof + 1):
            y = y_levels[i]
            ax.plot([-bay_w / 2 - 0.10, bay_w / 2 + 0.10], [y, y],
                    color=CLR_MUTED, alpha=0.25, linestyle="--", linewidth=0.9, zorder=1)
        ax.plot([-bay_w / 2, -bay_w / 2], [0.0, ndof * story_h],
                color=CLR_MUTED, alpha=0.32, linestyle="--", linewidth=1.0, zorder=1)
        ax.plot([bay_w / 2, bay_w / 2], [0.0, ndof * story_h],
                color=CLR_MUTED, alpha=0.32, linestyle="--", linewidth=1.0, zorder=1)

        # Compact individual fixed-base supports under each column (shorter & thinner hatch)
        for col_x in (-bay_w / 2, bay_w / 2):
            sup_w = 0.44
            ax.plot([col_x - sup_w / 2, col_x + sup_w / 2], [0.0, 0.0],
                    color="#263238", linewidth=2.2, zorder=4)
            for gx in np.linspace(col_x - sup_w / 2 + 0.06, col_x + sup_w / 2 - 0.02, 5):
                ax.plot([gx, gx - 0.08], [0.0, -0.09], color="#546e7a", linewidth=0.75, zorder=2)

        show_arrows = self._chk_anim_arrows.isChecked() if hasattr(self, '_chk_anim_arrows') else True
        show_labels = self._chk_anim_labels.isChecked() if hasattr(self, '_chk_anim_labels') else True

        # Exaggerated ground excitation vector at base if base-driven
        if show_arrows and (self._load.get('is_base_accel', False) or self._load.get('is_base_disp', False)):
            p_val = float(self._load['p'][frame])
            p_peak = max(float(np.max(np.abs(self._load['p']))), 1e-12)
            ratio = p_val / p_peak
            if abs(ratio) > 0.015:
                arrow_dx = np.sign(ratio) * max(0.38, 1.35 * abs(ratio))
                ax.annotate(
                    "", xy=(arrow_dx, -0.22), xytext=(0.0, -0.22),
                    arrowprops=dict(arrowstyle="-|>", color=CLR_INDIGO, lw=2.3, mutation_scale=14),
                    zorder=5,
                )

        x_disp = [0.0] + [u_frame[i] for i in range(ndof)]
        xi = np.linspace(0.0, 1.0, 24)
        hermite = 3.0 * (xi ** 2) - 2.0 * (xi ** 3)

        self._clickable_floors = []

        for i in range(ndof):
            y_bot = y_levels[i]
            y_top = y_levels[i + 1]
            dx_bot = x_disp[i]
            dx_top = x_disp[i + 1]
            is_active = (i == self._selected_node)
            is_hovered = (i == self._hovered_node) and not is_active

            # Thicker cubic Hermite flexural columns
            y_col = y_bot + (y_top - y_bot) * xi
            x_curve = dx_bot + (dx_top - dx_bot) * hermite
            ax.plot(-bay_w / 2 + x_curve, y_col, color="#263238", linewidth=3.2, solid_capstyle="round", zorder=3)
            ax.plot(bay_w / 2 + x_curve, y_col, color="#263238", linewidth=3.2, solid_capstyle="round", zorder=3)

            # Slender horizontal floor beam (no center circle)
            if is_active:
                beam_color = CLR_PRIMARY
                beam_lw = 4.2
            elif is_hovered:
                beam_color = "#5ca4d6"
                beam_lw = 4.2
            else:
                beam_color = "#455a64"
                beam_lw = 3.4

            ax.plot([-bay_w / 2 + dx_top, bay_w / 2 + dx_top], [y_top, y_top],
                    color=beam_color, linewidth=beam_lw, solid_capstyle="butt", zorder=5)

            # Fixed far-left level label (never overlapped by moving structure; hover changes color only)
            lbl_color = CLR_PRIMARY if (is_active or is_hovered) else CLR_SUBTEXT
            lbl_weight = "bold" if (is_active or is_hovered) else "normal"
            ax.text(-bay_w / 2 - 1.10, y_top, f"N{i+1}",
                    color=lbl_color, fontsize=8.8, fontweight=lbl_weight, fontfamily="Arial",
                    ha="right", va="center", zorder=6)

            # Exaggerated right-side instantaneous displacement vector & optional readout
            u_phys = float(disp[i, frame])
            ref_x = bay_w / 2
            def_x = bay_w / 2 + dx_top
            if show_arrows and abs(dx_top) > 0.015:
                vis_len = max(0.32, abs(dx_top) * 1.45)
                vis_end = ref_x + np.sign(dx_top) * vis_len
                ax.annotate(
                    "", xy=(vis_end, y_top + 0.14), xytext=(ref_x, y_top + 0.14),
                    arrowprops=dict(arrowstyle="-|>", color=CLR_PRIMARY if is_active else CLR_MUTED,
                                    lw=2.2 if is_active else 1.4, mutation_scale=13 if is_active else 10),
                    zorder=7,
                )
            if show_labels:
                u_txt_x = bay_w / 2 + 1.05
                ax.text(u_txt_x, y_top, f"u{i+1}={u_phys:+.2e}",
                        color=CLR_PRIMARY if is_active else CLR_MUTED,
                        fontsize=7.6 if not is_active else 8.2,
                        fontweight="bold" if is_active else "normal",
                        fontfamily="Arial", ha="left", va="center", zorder=7)

            self._clickable_floors.append((i, y_top))

        # Fixed base-to-top story height so base stays anchored at bottom and building grows upward with ndof
        max_stories = max(5, ndof)
        ax.set_xlim(-bay_w / 2 - 1.75, bay_w / 2 + 2.35)
        ax.set_ylim(-0.40, max_stories * story_h + 0.25)
        ax.set_aspect('auto')
        self._canvas_bldg.draw_idle()

    def _on_building_canvas_hover(self, event):
        if event.ydata is None or self._sys is None or not self._clickable_floors:
            self._on_building_canvas_leave(event)
            return
        closest = None
        min_dist = 1e9
        for i, y in self._clickable_floors:
            d = abs(event.ydata - y)
            if d < min_dist:
                min_dist = d
                closest = i
        new_hover = closest if min_dist < 0.55 else None
        if new_hover != self._hovered_node:
            self._hovered_node = new_hover
            self._canvas_bldg.setCursor(
                Qt.CursorShape.PointingHandCursor if new_hover is not None else Qt.CursorShape.ArrowCursor
            )
            self._draw_building_frame()

    def _on_building_canvas_leave(self, event):
        if self._hovered_node is not None:
            self._hovered_node = None
            self._canvas_bldg.setCursor(Qt.CursorShape.ArrowCursor)
            self._draw_building_frame()

    def _on_building_canvas_click(self, event):
        """Clicking on floor slab selects it as the active inspected node."""
        if event.ydata is None or self._sys is None:
            return

        ndof = self._sys['ndof']
        closest_node = 0
        min_dist = 1e9

        for i, y in self._clickable_floors:
            dist = abs(event.ydata - y)
            if dist < min_dist:
                min_dist = dist
                closest_node = i

        if min_dist < 0.7:
            self._select_node(closest_node)

    # ===================================================================
    # Playback & Scrubber Slots
    # ===================================================================

    def _sync_transport_buttons(self):
        self._btn_play.setChecked(self._is_playing)
        self._btn_pause.setChecked(not self._is_playing and self._anim_frame_idx > 0)

    def _play_anim(self):
        self._is_playing = True
        self._sync_transport_buttons()

    def _pause_anim(self):
        self._is_playing = False
        self._sync_transport_buttons()

    def _stop_anim(self):
        self._is_playing = False
        self._anim_frame_idx = 0
        self._sync_transport_buttons()
        self._draw_building_frame()
        if self._center_tabs.currentIndex() == 0:
            self._update_tab1()

    def _reset_anim(self):
        self._anim_frame_idx = 0
        self._is_playing = True
        self._sync_transport_buttons()
        self._draw_building_frame()
        if self._center_tabs.currentIndex() == 0:
            self._update_tab1()

    def _on_anim_tick(self):
        if not self._is_playing or self._load is None:
            return

        dt = self._load['dt']
        step_adv = max(1, int(round((0.033 * self._anim_speed) / dt)))
        self._anim_frame_idx = (self._anim_frame_idx + step_adv) % len(self._load['t'])
        self._draw_building_frame()

        if self._center_tabs.currentIndex() == 0:
            self._update_tab1()

    def _on_scrubber_moved(self, val):
        if self._load is None:
            return
        n_steps = len(self._load['t'])
        self._anim_frame_idx = int(round((val / 1000.0) * (n_steps - 1)))
        self._draw_building_frame()
        if self._center_tabs.currentIndex() == 0:
            self._update_tab1()

    def _on_speed_changed(self):
        txt = self._cb_speed.currentText().replace('x', '')
        self._anim_speed = float(txt)

    def _on_scale_mode_changed(self):
        txt = self._cb_scale.currentText()
        self._def_scale_mode = 'auto' if txt == "Auto" else txt
        self._draw_building_frame()

    # ===================================================================
    # Unit Conversions & Reset
    # ===================================================================

    def _on_unit_changed(self):
        new_f = self._cb_f_unit.currentText()
        new_l = self._cb_l_unit.currentText()

        old_u = get_unit_scale(self._f_unit, self._l_unit)
        new_u = get_unit_scale(new_f, new_l)

        if self._auto_convert:
            f_factor = old_u['to_n'] / new_u['to_n']
            l_factor = old_u['to_m'] / new_u['to_m']
            mk_factor = f_factor / l_factor

            masses, stiffnesses = self._ctrl_panel.get_masses_and_stiffnesses()
            m_conv = [m * mk_factor for m in masses]
            k_conv = [k * mk_factor for k in stiffnesses]
            self._ctrl_panel.set_masses_and_stiffnesses(m_conv, k_conv)

            load_cfg = self._ctrl_panel.get_load_config()
            is_base_kin = (
                load_cfg.get('target') == 'base'
                and load_cfg.get('base_type') in ('accel', 'disp')
            )
            amp_factor = l_factor if is_base_kin else f_factor

            # Convert excitation amplitude with physically consistent factor
            self._ctrl_panel._sp_harm_amp.setValue(self._ctrl_panel._sp_harm_amp.value() * amp_factor)
            self._ctrl_panel._sp_box_amp.setValue(self._ctrl_panel._sp_box_amp.value() * amp_factor)
            self._ctrl_panel._sp_tri_amp.setValue(self._ctrl_panel._sp_tri_amp.value() * amp_factor)
            self._ctrl_panel._sp_gauss_amp.setValue(self._ctrl_panel._sp_gauss_amp.value() * amp_factor)
            self._ctrl_panel._sp_ricker_amp.setValue(self._ctrl_panel._sp_ricker_amp.value() * amp_factor)

        self._f_unit = new_f
        self._l_unit = new_l
        self._ctrl_panel._tbl_units_header.setText(f"m [{new_u['m_label']}] | k [{new_u['k_label']}]")
        self._run_simulation()

    def _reset_base_model(self):
        u = get_unit_scale(self._f_unit, self._l_unit)
        base_u = get_unit_scale('kgf', 'cm')
        f_scale = base_u['to_n'] / u['to_n']
        l_scale = base_u['to_m'] / u['to_m']
        mk_scale = f_scale / l_scale

        base_m = [29.7655 * mk_scale, 27.9307 * mk_scale, 39.1437 * mk_scale]
        base_k = [64851.0 * mk_scale, 153722.0 * mk_scale, 153722.0 * mk_scale]

        self._ctrl_panel.set_dof(3)
        self._ctrl_panel.set_masses_and_stiffnesses(base_m, base_k)
        self._anim_frame_idx = 0
        self._run_simulation()

    # ===================================================================
    # CSV and JSON Exporters
    # ===================================================================

    def _export_csv(self):
        if self._res is None or self._load is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar series temporales", "series_temporales_mdof.csv", "Archivos CSV (*.csv);;Todos (*)"
        )
        if not path:
            return

        node = self._selected_node
        t = self._res['fft']['t']
        u_f = self._res['fft']['u'][node]
        v_f = self._res['fft']['v'][node]
        a_f = self._res['fft']['a'][node]
        u_nm = self._res['newmark']['u'][node] if self._res['newmark'] is not None else np.zeros_like(t)

        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Tiempo_s", "Desplaz_FFT", "Desplaz_Newmark", "Veloc_FFT", "Acel_FFT"])
            for i in range(len(t)):
                writer.writerow([
                    f"{t[i]:.5f}", f"{u_f[i]:.6e}", f"{u_nm[i]:.6e}",
                    f"{v_f[i]:.6e}", f"{a_f[i]:.6e}"
                ])

        QMessageBox.information(self, "Exportación exitosa", f"Archivo exportado correctamente:\n{path}")

    def _export_json(self):
        if self._sys is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar reporte modal", "reporte_modal.json", "Archivos JSON (*.json);;Todos (*)"
        )
        if not path:
            return

        modal = self._sys['modal']
        report = {
            'units': self._sys['units'],
            'dof': self._sys['ndof'],
            'frequencies_hz': [float(x) for x in modal['f']],
            'periods_s': [float(x) for x in modal['T']],
            'circular_frequencies_rad_s': [float(x) for x in modal['w']],
            'participation_factors': [float(x) for x in modal['gamma']],
            'effective_modal_masses': [float(x) for x in modal['m_eff']],
            'mass_participation_pct': [float(x) for x in modal['m_pct']],
            'mode_shapes_phi': [[float(v) for v in row] for row in modal['phi']],
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)

        QMessageBox.information(self, "Exportación exitosa", f"Reporte modal exportado:\n{path}")