"""
gui/theme.py – MATLAB-Inspired Scientific Desktop Theme & Color Palette for Ollin Calli.
Classic MATLAB light gray (#f0f0f0) workspace, pure white (#ffffff) axes/panels,
unified Arial/Helvetica typography, rounded buttons with hover, and crisp UI icons.
"""

import os
import struct
import zlib

# ---------------------------------------------------------------------------
# UI Icon Generation (Crisp PNGs for ComboBox, SpinBox, CheckBox)
# ---------------------------------------------------------------------------

_ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")


def _write_rgba_png(path: str, width: int, height: int, pixels: list):
    """Write a 32-bit RGBA PNG file using only Python stdlib (no QApplication needed)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(pixels[y * width + x])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 9)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", ihdr))
        f.write(_chunk(b"IDAT", idat))
        f.write(_chunk(b"IEND", b""))


def _ensure_ui_icons():
    """Generate crisp 12x12 PNG icons for Qt QSS controls if not already present."""
    os.makedirs(_ICON_DIR, exist_ok=True)
    down_path = os.path.join(_ICON_DIR, "arrow_down.png")
    up_path = os.path.join(_ICON_DIR, "arrow_up.png")
    check_path = os.path.join(_ICON_DIR, "check.png")

    w, h = 12, 12
    dark = (51, 51, 51, 255)
    white = (255, 255, 255, 255)
    trans = (0, 0, 0, 0)

    # Down arrow triangle
    px_down = [trans] * (w * h)
    for row_idx, y in enumerate(range(4, 9)):
        for x in range(2 + row_idx, 10 - row_idx):
            px_down[y * w + x] = dark
    _write_rgba_png(down_path, w, h, px_down)

    # Up arrow triangle
    px_up = [trans] * (w * h)
    for row_idx, y in enumerate(range(7, 2, -1)):
        for x in range(2 + row_idx, 10 - row_idx):
            px_up[y * w + x] = dark
    _write_rgba_png(up_path, w, h, px_up)

    # White checkmark
    px_chk = [trans] * (w * h)
    chk_pts = [
        (2, 6), (3, 7), (4, 8), (5, 7), (6, 6), (7, 5), (8, 4), (9, 3),
        (2, 7), (3, 8), (4, 9), (5, 8), (6, 7), (7, 6), (8, 5), (9, 4),
    ]
    for cx, cy in chk_pts:
        px_chk[cy * w + cx] = white
    _write_rgba_png(check_path, w, h, px_chk)

    return down_path, up_path, check_path


_ARROW_DOWN_URL, _ARROW_UP_URL, _CHECK_URL = [
    p.replace("\\", "/") for p in _ensure_ui_icons()
]

# ---------------------------------------------------------------------------
# Core Palette: MATLAB Desktop Light Suite
# ---------------------------------------------------------------------------

CLR_BG = "#f0f0f0"            # Classic MATLAB figure / desktop gray background
CLR_SURFACE = "#ffffff"       # Pure white axes, tables, inputs, and panels
CLR_CARD = "#ffffff"          # White uipanel backgrounds
CLR_CARD_ELEVATED = "#e6e6e6" # MATLAB toolbar / hover / subtle header gray
CLR_BORDER = "#c8c8c8"        # Crisp 1px MATLAB uipanel/uicontrol border
CLR_BORDER_LIGHT = "#969696"  # Hover and active control border

# Typography (Unified dark charcoal & neutral grays)
CLR_TEXT = "#1a1a1a"          # Primary text
CLR_SUBTEXT = "#4a4a4a"       # Secondary labels
CLR_MUTED = "#6e6e6e"         # Metadata, disabled text, tick notes

# Analytical & Scientific Accent Palette (MATLAB Classic Color Order for plots)
CLR_PRIMARY = "#1f77b4"       # Scientific Steel Blue: structural response u(t), |U(f)|
CLR_SECONDARY = "#ff7f0e"     # Warm Amber-Orange: Newmark-β integration
CLR_SUCCESS = "#1b9e77"       # ColorBrewer Emerald Teal: transfer function h(t), |H(f)|
CLR_ROSE = "#c0392b"          # Sober Crimson: natural frequencies f_n
CLR_INDIGO = "#7570b3"        # ColorBrewer Slate-Violet: excitation P(t), |P(f)|, f_exc
CLR_PURPLE = "#a6761d"        # Warm Ochre-Gold: FRF phase φ(f)
CLR_TEAL = "#1b9e77"          # Alias for transfer function emerald teal

# Status Banners
CLR_STATUS_STABLE_BG = "#eef6e8"     # Soft MATLAB green tint
CLR_STATUS_STABLE_BORDER = "#77ac30" # MATLAB Green border
CLR_STATUS_STABLE_TEXT = "#2f4f10"   # Dark olive-green text

CLR_STATUS_ALERT_BG = "#fbeaea"      # Soft MATLAB crimson tint
CLR_STATUS_ALERT_BORDER = "#a2142f"  # MATLAB Burgundy border
CLR_STATUS_ALERT_TEXT = "#7a0e22"    # Deep burgundy text

# Interactive Accent (MATLAB Primary Buttons & Focus)
CLR_BTN_PRIMARY_BG = "#0072bd"       # MATLAB Blue
CLR_BTN_PRIMARY_HOVER = "#005c99"    # Darker MATLAB Blue on hover
CLR_BTN_PRIMARY_BORDER = "#004b7d"   # Pressed/border blue

# Backward compatibility aliases
CLR_CYAN = CLR_PRIMARY
CLR_AMBER = CLR_SECONDARY
CLR_EMERALD = CLR_SUCCESS


# ---------------------------------------------------------------------------
# Qt Global Application Stylesheet (MATLAB Desktop Light)
# ---------------------------------------------------------------------------

APP_STYLESHEET = f"""
    QMainWindow {{
        background-color: {CLR_BG};
    }}
    QWidget {{
        color: {CLR_TEXT};
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
    }}
    QToolTip {{
        background-color: #ffffff;
        color: {CLR_TEXT};
        border: 1px solid {CLR_BORDER_LIGHT};
        border-radius: 3px;
        padding: 4px 6px;
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 10px;
    }}
    QMenuBar {{
        background-color: {CLR_SURFACE};
        color: {CLR_TEXT};
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
        border-bottom: 1px solid {CLR_BORDER};
        padding: 2px 4px;
    }}
    QMenuBar::item {{
        background-color: transparent;
        padding: 4px 10px;
        border-radius: 4px;
    }}
    QMenuBar::item:selected {{
        background-color: #e5f1fb;
        color: {CLR_TEXT};
    }}
    QMenu {{
        background-color: {CLR_SURFACE};
        color: {CLR_TEXT};
        border: 1px solid {CLR_BORDER_LIGHT};
        border-radius: 4px;
        padding: 4px;
        font-family: "Arial", "Helvetica", sans-serif;
    }}
    QMenu::item {{
        padding: 5px 22px 5px 12px;
        border-radius: 4px;
        font-size: 11px;
        background-color: transparent;
        color: {CLR_TEXT};
    }}
    QMenu::item:selected {{
        background-color: {CLR_PRIMARY};
        color: #ffffff;
    }}
    QMenu::separator {{
        height: 1px;
        background: {CLR_BORDER};
        margin: 4px 6px;
    }}
    QTabWidget::pane {{
        border: 1px solid {CLR_BORDER};
        background-color: {CLR_SURFACE};
        border-radius: 4px;
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: #e6e6e6;
        color: {CLR_SUBTEXT};
        padding: 6px 13px;
        border: 1px solid {CLR_BORDER};
        border-bottom: none;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        margin-right: 2px;
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
        font-weight: 500;
    }}
    QTabBar::tab:hover {{
        background-color: #f3f3f3;
        color: {CLR_TEXT};
    }}
    QTabBar::tab:selected {{
        background-color: {CLR_SURFACE};
        color: {CLR_TEXT};
        font-weight: 700;
        border-top: 2px solid {CLR_PRIMARY};
    }}
    QGroupBox {{
        border: 1px solid {CLR_BORDER};
        border-radius: 5px;
        margin-top: 10px;
        font-weight: 700;
        color: {CLR_TEXT};
        padding-top: 12px;
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
        background-color: {CLR_SURFACE};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 5px;
        background-color: {CLR_SURFACE};
        color: {CLR_TEXT};
    }}
    QComboBox {{
        combobox-popup: 0;
    }}
    QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {CLR_SURFACE};
        color: {CLR_TEXT};
        border: 1px solid {CLR_BORDER};
        border-radius: 4px;
        padding: 3px 22px 3px 8px;
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
        min-height: 20px;
    }}
    QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
        border-color: {CLR_BORDER_LIGHT};
        background-color: #fafafa;
    }}
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {CLR_PRIMARY};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 20px;
        border-left: 1px solid {CLR_BORDER};
        border-top-right-radius: 4px;
        border-bottom-right-radius: 4px;
        background-color: #f4f4f4;
    }}
    QComboBox::drop-down:hover {{
        background-color: #e5f1fb;
    }}
    QComboBox::down-arrow {{
        image: url("{_ARROW_DOWN_URL}");
        width: 10px;
        height: 10px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {CLR_SURFACE};
        color: {CLR_TEXT};
        border: 1px solid {CLR_BORDER_LIGHT};
        selection-background-color: #e5f1fb;
        selection-color: {CLR_TEXT};
        outline: 0;
        padding: 2px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 18px;
        border-left: 1px solid {CLR_BORDER};
        border-bottom: 1px solid {CLR_BORDER};
        border-top-right-radius: 3px;
        background-color: #f4f4f4;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover {{
        background-color: #e5f1fb;
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url("{_ARROW_UP_URL}");
        width: 8px;
        height: 8px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: padding;
        subcontrol-position: bottom right;
        width: 18px;
        border-left: 1px solid {CLR_BORDER};
        border-bottom-right-radius: 3px;
        background-color: #f4f4f4;
    }}
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: #e5f1fb;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{_ARROW_DOWN_URL}");
        width: 8px;
        height: 8px;
    }}
    QPushButton {{
        background-color: #f5f5f5;
        color: {CLR_TEXT};
        border: 1px solid {CLR_BORDER_LIGHT};
        border-radius: 6px;
        padding: 5px 12px;
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: #e5f1fb;
        border-color: {CLR_PRIMARY};
        color: {CLR_PRIMARY};
    }}
    QPushButton:pressed {{
        background-color: #cce4f7;
    }}
    QPushButton:checked {{
        background-color: {CLR_BTN_PRIMARY_BG};
        color: #ffffff;
        font-weight: 700;
        border-color: {CLR_BTN_PRIMARY_BORDER};
    }}
    QPushButton:checked:hover {{
        background-color: {CLR_BTN_PRIMARY_HOVER};
        color: #ffffff;
        border-color: {CLR_BTN_PRIMARY_BORDER};
    }}
    QTableWidget {{
        background-color: {CLR_SURFACE};
        color: {CLR_TEXT};
        gridline-color: #e2e2e2;
        border: 1px solid {CLR_BORDER};
        border-radius: 4px;
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 10.5px;
        selection-background-color: #e5f1fb;
        selection-color: {CLR_TEXT};
    }}
    QHeaderView::section {{
        background-color: #eaeaea;
        color: {CLR_TEXT};
        padding: 5px;
        border: 1px solid {CLR_BORDER};
        font-size: 10.5px;
        font-weight: 700;
        font-family: "Arial", "Helvetica", sans-serif;
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        background: {CLR_BORDER};
        border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{
        background: {CLR_PRIMARY};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {CLR_SURFACE};
        border: 2px solid {CLR_PRIMARY};
        width: 13px;
        margin-top: -5px;
        margin-bottom: -5px;
        border-radius: 7px;
    }}
    QSlider::handle:horizontal:hover {{
        background: {CLR_PRIMARY};
    }}
    QSplitter::handle {{
        background-color: transparent;
        border: none;
    }}
    QSplitter::handle:horizontal {{
        width: 4px;
    }}
    QScrollBar:vertical {{
        background: {CLR_BG};
        width: 10px;
        margin: 0px;
    }}
    QScrollBar::handle:vertical {{
        background: #c0c0c0;
        min-height: 24px;
        border-radius: 4px;
        margin: 1px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {CLR_BORDER_LIGHT};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: {CLR_BG};
        height: 10px;
        margin: 0px;
    }}
    QScrollBar::handle:horizontal {{
        background: #c0c0c0;
        min-width: 24px;
        border-radius: 4px;
        margin: 1px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {CLR_BORDER_LIGHT};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}
    QCheckBox {{
        spacing: 6px;
        color: {CLR_TEXT};
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
    }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border: 1px solid {CLR_BORDER_LIGHT};
        border-radius: 3px;
        background-color: {CLR_SURFACE};
    }}
    QCheckBox::indicator:hover {{
        border-color: {CLR_PRIMARY};
    }}
    QCheckBox::indicator:checked {{
        background-color: {CLR_BTN_PRIMARY_BG};
        border-color: {CLR_BTN_PRIMARY_BORDER};
        image: url("{_CHECK_URL}");
    }}
    QRadioButton {{
        spacing: 6px;
        color: {CLR_TEXT};
        font-family: "Arial", "Helvetica", sans-serif;
        font-size: 11px;
    }}
    QRadioButton::indicator {{
        width: 14px;
        height: 14px;
        border: 1px solid {CLR_BORDER_LIGHT};
        border-radius: 7px;
        background-color: {CLR_SURFACE};
    }}
    QRadioButton::indicator:hover {{
        border-color: {CLR_PRIMARY};
    }}
    QRadioButton::indicator:checked {{
        background-color: {CLR_PRIMARY};
        border: 3px solid {CLR_SURFACE};
    }}
"""


# ---------------------------------------------------------------------------
# Matplotlib Figure and Axes Styling (MATLAB Classic Figure Style)
# ---------------------------------------------------------------------------

def style_fig(fig):
    """Set pure white figure background to match container panels."""
    fig.patch.set_facecolor(CLR_SURFACE)


def style_axes(ax, xlabel="", ylabel="", title=""):
    """Apply classic MATLAB white axes styling with inward ticks and solid light grid."""
    ax.set_facecolor(CLR_SURFACE)
    ax.tick_params(colors="#262626", labelsize=8, direction="in", length=4, width=0.8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily("Arial")
    if xlabel:
        ax.set_xlabel(xlabel, color="#262626", fontsize=9, fontfamily="Arial", labelpad=4)
    if ylabel:
        ax.set_ylabel(ylabel, color="#262626", fontsize=9, fontfamily="Arial", labelpad=4)
    if title:
        ax.set_title(title, color="#1a1a1a", fontsize=10, fontweight="bold", fontfamily="Arial", pad=6)
    for sp in ax.spines.values():
        sp.set_edgecolor("#262626")
        sp.set_linewidth(0.8)
    ax.grid(True, color="#d9d9d9", linestyle="-", linewidth=0.6, alpha=0.9)
