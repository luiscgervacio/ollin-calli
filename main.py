"""
main.py – Desktop entry point for Ollin Calli.
"""

import sys
import os

# Ensure package directory is in sys.path
_pkg_dir = os.path.dirname(os.path.abspath(__file__))
if _pkg_dir not in sys.path:
    sys.path.insert(0, _pkg_dir)

from PySide6.QtWidgets import QApplication
from gui.app_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("Ollin Calli")
    app.setOrganizationName("Ollin Calli")

    window = MainWindow()
    window.showMaximized()

    sys.exit(app.exec())


if __name__ == '__main__':
    main()
