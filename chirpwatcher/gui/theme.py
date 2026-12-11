"""Light or dark windows: "auto" follows Windows (Settings > Personalization > Colors: app mode),
"light" and "dark" are fixed. The choice is kept in the app's settings (QSettings "theme")."""
from __future__ import annotations

import sys

from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication, QStyleFactory

MODES = ("auto", "light", "dark")
_light: tuple | None = None  # the style and palette the app started with
_dark = False


def system_dark() -> bool:
    """Windows' app mode is dark (False elsewhere, or when it cannot be read)."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
    except OSError:
        return False


def resolve(mode: str | None) -> bool:
    """True = dark."""
    mode = mode if mode in MODES else "auto"
    return system_dark() if mode == "auto" else mode == "dark"


def is_dark() -> bool:
    return _dark


def _dark_palette() -> QPalette:
    p = QPalette()
    win, base, alt, text, dis = QColor(37, 39, 43), QColor(27, 29, 32), QColor(44, 47, 52), QColor(225, 227, 230), QColor(128, 132, 138)
    for role, c in ((QPalette.Window, win), (QPalette.WindowText, text), (QPalette.Base, base),
                    (QPalette.AlternateBase, alt), (QPalette.ToolTipBase, alt), (QPalette.ToolTipText, text),
                    (QPalette.Text, text), (QPalette.Button, alt), (QPalette.ButtonText, text),
                    (QPalette.BrightText, QColor(255, 110, 125)), (QPalette.Link, QColor(110, 170, 240)),
                    (QPalette.LinkVisited, QColor(170, 140, 230)), (QPalette.Highlight, QColor(52, 110, 180)),
                    (QPalette.HighlightedText, QColor(255, 255, 255)), (QPalette.PlaceholderText, dis),
                    (QPalette.Light, QColor(70, 74, 80)), (QPalette.Midlight, QColor(56, 60, 65)),
                    (QPalette.Mid, QColor(48, 51, 56)), (QPalette.Dark, QColor(20, 21, 24)),
                    (QPalette.Shadow, QColor(0, 0, 0))):
        p.setColor(role, c)
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, dis)
    p.setColor(QPalette.Disabled, QPalette.Highlight, QColor(60, 63, 68))
    return p


def apply(mode: str | None, app: QApplication | None = None) -> bool:
    """Set the app's colours for `mode`; returns True when dark."""
    global _light, _dark
    app = app or QApplication.instance()
    if app is None:
        return False
    if _light is None:
        _light = (app.style().objectName(), QPalette(app.palette()))
    dark = resolve(mode)
    if dark:
        app.setStyle(QStyleFactory.create("Fusion"))
        app.setPalette(_dark_palette())
    else:
        app.setStyle(QStyleFactory.create(_light[0]) or QStyleFactory.create("Fusion"))
        app.setPalette(_light[1])
    _dark = dark
    return dark


def mpl_colors() -> dict:
    """Colours for matplotlib figures in the windows."""
    if _dark:
        return {"face": "#1b1d20", "fg": "#c8ccd0", "grid": "#3a3e44", "edge": "#e6e6e6"}
    return {"face": "white", "fg": "#333333", "grid": "#dddddd", "edge": "#111111"}
