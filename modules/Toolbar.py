# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 12:17:08 2026

@author: morozco
"""
import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QStyle, QHBoxLayout, QSplitter, QTextEdit,
                             QLineEdit, QMenu, QFileDialog, QComboBox,
                             QSpinBox, QDoubleSpinBox, QCheckBox)
from PyQt6.QtGui import (QAction, QIcon, QTextCursor, QColor, QPalette,
                         QImage, QPixmap, QPainter, QKeySequence)
from PyQt6.QtCore import (Qt, pyqtSignal, QObject, QTimer, QMimeData,
                          QByteArray, QSettings, QEventLoop)
from pathlib import Path
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
import io
import numpy as np

def resource_path(name: str) -> str:
    """Locate bundled data files in development and in a PyInstaller build."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return str(base / name)

class CustomMplToolbar(NavigationToolbar):
    def __init__(self, canvas, parent=None, refresh_callback=None, toggle_dark_callback=None):
        super().__init__(canvas, parent)
        self.refresh_callback = refresh_callback
        self.toggle_dark_callback = toggle_dark_callback

        copy_icon = self.create_themed_icon(resource_path("assets/clipboard.png"))
        refresh_icon = self.create_themed_icon(resource_path("assets/refresh.png"))
        dark_icon = self.create_themed_icon(resource_path("assets/night-mode.png"))
        measure_icon = self.create_themed_icon(resource_path("assets/ruler.png"))

        # 1. Create the QActions directly (do NOT call self.addAction() first)
        refresh_action = QAction(refresh_icon, "Refresh", self)
        refresh_action.setToolTip("Refresh figure")
        refresh_action.triggered.connect(self.refresh_plot)

        copy_action = QAction(copy_icon, "Copy", self)
        copy_action.setToolTip("Copy figure to clipboard (high-DPI PNG)")
        copy_action.triggered.connect(self.copy_to_clipboard)
        
        # Make Dark mode a checkable toggle button
        self.dark_action = QAction(dark_icon, "Dark mode", self)
        self.dark_action.setToolTip("Toggle figure dark mode")
        self.dark_action.setCheckable(True)
        self.dark_action.toggled.connect(self._on_dark_toggled)
        
        self.measure_action = QAction(measure_icon, "Measure Δ", self)
        self.measure_action.setToolTip("Click two points on the plot to measure ΔX and ΔY (Right-click to clear)")
        self.measure_action.setCheckable(True)
        self.measure_action.toggled.connect(self._on_measure_toggled)

        # 2. Grab the original toolbar actions before inserting anything
        existing_actions = self.actions()
        
        # existing_actions[0] is 'Home' (use existing_actions[1] to place Refresh right AFTER Home)
        home_action = existing_actions[0]
        # existing_actions[-2] is the expanding spacer right after 'Save'
        spacer_action = existing_actions[-2]

        # 3. Insert at the start and at the end of the normal buttons
        self.insertAction(home_action, refresh_action)
        self.insertSeparator(home_action)          # Optional divider between Refresh and Home
        self.insertAction(spacer_action, copy_action)
        self.insertAction(copy_action, self.dark_action)
        self.insertAction(self.dark_action, self.measure_action)
        
        # Enable scroll-wheel zooming when the magnifying glass is active
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        
        # Delta measurement state
        self._measure_points = []
        self._measure_artists = []
        self.canvas.mpl_connect("button_press_event", self._on_measure_click)
    
    def create_themed_icon(self, image_path: str) -> QIcon:
        """
        Loads a transparent PNG with a black icon and tints its non-transparent pixels
        to match the active toolbar text color (black in Light Mode, white/light-gray in Dark Mode).
        """
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            return self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView)

        target_color = self.palette().color(QPalette.ColorRole.ButtonText)

        tinted = QPixmap(pixmap.size())
        tinted.fill(Qt.GlobalColor.transparent)

        painter = QPainter(tinted)
        painter.drawPixmap(0, 0, pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(tinted.rect(), target_color)
        painter.end()

        return QIcon(tinted)

    def copy_to_clipboard(self):
        """Renders the figure at the Export tab's Width, Height, and DPI to the clipboard."""
        main_win = self.window()
        fig = self.canvas.figure
        orig_size = fig.get_size_inches().copy()

        # Pull Export tab dimensions if available, otherwise fall back to current size & 300 DPI
        target_w = main_win.plot_width.value() if hasattr(main_win, "plot_width") else orig_size[0]
        target_h = main_win.plot_height.value() if hasattr(main_win, "plot_height") else orig_size[1]
        if hasattr(main_win, "export_dpi"):
            dpi = main_win.export_dpi.value()
        elif hasattr(main_win, "dpi_field"):
            try:
                dpi = int(float(main_win.dpi_field.text()))
            except ValueError:
                dpi = 300
        else:
            dpi = 300

        try:
            fig.set_size_inches(target_w, target_h)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            
            png_bytes = buf.getvalue()
            qimg = QImage.fromData(png_bytes, "PNG")
            
            mime = QMimeData()
            mime.setImageData(qimg)
            mime.setData("image/png", QByteArray(png_bytes))
            QApplication.clipboard().setMimeData(mime)
            print(f"Figure copied to clipboard ({target_w} x {target_h} in @ {dpi} DPI).")
        finally:
            fig.set_size_inches(orig_size)
            fig.tight_layout()
            self.canvas.draw_idle()

    def refresh_plot(self):
        if self.refresh_callback is not None:
            self.refresh_callback()
            
    def _on_dark_toggled(self, is_dark: bool):
        if self.toggle_dark_callback is not None:
            self.toggle_dark_callback(is_dark)
            
    def _on_scroll(self, event):
        """Zooms in/out around the cursor when the toolbar's Zoom tool is toggled on."""
        zoom_action = self._actions.get("zoom")
        if zoom_action is None or not zoom_action.isChecked():
            return

        ax = event.inaxes
        if ax is None or event.xdata is None or event.ydata is None:
            return

        base_scale = 1.2
        if event.button == "up":
            scale_factor = 1.0 / base_scale  # Zoom in
        elif event.button == "down":
            scale_factor = base_scale        # Zoom out
        else:
            return

        ax.set_xlim(self._zoom_range(ax.get_xlim(), event.xdata, scale_factor, ax.get_xscale() == "log"))
        ax.set_ylim(self._zoom_range(ax.get_ylim(), event.ydata, scale_factor, ax.get_yscale() == "log"))
        self.canvas.draw_idle()

    @staticmethod
    def _zoom_range(lim, center, scale, is_log=False):
        """Computes new axis limits anchored at the cursor (supports both linear and log axes)."""
        lo, hi = lim
        if is_log and lo > 0 and hi > 0 and center > 0:
            lo_l, hi_l, c_l = np.log10(lo), np.log10(hi), np.log10(center)
            new_lo = 10 ** (c_l - (c_l - lo_l) * scale)
            new_hi = 10 ** (c_l + (hi_l - c_l) * scale)
            return new_lo, new_hi

        new_lo = center - (center - lo) * scale
        new_hi = center + (hi - center) * scale
        return new_lo, new_hi
    
    def _on_measure_toggled(self, checked: bool):
        if checked:
            # Deactivate Zoom or Pan so left-clicks don't start dragging a box
            if self._actions.get("zoom") and self._actions["zoom"].isChecked():
                self.zoom()
            if self._actions.get("pan") and self._actions["pan"].isChecked():
                self.pan()
            print("Measure Δ active: Left-click two points on the plot (Right-click to clear).")
        else:
            self._clear_measure_artists()

    def _clear_measure_artists(self):
        for artist in self._measure_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._measure_artists.clear()
        self._measure_points.clear()
        self.canvas.draw_idle()

    @staticmethod
    def _snap_to_nearest_point(ax, x_click: float, y_click: float):
        """Snaps the click to the closest visible data point in screen pixels (within 15 px)."""
        best_dist = 15.0  # Pixel snap radius
        snapped = (x_click, y_click)
        click_px = ax.transData.transform((x_click, y_click))

        for line in ax.get_lines():
            if not line.get_visible():
                continue
            xdata = np.asarray(line.get_xdata(), dtype=float)
            ydata = np.asarray(line.get_ydata(), dtype=float)
            if xdata.size == 0:
                continue

            pts_px = ax.transData.transform(np.column_stack([xdata, ydata]))
            dists = np.hypot(pts_px[:, 0] - click_px[0], pts_px[:, 1] - click_px[1])
            min_idx = int(np.argmin(dists))
            if dists[min_idx] < best_dist:
                best_dist = dists[min_idx]
                snapped = (float(xdata[min_idx]), float(ydata[min_idx]))

        return snapped

    def _on_measure_click(self, event):
        if not self.measure_action.isChecked() or event.inaxes is None:
            return

        # Right-click clears the current measurement
        if event.button == 3:
            self._clear_measure_artists()
            return

        if event.button != 1 or event.xdata is None or event.ydata is None:
            return

        # If two points are already plotted, a 3rd click starts a fresh measurement
        if len(self._measure_points) >= 2:
            self._clear_measure_artists()

        ax = event.inaxes
        x_pt, y_pt = self._snap_to_nearest_point(ax, event.xdata, event.ydata)
        self._measure_points.append((x_pt, y_pt))

        # Draw marker (preserve current axis limits so autoscale doesn't jump)
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        marker, = ax.plot(x_pt, y_pt, marker="x", markersize=9, markeredgewidth=2, color="#ff5555", zorder=10)
        self._measure_artists.append(marker)

        if len(self._measure_points) == 1:
            print(f"Point 1: X = {x_pt:.4g}, Y = {y_pt:.4g}")
        elif len(self._measure_points) == 2:
            (x1, y1), (x2, y2) = self._measure_points
            dx = x2 - x1
            dy = y2 - y1
            slope_str = f", Slope (ΔY/ΔX) = {dy / dx:.4g}" if dx != 0 else ""

            # Draw dashed connecting segment between P1 and P2
            seg, = ax.plot([x1, x2], [y1, y2], linestyle="--", linewidth=1.2, color="#ff5555", zorder=9)
            self._measure_artists.append(seg)

            print(
                f"Point 2: X = {x2:.4g}, Y = {y2:.4g} | "
                f"ΔX = {dx:.4g}, ΔY = {dy:.4g}{slope_str}"
            )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        self.canvas.draw_idle()