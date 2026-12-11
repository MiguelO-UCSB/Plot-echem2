import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QStyle, QHBoxLayout, QSplitter, QTextEdit,
                             QLineEdit, QMenu, QFileDialog, QComboBox,
                             QSpinBox, QDoubleSpinBox, QCheckBox)
from PyQt6.QtGui import (QAction, QIcon, QTextCursor, QColor, QPalette,
                         QImage, QPixmap, QPainter, QKeySequence)
from PyQt6.QtCore import (Qt, pyqtSignal, QObject, QTimer, QMimeData,
                          QByteArray, QSettings, QEventLoop)

from modules.Extract_data import extract_data
from modules.GUISetup import GUISetupMethods
from modules.Plotter import EchemFig
from modules.Popups import Popup_Generator
from matplotlib.backends.backend_qtagg import FigureCanvas
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
import random
from pathlib import Path
import io
import numpy as np
import json

# TODO: General Improvements/Debugging

# ---------------------------------------------------------------- config

def resource_path(name: str) -> str:
    """Locate bundled data files in development and in a PyInstaller build."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base / name)

ICON_PATH = resource_path("assets/GUI logo.png")

class EmittingStream(QObject):
    """
    PyQt replacement for PrintLogger.
    Safely emits strings as signals to avoid cross-thread UI crashes.
    """
    textWritten = pyqtSignal(str)

    def write(self, text):
        self.textWritten.emit(str(text))

    def flush(self):
        pass

class MplCanvas(FigureCanvas):

    def __init__(self, parent=None, width=4, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)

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
        dpi = main_win.export_dpi.value() if hasattr(main_win, "export_dpi") else 300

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
        
        
class MainWindow(QMainWindow, GUISetupMethods, extract_data):
    # Declare all custom signals here at the class level!
    cmap_changed = pyqtSignal(str, str, list)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Plot echem! (PyQt6 Edition)")
        self.resize(1600, 800)
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))

        # 1. Setup Menu Bar
        self.popups = Popup_Generator()
        self.setup_menus()

        # 2. Main Layout (equivalent to PanedWindow and ConsoleFrame)
        # Create a central widget and main vertical layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Create the vertical splitter (Top: Panels, Bottom: Console)
        main_splitter = QSplitter(Qt.Orientation.Vertical)
        
        # Create the horizontal splitter (Left: Controls, Right: Plot)
        self.top_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Allow drag-and-drop loading
        self.setAcceptDrops(True)
        
        # ---- Left Panel (Controls) ----
        self.left_panel = QWidget()
        self.left_layout = QVBoxLayout(self.left_panel)
        
        # Create empty container widgets for the specific frames
        params_widget = QWidget()
        tabs_widget = QWidget()
        
        # Add the containers to the left panel layout
        self.left_layout.addWidget(params_widget)
        self.left_layout.addWidget(tabs_widget)
        
        # POPULATE THE CONTAINERS using inherited methods from GUISetupMethods
        self.MakePlotParamsFrame(params_widget)
        self.MakePlotTypeFrame(tabs_widget)
        
        # ---- Right Panel (EchemFrame / Plot) ----
        self.right_panel = QWidget()
        self.right_layout = QVBoxLayout(self.right_panel)
        
        # Create the maptlotlib FigureCanvas object,
        # which defines a single set of axes as self.ax.
        self.canvas = MplCanvas(self, width=4, height=4, dpi=140)
        
        # Initialize EchemFig by passing the canvas figure and self (as GUI)
        self.EchemFig = EchemFig(self.canvas.fig, self)
            
        # Create toolbar, passing canvas as first parament, parent (self, the MainWindow) as second.
        self.toolbar = CustomMplToolbar(self.canvas, self,
                                   refresh_callback=self.EchemFig.update_plot,
                                   toggle_dark_callback=self.EchemFig.set_dark_mode,)

        self.right_layout.addWidget(self.toolbar)
        self.right_layout.addWidget(self.canvas)
        
        self._connect_signals()
        
        self.top_splitter.addWidget(self.left_panel)
        self.top_splitter.addWidget(self.right_panel)
        
        # Set stretch factor so the plot takes up more space
        # self.top_splitter.setStretchFactor(0, 1)
        # self.top_splitter.setStretchFactor(1, 3)

        # ---- Console Frame ----
        console_widget = QWidget()
        console_layout = QVBoxLayout(console_widget)

        self.console_output = QTextEdit()
        self.console_output.setReadOnly(True)
        self.console_entry = QLineEdit()
        self.console_entry.setPlaceholderText("Console input...")
        self.console_entry.returnPressed.connect(self._on_enter)

        console_layout.addWidget(self.console_output)
        console_layout.addWidget(self.console_entry)

        # State for blocking console_input() calls
        self._input_loop = None
        self._last_console_text = ""

        # Add splitters to main layout
        main_splitter.addWidget(self.top_splitter)
        main_splitter.addWidget(console_widget)
        main_layout.addWidget(main_splitter)

        # 3. Redirect stdout to the console
        sys.stdout = EmittingStream()
        sys.stdout.textWritten.connect(self.normalOutputWritten)
        
        self.settings = QSettings("EchemPlotter", "PlotEchem")
        self._restore_preferences()

        print("GUI Initialized. Ready to plot.")
    
    def setup_menus(self):
        menubar = self.menuBar()
        
        # File Menu
        file_menu = menubar.addMenu('File')
        
        open_folder_action = QAction('Open folder', self)
        open_folder_action.triggered.connect(self.openFolder)
        open_folder_action.setShortcut(QKeySequence("Ctrl+O"))
        file_menu.addAction(open_folder_action)
        
        open_file_action = QAction('Open one file...', self)
        open_file_action.triggered.connect(self.openFile)
        open_file_action.setShortcut(QKeySequence("Ctrl+F"))
        file_menu.addAction(open_file_action)
        
        file_menu.addSeparator()
        
        load_style_action = QAction("Load Style File (.mplstyle)...", self)
        load_style_action.triggered.connect(self.openStyleFile)
        load_style_action.setShortcut(QKeySequence("Ctrl+M"))
        file_menu.addAction(load_style_action)
        
        file_menu.addSeparator()
        export_action = QAction("Export Figure...", self)
        export_action.triggered.connect(self.handle_export_figure)
        export_action.setShortcut(QKeySequence("Ctrl+S"))
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        save_preset_action = QAction("Save Plot Preset (.json)...", self)
        save_preset_action.triggered.connect(self.save_plot_preset)
        file_menu.addAction(save_preset_action)

        load_preset_action = QAction("Load Plot Preset (.json)...", self)
        load_preset_action.triggered.connect(self.load_plot_preset)
        file_menu.addAction(load_preset_action)

        # Extra Tools Menu
        tools_menu = menubar.addMenu('Extra Tools')
        
        ref_action = QAction("Reference Electrode & Unit Converter", self)
        ref_action.triggered.connect(lambda: self.popups.get(self, "Ref_converter"))
        ref_action.setShortcut(QKeySequence("Ctrl+1"))
        tools_menu.addAction(ref_action)
        
        macro_rs_action = QAction("Macrodisk Randles–Ševčík Calculator", self)
        macro_rs_action.triggered.connect(lambda: self.popups.get(self, "Macro_RS"))
        macro_rs_action.setShortcut(QKeySequence("Ctrl+2"))
        tools_menu.addAction(macro_rs_action)
        
        levich_action = QAction("Macrodisk & Ring Levich Calculator", self)
        levich_action.triggered.connect(lambda: self.popups.get(self, "Macro_RS_RDE"))
        levich_action.setShortcut(QKeySequence("Ctrl+3"))
        tools_menu.addAction(levich_action)
        
        micro_rs_action = QAction("Microelectrode Randles–Ševčík Calculator", self)
        micro_rs_action.triggered.connect(lambda: self.popups.get(self, "Micro_RS"))
        micro_rs_action.setShortcut(QKeySequence("Ctrl+4"))
        tools_menu.addAction(micro_rs_action)
        
        tools_menu.addSeparator()

        ft_action = QAction("Fourier Transform Data", self)
        ft_action.triggered.connect(self.open_ft_popup)
        ft_action.setShortcut(QKeySequence("Ctrl+5"))
        tools_menu.addAction(ft_action)
        
    def is_dark_mode(self) -> bool:
        """
        Checks if the app is currently in Dark Mode.
        Works via Qt 6.5+ styleHints, with a luminance fallback for older Qt6 versions.
        """
        app = QApplication.instance()
        if hasattr(app.styleHints(), "colorScheme"):
            return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
        
        # Fallback: compare text lightness vs background lightness
        palette = self.palette()
        bg_lightness = palette.color(QPalette.ColorRole.Base).lightness()
        return bg_lightness < 128
    
    def normalOutputWritten(self, text):
        """Appends text to the QTextEdit, handling colors like your Tkinter version."""
        cursor = self.console_output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        
        dark = self.is_dark_mode()

        # 1. Default text color: automatically white in Dark Mode, black in Light Mode
        color = self.console_output.palette().color(QPalette.ColorRole.Text)

        # 2. Status colors (using softer/brighter hex codes in Dark Mode for readability)
        if any(w in text for w in ('Warning', 'warning', 'Error', 'error', 'Invalid')):
            color = QColor("#ff6b6b") if dark else QColor("#d9534f")  # Soft coral vs Deep red
        elif any(w in text for w in ('Ploting', 'plotting', 'Calculated', 'Plotting')):
            color = QColor("#61afef") if dark else QColor("#005cc5")  # Sky blue vs Navy blue
        elif 'exported' in text:
            color = QColor("#98c379") if dark else QColor("#22863a")  # Mint green vs Forest green

        self.console_output.setTextColor(color)
        self.console_output.insertPlainText(text)
        self.console_output.ensureCursorVisible()

    def console_input(self, prompt: str = "") -> str:
        """Prints a prompt and waits for the user to press Enter without freezing the GUI."""
        if prompt:
            print(prompt, end="")

        self._last_console_text = ""
        self.console_entry.setPlaceholderText("Waiting for input — type and press Enter...")
        self.console_entry.setFocus()

        # Spin a local event loop until _on_enter() calls quit()
        self._input_loop = QEventLoop()
        self._input_loop.exec()
        self._input_loop = None

        self.console_entry.setPlaceholderText("Console input...")
        return self._last_console_text

    def _on_enter(self):
        text = self.console_entry.text()
        print(f">> {text}")
        self.console_entry.clear()

        if self._input_loop is not None and self._input_loop.isRunning():
            self._last_console_text = text
            self._input_loop.quit()
    
    def _connect_signals(self):
        # Connect your Colormap signals directly to EchemFig!
        self.cmap_changed.connect(lambda *_: self.EchemFig.update_plot())
        self.export_preset_combo.currentTextChanged.connect(self._apply_export_preset)

        # Re-plot automatically whenever the user picks a different file number or toggles Overlay
        self.fig2ptselection_combo.currentTextChanged.connect(self.EchemFig.update_plot)
        self.overlay_combo.currentTextChanged.connect(self.on_overlay_changed)
        
        self.IV_selection_combo.currentTextChanged.connect(self.EchemFig.update_plot)
        self.time_units_combo.currentTextChanged.connect(self.EchemFig.update_plot)
        self.reference_combo.currentTextChanged.connect(self.EchemFig.update_plot)
        self.potential_units_combo.currentTextChanged.connect(self.EchemFig.update_plot)
        self.current_units_combo.currentTextChanged.connect(self.EchemFig.update_plot)
        self.Colorbar_.currentTextChanged.connect(self.EchemFig.update_plot)
        self.Location_for_cbar.currentTextChanged.connect(self.EchemFig.update_plot)
        self.EIS_view_selection.currentTextChanged.connect(self.EchemFig.update_plot)
        self.ImpedanceUnits_.currentTextChanged.connect(self.EchemFig.update_plot)
        self.Scale_EIS.currentTextChanged.connect(self.EchemFig.update_plot)
        self.Legend_.currentTextChanged.connect(self.EchemFig.update_plot)
        self.location_for_legend.currentTextChanged.connect(self.EchemFig.update_plot)
        self.line_style.currentTextChanged.connect(self.EchemFig.update_plot)
        self.marker_style.currentTextChanged.connect(self.EchemFig.update_plot)
        self.Inset_.currentTextChanged.connect(self.EchemFig.update_plot)
        self.location_for_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.Ticks_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.spine_line_style_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.zoom_line_style_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.upperleft_line_style_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.upperright_line_style_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.lowerleft_line_style_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.lowerright_line_style_Inset.currentTextChanged.connect(self.EchemFig.update_plot)
        self.apply_notch_filter.currentTextChanged.connect(self.EchemFig.update_plot)
        self.AnalyzePeak_.currentTextChanged.connect(self.EchemFig.update_plot)
        self.baseline_analysis_line_style.currentTextChanged.connect(self.EchemFig.update_plot)
        self.apply_integration.currentTextChanged.connect(self.EchemFig.update_plot)
        self.marker_style_int.currentTextChanged.connect(self.EchemFig.update_plot)

    def on_overlay_changed(self, text: str):
        """Optional helper: greys out 'File selection' when Overlay is True."""
        is_overlay = (text == "True")
        has_multiple = (self.fig2ptselection_combo.count() > 1)
        self.fig2ptselection_combo.setEnabled(not is_overlay and has_multiple)
        self.EchemFig.update_plot()
        
    def update_file_selection_menu(self, file_max: int):
        """
        Repopulates the File Selection QComboBox with ['1', '2', ..., str(file_max)]
        when a new folder or file is loaded.
        """
        # 1. Block signals while clearing/repopulating so update_plot doesn't 
        # fire prematurely with an empty string ""
        self.fig2ptselection_combo.blockSignals(True)
        self.fig2ptselection_combo.clear()

        # 2. Note: QComboBox.addItems() strictly requires a list of strings (str), not ints!
        file_numbers = [str(i) for i in range(1, file_max + 1)]
        self.fig2ptselection_combo.addItems(file_numbers)

        # 3. Default to the first file ("1")
        if file_numbers:
            self.fig2ptselection_combo.setCurrentIndex(0)

        self.fig2ptselection_combo.blockSignals(False)

        # 4. Disable the dropdown if there's only 1 file or if Overlay is True (optional UX polish)
        is_overlay = (self.overlay_combo.currentText() == "True")
        self.fig2ptselection_combo.setEnabled(file_max > 1 and not is_overlay)
    
    def _apply_export_preset(self, preset: str):
        presets = {
            "Square (4 x 4 in)": (4.0, 4.0),
            "ACS Single Col (3.33 x 2.5 in)": (3.33, 2.5),
            "ACS Double Col (7.0 x 4.5 in)": (7.0, 4.5),
            "Slide (8 x 6 in)": (8.0, 6.0),
        }
        if preset in presets:
            w, h = presets[preset]
            self.plot_width.setValue(w)
            self.plot_height.setValue(h)
            
    def openFolder(self, path=None):
        if not isinstance(path, str) or not path:
            folder = QFileDialog.getExistingDirectory(self,
                                                      "Select Directory", self._get_last_dir())
        else:
            folder = path
            
        if folder:
            print(f"Selected folder: {folder}")
            try:
                extracted_data, file_max = self.read_file(folder, True, self)
            except TypeError:
                return
            
            if len(extracted_data) == 0:
                print('Error: No file .txt, .csv, .mat, .asc')
                return
            
            self.update_file_selection_menu(file_max)
            self.EchemFig.set_data_from_file(extracted_data, file_max)
            self.EchemFig.update_plot()
            
        else:
            print('Error: Folder not chosen')

    def openFile(self, path=None):
        if not isinstance(path, str) or not path:
            file, _ = QFileDialog.getOpenFileName(self, "Open Data File",
                                                  self._get_last_dir(),
                                              "All Supported (*.txt *.csv *.xlsx *.mat *.asc);;Biologic/Autolab files (*.txt);;HEKA files (*.asc *.mat);;All files (*)")
        else:
            file = path
            
        if file:
            print(f"Selected file: {file}")
            
            self._save_last_dir(os.path.dirname(file))
            
            Overlay = (self.overlay_combo.currentText() == "True")
            if Overlay == True:
                print('Error: Cannot Overlay one plot... Set Overlay to "False"')
                return
            
            try:
                extracted_data, file_max = self.read_file(file, False, self)
            except TypeError:
                return
            
            self.update_file_selection_menu(1)
            self.EchemFig.set_data_from_file([extracted_data], 1)
            self.EchemFig.update_plot()
            
        else:
            print('Error: File not chosen')
    
    def openStyleFile(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Matplotlib Style File",
            "",
            "Matplotlib Style (*.mplstyle);;All Files (*)"
        )
        if file_path:
            self.EchemFig.load_style_file(file_path)
            # Optional: if your plot uses 'Default' colors from the style's prop_cycle,
            # call self.EchemFig.update_plot() so existing traces adopt the new line cycle:
            if self.category_combo.currentText() == "StyleFile":
                self.EchemFig.update_plot()
    
    def handle_export_figure(self, *_):
        """Opens a Save File dialog matching the chosen format and exports the figure."""
        fmt = self.export_format_combo.currentText().lower()
        file_filter = f"{fmt.upper()} Image (*.{fmt});;All Files (*)"
        
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Figure",
            f"echem_plot.{fmt}",
            file_filter
        )
        if not filepath:
            return

        if not filepath.lower().endswith(f".{fmt}"):
            filepath = f"{filepath}.{fmt}"

        self.EchemFig.export_figure(filepath)
    
    def open_ft_popup(self):
        # Replace with however you pull the current plotted x/y arrays from EchemFig
        if not getattr(self.EchemFig, "ln", None):
            print("Warning: Plot some data before running Fourier Transform.")
            return
        self.popups.get(self, "FT_data", data=self.EchemFig.ax)
    
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls:
            return

        path = urls[0].toLocalFile()
        if not path:
            return

        if os.path.isdir(path):
            self._save_last_dir(path)
            self.openFolder(path)
        elif os.path.isfile(path):
            self._save_last_dir(os.path.dirname(path))
            self.openFile(path)
    
    def _get_last_dir(self) -> str:
        return self.settings.value("paths/last_dir", "", type=str)

    def _save_last_dir(self, directory: str):
        if directory and os.path.isdir(directory):
            self.settings.setValue("paths/last_dir", directory)

    def _restore_preferences(self):
        # Export settings
        if hasattr(self, "plot_width"):
            self.plot_width.setValue(self.settings.value("export/width", 4.0, type=float))
        if hasattr(self, "plot_height"):
            self.plot_height.setValue(self.settings.value("export/height", 4.0, type=float))
        if hasattr(self, "export_dpi"):
            self.export_dpi.setValue(self.settings.value("export/dpi", 300, type=int))
        if hasattr(self, "export_format_combo"):
            fmt = self.settings.value("export/format", "png", type=str)
            idx = self.export_format_combo.findText(fmt)
            if idx >= 0:
                self.export_format_combo.setCurrentIndex(idx)

        # Last loaded .mplstyle file
        style_path = self.settings.value("style/mplstyle_path", "", type=str)
        if style_path and os.path.exists(style_path):
            self.EchemFig.load_style_file(style_path)

        # Dark figure toggle
        is_dark = self.settings.value("style/dark_fig", False, type=bool)
        if hasattr(self, "toolbar") and hasattr(self.toolbar, "dark_action"):
            self.toolbar.dark_action.setChecked(is_dark)
    
    def save_plot_preset(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Plot Preset", self._get_last_dir(), "JSON Preset (*.json)"
        )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"

        preset = {}
        for name, widget in self.__dict__.items():
            if isinstance(widget, QLineEdit):
                preset[name] = widget.text()
            elif isinstance(widget, QComboBox):
                preset[name] = widget.currentText()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                preset[name] = widget.value()
            elif isinstance(widget, QCheckBox):
                preset[name] = widget.isChecked()

        with open(path, "w", encoding="utf-8") as f:
            json.dump(preset, f, indent=2)
        print(f"Plot preset saved to {os.path.basename(path)}")

    def load_plot_preset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Plot Preset", self._get_last_dir(), "JSON Preset (*.json)"
        )
        if not path:
            return

        with open(path, "r", encoding="utf-8") as f:
            preset = json.load(f)
        
        # 1. Restore dependent parent dropdowns first (signals UNBLOCKED so child combos repopulate)
        if "category_combo" in preset and hasattr(self, "category_combo"):
            idx = self.category_combo.findText(str(preset["category_combo"]))
            if idx >= 0:
                self.category_combo.setCurrentIndex(idx)

        # 2. Skip runtime/session widgets that shouldn't be overwritten by a style preset
        skip_widgets = {"console_entry", "fig2ptselection_combo", "category_combo"}
        
        for name, val in preset.items():
            widget = getattr(self, name, None)
            if widget is None:
                continue
            widget.blockSignals(True)  # Prevent triggering update_plot() on every single field
            try:
                if isinstance(widget, QLineEdit):
                    widget.setText(str(val))
                elif isinstance(widget, QComboBox):
                    idx = widget.findText(str(val))
                    if idx >= 0:
                        widget.setCurrentIndex(idx)
                elif isinstance(widget, QSpinBox):
                    widget.setValue(int(val))
                elif isinstance(widget, QDoubleSpinBox):
                    widget.setValue(float(val))
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(bool(val))
            finally:
                widget.blockSignals(False)

        print(f"Plot preset loaded from {os.path.basename(path)}")
        self.EchemFig.update_plot()
        
    def closeEvent(self, event):
        """Automatically saves preferences when the user closes the window."""
        if self._input_loop is not None and self._input_loop.isRunning():
            self._last_console_text = ""
            self._input_loop.quit()
            
        if hasattr(self, "plot_width"):
            self.settings.setValue("export/width", self.plot_width.value())
        if hasattr(self, "plot_height"):
            self.settings.setValue("export/height", self.plot_height.value())
        if hasattr(self, "export_dpi"):
            self.settings.setValue("export/dpi", self.export_dpi.value())
        if hasattr(self, "export_format_combo"):
            self.settings.setValue("export/format", self.export_format_combo.currentText())

        if getattr(self.EchemFig, "user_style_path", None):
            self.settings.setValue("style/mplstyle_path", self.EchemFig.user_style_path)
        self.settings.setValue("style/dark_fig", getattr(self.EchemFig, "is_dark_fig", False))
        
        sys.stdout = sys.__stdout__
        super().closeEvent(event)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
