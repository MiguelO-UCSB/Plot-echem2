import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QStyle, QHBoxLayout, QSplitter, QTextEdit,
                             QLineEdit, QMenu, QFileDialog, QComboBox, QLabel,
                             QSpinBox, QDoubleSpinBox, QCheckBox, QMessageBox)
from PyQt6.QtGui import (QAction, QIcon, QTextCursor, QColor, QPalette,
                         QImage, QPixmap, QPainter, QKeySequence)
from PyQt6.QtCore import (Qt, pyqtSignal, QObject, QTimer, QMimeData,
                          QByteArray, QSettings, QEventLoop)

from modules.Extract_data import extract_data
from modules.GUISetup import GUISetupMethods
from modules.Plotter import EchemFig
from modules.Popups import Popup_Generator
from modules.Toolbar import CustomMplToolbar
from matplotlib.backends.backend_qtagg import FigureCanvas
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector, RectangleSelector
import random
from pathlib import Path
import json
import pandas as pd
import numpy as np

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
        
class MainWindow(QMainWindow, GUISetupMethods, extract_data):
    # Declare all custom signals here at the class level!
    cmap_changed = pyqtSignal(str, str, list)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Plot echem! (PyQt6 Edition)")
        self.resize(1400, 1000)
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))

        # 1. Setup Menu Bar
        self.popups = Popup_Generator()
        self.setup_menus()
        
        # ---- Status Bar ----
        # self.setStatusBar(self.statusBar())
        self.status_file_label = QLabel("No dataset loaded")
        self.status_file_label.setStyleSheet("padding-right: 8px;")
        self.statusBar().addPermanentWidget(self.status_file_label)
        self.statusBar().showMessage("Ready")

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
        sys.stderr = sys.stdout
        
        self.settings = QSettings("EchemPlotter", "PlotEchem")
        self._restore_preferences()
        
        self.loaded_filenames = []
        self._int_span = None
        self._axis_box_selector = None
        self._axis_box_is_eis = False
        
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
        
        export_csv_action = QAction("Export Processed Data (.csv)...", self)
        export_csv_action.setStatusTip("Save the currently plotted (shifted/scaled) traces to CSV")
        export_csv_action.triggered.connect(self.export_processed_csv)
        file_menu.addAction(export_csv_action)
        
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
        self.fig2ptselection_combo.currentTextChanged.connect(self._on_file_selection_changed)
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
        if not self.loaded_filenames:
            return
        if text == "True":
            total = len(self.loaded_filenames)
            self.status_file_label.setText(f"Overlaying all {total} files")
        else:
            # Revert back to showing the currently selected single file
            self._on_file_selection_changed(self.fig2ptselection_combo.currentText())
            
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
    
    def _on_file_selection_changed(self, text: str):
        if not text or not self.loaded_filenames:
            return
        try:
            idx = int(text) - 1
            total = len(self.loaded_filenames)
            if 0 <= idx < total:
                fname = self.loaded_filenames[idx]
                self.status_file_label.setText(f"File {idx + 1}/{total}: {fname}")
            if idx >= total:
                self.status_file_label.setText(f"File {idx + 1}/{total}: {fname}")
        except ValueError:
            print("Error setting status bar")
            pass
        
        self.EchemFig.update_plot()
            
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
            
            supported_exts = ('.txt', '.csv', '.mat', '.asc', '.xlsx', '.xls')
            self.loaded_filenames = sorted([
                f for f in os.listdir(folder)
                if not f.startswith('.') and f.lower().endswith(supported_exts)
            ])
            self.update_file_selection_menu(file_max)
            self.EchemFig.set_data_from_file(extracted_data, file_max)
            self.EchemFig.update_plot()
            
            folder_name = os.path.basename(os.path.normpath(folder))
            self.status_file_label.setText(f"Folder: {folder_name} ({file_max} file{'s' if file_max != 1 else ''})")
            self.statusBar().showMessage(f"Loaded {file_max} files from {folder_name}", 4000)
            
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
            
            self.loaded_filenames = [os.path.basename(file)]
            self.update_file_selection_menu(1)
            self.EchemFig.set_data_from_file([extracted_data], 1)
            self.EchemFig.update_plot()
            
            filename = os.path.basename(file)
            # extracted_data[3] holds NUM_SWEEPS for both 'Norm' and 'EIS' records
            n_cycles = extracted_data[3] if extracted_data[-1] == "Norm" else extracted_data[5]
            cycle_str = f" ({n_cycles} cycle{'s' if n_cycles != 1 else ''})" if extracted_data[-1] == "Norm" else " (EIS)"

            self.status_file_label.setText(f"Loaded: {filename}{cycle_str}")
            self.statusBar().showMessage(f"Plotted {filename}", 4000)
            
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
    
    def export_processed_csv(self):
        """Exports visible plotted traces in a stacked format with Cycle and Label columns."""
        ax = self.EchemFig.ax
        lines = [
            ln for ln in ax.get_lines()
            if ln.get_visible() and len(ln.get_xdata()) > 2
        ]
        if not lines:
            QMessageBox.warning(self, "No Data", "No plotted data traces found to export.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Processed Data", self._get_last_dir(), "CSV File (*.csv)"
        )
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"

        x_lbl = ax.get_xlabel() or "X"
        y_lbl = ax.get_ylabel() or "Y"

        dfs = []
        for idx, ln in enumerate(lines, start=1):
            raw_label = ln.get_label()
            trace_label = raw_label if (raw_label and not raw_label.startswith("_")) else f"Trace {idx}"
            x_data = np.asarray(ln.get_xdata(), dtype=float)
            y_data = np.asarray(ln.get_ydata(), dtype=float)

            dfs.append(pd.DataFrame({
                x_lbl: x_data,
                y_lbl: y_data,
                "Cycle": idx,
                "Label": trace_label,
            }))

        out_df = pd.concat(dfs, ignore_index=True)
        out_df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Processed data exported to {os.path.basename(path)} ({len(lines)} trace(s)).")
        self.statusBar().showMessage(f"Exported {os.path.basename(path)}", 4000)
        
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
        # 1. Guard against opening the FFT popup with no data plotted
        if not self.EchemFig.ax.get_lines():
            QMessageBox.warning(
                self,
                "No Data Plotted",
                "Please load and plot a dataset before running a Fourier Transform."
            )
            return

        # 2. Check if the main plot is set to "I vs t"
        if self.IV_selection_combo.currentText() != "I vs t":
            reply = QMessageBox.question(
                self,
                "Switch Plot Type?",
                "Fourier Transform requires time-domain ('I vs t') data.\n\n"
                "Switch the main plot to 'I vs t' now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes
            )
            if reply == QMessageBox.StandardButton.Yes:
                # Setting currentText triggers update_plot() automatically if connected,
                # or calls update_plot() explicitly just in case signals were blocked
                self.IV_selection_combo.setCurrentText("I vs t")
                self.EchemFig.update_plot()
            else:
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
    
    def toggle_integration_span(self, checked: bool):
        if checked:
            # Deactivate Zoom/Pan/Measure so dragging selects the integration span cleanly
            if hasattr(self, "toolbar"):
                if self.toolbar._actions.get("zoom") and self.toolbar._actions["zoom"].isChecked():
                    self.toolbar.zoom()
                if self.toolbar._actions.get("pan") and self.toolbar._actions["pan"].isChecked():
                    self.toolbar.pan()
                if hasattr(self.toolbar, "measure_action") and self.toolbar.measure_action.isChecked():
                    self.toolbar.measure_action.setChecked(False)

            self._int_span = SpanSelector(
                self.EchemFig.ax,
                self._on_integration_span_selected,
                direction="horizontal",
                useblit=True,
                props=dict(alpha=0.25, facecolor="#55A868"),
                interactive=False,
            )
            self.statusBar().showMessage("Drag across the plot to select integration bounds...", 5000)
        else:
            if self._int_span is not None:
                self._int_span.set_active(False)
                self._int_span = None

    def _on_integration_span_selected(self, xmin: float, xmax: float):
        if abs(xmax - xmin) < 1e-12:
            return
        self.left_target.setText(f"{xmin:.4g}")
        self.right_target.setText(f"{xmax:.4g}")
        self.apply_integration.setCurrentText("True")

        # Turn off drag mode after selection so normal clicking resumes
        self.btn_span_integrate.setChecked(False)
        self.EchemFig.update_plot()
    
    def toggle_axis_box_selector(self, checked: bool, is_eis: bool = False):
        if checked:
            self._axis_box_is_eis = is_eis

            # Deactivate conflicting interactive tools
            if hasattr(self, "toolbar"):
                if self.toolbar._actions.get("zoom") and self.toolbar._actions["zoom"].isChecked():
                    self.toolbar.zoom()
                if self.toolbar._actions.get("pan") and self.toolbar._actions["pan"].isChecked():
                    self.toolbar.pan()
                if hasattr(self.toolbar, "measure_action") and self.toolbar.measure_action.isChecked():
                    self.toolbar.measure_action.setChecked(False)
            if hasattr(self, "btn_span_integrate") and self.btn_span_integrate.isChecked():
                self.btn_span_integrate.setChecked(False)

            # Uncheck the other tab's box-limits button if it was active
            other_btn = self.btn_box_limits if is_eis else getattr(self, "btn_box_limits_EIS", None)
            if other_btn is not None and other_btn.isChecked():
                other_btn.blockSignals(True)
                other_btn.setChecked(False)
                other_btn.blockSignals(False)

            self._axis_box_selector = RectangleSelector(
                self.EchemFig.ax,
                self._on_axis_box_selected,
                useblit=True,
                button=[1],
                minspanx=5,
                minspany=5,
                spancoords="pixels",
                props=dict(facecolor="#4C72B0", edgecolor="#4C72B0", alpha=0.2, fill=True),
                interactive=False,
            )
            self.statusBar().showMessage("Drag a box on the plot to set X and Y axis limits...", 5000)
        else:
            if self._axis_box_selector is not None:
                self._axis_box_selector.set_active(False)
                self._axis_box_selector = None

    def _on_axis_box_selected(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return

        xmin, xmax = sorted([eclick.xdata, erelease.xdata])
        ymin, ymax = sorted([eclick.ydata, erelease.ydata])

        if self._axis_box_is_eis:
            # Using .4g for EIS handles both small frequencies (0.01 Hz) and large impedances cleanly
            self.echem_xminval_EIS.setText(f"{xmin:.4g}")
            self.echem_xmaxval_EIS.setText(f"{xmax:.4g}")
            self.echem_yminval_EIS.setText(f"{ymin:.4g}")
            self.echem_ymaxval_EIS.setText(f"{ymax:.4g}")
            self.btn_box_limits_EIS.setChecked(False)
        else:
            self.echem_xminval.setText(f"{xmin:.1f}")
            self.echem_xmaxval.setText(f"{xmax:.1f}")
            self.echem_yminval.setText(f"{ymin:.1f}")
            self.echem_ymaxval.setText(f"{ymax:.1f}")
            self.btn_box_limits.setChecked(False)

        self.EchemFig.update_plot()

    def clear_axis_limits(self, is_eis: bool = False):
        """Clears Min/Max limit fields and refreshes the plot to restore auto-scaling."""
        if is_eis:
            self.echem_xminval_EIS.clear()
            self.echem_xmaxval_EIS.clear()
            self.echem_yminval_EIS.clear()
            self.echem_ymaxval_EIS.clear()
        else:
            self.echem_xminval.clear()
            self.echem_xmaxval.clear()
            self.echem_yminval.clear()
            self.echem_ymaxval.clear()

        self.EchemFig.update_plot()
        self.statusBar().showMessage("Axis limits cleared.", 3000)
        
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
        
        try:
            with open(path, "r", encoding="utf-8") as f:
                preset = json.load(f)
        except Exception as e:
            print(f'Error loading .json file: {e}')
            return
        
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
