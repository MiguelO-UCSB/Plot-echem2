import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QStyle, 
                             QHBoxLayout, QSplitter, QTextEdit, QLineEdit, QMenu, QFileDialog)
from PyQt6.QtGui import (QAction, QIcon, QTextCursor, QColor, QPalette,
                         QImage, QPixmap, QPainter, QKeySequence)
from PyQt6.QtCore import Qt, pyqtSignal, QObject, QTimer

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

# ---------------------------------------------------------------- config

def resource_path(name):
    """Locate bundled data files in development and in a PyInstaller build."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / name

ICON_PATH = resource_path("assets/GUI logo.ico")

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

        copy_icon = self.create_themed_icon("assets/clipboard.png")
        refresh_icon = self.create_themed_icon("assets/refresh.png")
        dark_icon = self.create_themed_icon("assets/night-mode.png")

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
            
            qimg = QImage.fromData(buf.getvalue(), "PNG")
            QApplication.clipboard().setImage(qimg)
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
        
        
class MainWindow(QMainWindow, GUISetupMethods, extract_data):
    # Declare all custom signals here at the class level!
    cmap_changed = pyqtSignal(str, str, list)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Plot echem! (PyQt6 Edition)")
        self.resize(1600, 800)
        if ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(ICON_PATH)))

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
        # TODO: Add ScrollArea and TabWidgets here later
        
        # ---- Right Panel (EchemFrame / Plot) ----
        self.right_panel = QWidget()
        self.right_layout = QVBoxLayout(self.right_panel)
        
        # Create the maptlotlib FigureCanvas object,
        # which defines a single set of axes as self.ax.
        self.canvas = MplCanvas(self, width=4, height=4, dpi=100)
        
        # Initialize EchemFig by passing the canvas figure and self (as GUI)
        self.EchemFig = EchemFig(self.canvas.fig, self)
            
        # Create toolbar, passing canvas as first parament, parent (self, the MainWindow) as second.
        toolbar = CustomMplToolbar(self.canvas, self,
                                   refresh_callback=self.EchemFig.update_plot,
                                   toggle_dark_callback=self.EchemFig.set_dark_mode,)

        self.right_layout.addWidget(toolbar)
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
        self.console_input = QLineEdit()
        self.console_input.returnPressed.connect(self._on_enter)
        
        console_layout.addWidget(self.console_output)
        console_layout.addWidget(self.console_input)

        # Add splitters to main layout
        main_splitter.addWidget(self.top_splitter)
        main_splitter.addWidget(console_widget)
        main_layout.addWidget(main_splitter)

        # 3. Redirect stdout to the console
        sys.stdout = EmittingStream()
        sys.stdout.textWritten.connect(self.normalOutputWritten)

        print("GUI Initialized. Ready to plot.")
    
    def on_cmap_updated(self, category: str, cmap: str, custom_colors: list):
        """Slot that receives the custom signal whenever colormap settings change."""
        print(f"Plotting with Category: {category} | Cmap: {cmap} | Custom: {custom_colors}")
        # Trigger a plot redraw if desired:
        # self.update_plot()
    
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

    def _on_enter(self):
        text = self.console_input.text()
        print(f">> {text}")
        self.console_input.clear()
        # Handle input capture logic here
    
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
            
    def openFolder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Directory")
        if folder:
            print(f"Selected folder: {folder}")
            try:
                extracted_data, file_max = self.read_file(folder, True, self)
            except TypeError:
                print('test')
                return
            # print(file_max, extracted_data[0], extracted_data[1])
            
            if len(extracted_data) == 0:
                print('Error: No file .txt, .csv, .mat, .asc')
                return
            
            self.update_file_selection_menu(file_max)
            self.EchemFig.set_data_from_file(extracted_data, file_max)
            self.EchemFig.update_plot()
            
        else:
            print('Error: Folder not chosen')

    def openFile(self):
        file, _ = QFileDialog.getOpenFileName(self, "Open File", None,
                                              "All files (*);; Biologic/Autolab files (*.txt);; SECCM files (*.csv);; HEKA files (*.asc *.mat)")
        if file:
            print(f"Selected file: {file}")
            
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
    
    def closeEvent(self, event):
        """Handle window close."""
        sys.stdout = sys.__stdout__
        super().closeEvent(event)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
