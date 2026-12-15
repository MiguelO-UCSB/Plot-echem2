import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from PyQt6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QComboBox, QPushButton, QTabWidget,
    QGroupBox, QFileDialog, QApplication, QTableWidget, QTableWidgetItem,
    QSpinBox, QDialogButtonBox, QCheckBox
)
from PyQt6.QtGui import QImage, QFont, QPixmap, QPalette, QPainter
from PyQt6.QtCore import Qt

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib import ticker as mpl_ticker
from modules.Toolbar import CustomMplToolbar

# ---- Shared Constants ----
F_CONST = 96485.33212  # C/mol
R_CONST = 8.314462618  # J/mol·K

OVERLAY_OPTIONS = ['True', 'False']
EXPORT_FORMAT_TYPES = ['png', 'pdf', 'svg', 'jpg']
REV_OR_IRR = ['Reversible', 'Irreversible']
MICRO_OR_NP = ['Microelectrode', 'Nanoparticle on Microelectrode']
RING_OR_DISK = ['Limiting Disk Current', 'Limiting Ring Current']

# Combined diffusion coefficient (cm^2/s) and electron count (n)
REDOX_PROBES = {
    "Ru(NH₃)₆³⁺/²⁺": (8.43e-6, 1),
    "FcMeOH": (7.60e-6, 1),
    "Fe(CN)₆³⁻/⁴⁻": (6.67e-6, 1),
    "O₂": (2.0e-5, 2),
    "H⁺": (9.8e-5, 2),
    "H₂": (5.13e-5, 2),
    "Cu²⁺": (7.33e-6, 2),
    "IPA": (1.06e-6, 2),
}


def make_bold_font(size: int = 10) -> QFont:
    font = QFont()
    font.setPointSize(size)
    font.setBold(True)
    return font


def make_output_label(text: str = "—") -> QLabel:
    lbl = QLabel(text)
    font = lbl.font()       # Inherits native OS font (Segoe UI on Win, San Francisco on Mac)
    font.setPointSize(11)
    lbl.setFont(font)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl

def load_equation_label(self, filename: str, scale: float = 0.28) -> QLabel:
    """Loads an equation PNG, strips white backgrounds if present, and tints for Light/Dark mode."""
    lbl = QLabel()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, "Images", filename)
    pixmap = QPixmap(path)

    if pixmap.isNull():
        lbl.setText(f"[Missing image: {filename}]")
        return lbl

    new_w = int(pixmap.width() * scale)
    new_h = int(pixmap.height() * scale)
    scaled = pixmap.scaled(
        new_w, new_h,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation
    )

    # Check if the PNG has an opaque white background (top-left pixel is opaque & near-white)
    img = scaled.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = img.bits()
    ptr.setsize(img.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.width(), 4)).copy()

    if arr[0, 0, 3] > 250 and arr[0, 0, :3].mean() > 240:
        # Convert brightness to alpha: white -> transparent (0), black text -> opaque (255)
        gray = arr[:, :, :3].mean(axis=2)
        arr[:, :, 3] = (255 - gray).astype(np.uint8)
        data = arr.tobytes()
        clean_img = QImage(data, img.width(), img.height(), img.width() * 4, QImage.Format.Format_RGBA8888)
        scaled = QPixmap.fromImage(clean_img)

    # Tint non-transparent pixels to match the active theme's WindowText color
    target_color = self.palette().color(QPalette.ColorRole.WindowText)

    tinted = QPixmap(scaled.size())
    tinted.fill(Qt.GlobalColor.transparent)

    painter = QPainter(tinted)
    painter.drawPixmap(0, 0, scaled)  # <-- Fixed: draw `scaled`, not `pixmap`
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(tinted.rect(), target_color)
    painter.end()

    lbl.setPixmap(tinted)
    return lbl

# =====================================================================
# 1. Fourier Transform Data Popup
# =====================================================================
class FTdataPopup(QDialog):
    def __init__(self, parent=None, echem_data=None):
        super().__init__(parent)
        self.setWindowTitle("Fourier Transform Data")
        self.resize(1200, 800)
        self.data = echem_data

        self._init_ui()
        if self.data is not None:
            self.draw()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)

        # ---- Left Controls Panel ----
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_widget.setMaximumWidth(320)

        # Top Action & Peak Finding Section
        peak_group = QGroupBox("Find Peak Parameters")
        top_grid = QGridLayout(peak_group)

        top_grid.addWidget(QLabel("Prominence:"), 0, 0, Qt.AlignmentFlag.AlignRight)
        self.prominence = QLineEdit("0.1")
        top_grid.addWidget(self.prominence, 0, 1)

        top_grid.addWidget(QLabel("Distance:"), 1, 0, Qt.AlignmentFlag.AlignRight)
        self.distance = QLineEdit("10")
        top_grid.addWidget(self.distance, 1, 1)

        left_layout.addWidget(peak_group)

        # Inner Tabs (Axis & Export)
        tabs = QTabWidget()
        left_layout.addWidget(tabs)

        # -- Axis Tab --
        axis_tab = QWidget()
        axis_grid = QGridLayout(axis_tab)

        self.xlabel = QLineEdit("Frequency (Hz)")
        self.ylabel = QLineEdit("Amplitude")
        self.x_axis_tickmultiple = QLineEdit("")
        self.x_axis_minor_tickmultiple = QLineEdit("")
        self.echem_xminval = QLineEdit("")
        self.echem_xmaxval = QLineEdit("")
        self.y_axis_tickmultiple = QLineEdit("")
        self.y_axis_minor_tickmultiple = QLineEdit("")
        self.echem_yminval = QLineEdit("")
        self.echem_ymaxval = QLineEdit("")
        self.div_const = QLineEdit("1")

        axis_grid.addWidget(QLabel("X-axis label:"), 0, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.xlabel, 0, 1, 1, 3)
        axis_grid.addWidget(QLabel("Y-axis label:"), 1, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.ylabel, 1, 1, 1, 3)

        axis_grid.addWidget(QLabel("X major tick:"), 2, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.x_axis_tickmultiple, 2, 1, 1, 3)
        axis_grid.addWidget(QLabel("X minor tick:"), 3, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.x_axis_minor_tickmultiple, 3, 1, 1, 3)
        axis_grid.addWidget(QLabel("X Min:"), 4, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.echem_xminval, 4, 1)
        axis_grid.addWidget(QLabel("X Max:"), 4, 2, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.echem_xmaxval, 4, 3)

        axis_grid.addWidget(QLabel("Y major tick:"), 5, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.y_axis_tickmultiple, 5, 1, 1, 3)
        axis_grid.addWidget(QLabel("Y minor tick:"), 6, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.y_axis_minor_tickmultiple, 6, 1, 1, 3)
        axis_grid.addWidget(QLabel("Y Min:"), 7, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.echem_yminval, 7, 1)
        axis_grid.addWidget(QLabel("Y Max:"), 7, 2, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.echem_ymaxval, 7, 3)

        axis_grid.addWidget(QLabel("Y divide const:"), 8, 0, Qt.AlignmentFlag.AlignRight)
        axis_grid.addWidget(self.div_const, 8, 1, 1, 3)
        axis_grid.setRowStretch(9, 1)

        tabs.addTab(axis_tab, "Axis")

        # -- Export Tab --
        export_tab = QWidget()
        export_grid = QGridLayout(export_tab)

        self.transparency_combo = QComboBox()
        self.transparency_combo.addItems(OVERLAY_OPTIONS)
        self.transparency_combo.setCurrentIndex(1)  # False

        self.dpi_field = QLineEdit("300")

        self.export_format_combo = QComboBox()
        self.export_format_combo.addItems(EXPORT_FORMAT_TYPES)

        export_grid.addWidget(QLabel("Transparent:"), 0, 0, Qt.AlignmentFlag.AlignRight)
        export_grid.addWidget(self.transparency_combo, 0, 1)
        export_grid.addWidget(QLabel("DPI:"), 1, 0, Qt.AlignmentFlag.AlignRight)
        export_grid.addWidget(self.dpi_field, 1, 1)
        export_grid.addWidget(QLabel("Format:"), 2, 0, Qt.AlignmentFlag.AlignRight)
        export_grid.addWidget(self.export_format_combo, 2, 1)
        export_grid.setRowStretch(3, 1)

        tabs.addTab(export_tab, "Export")

        # ---- Right Plot Panel ----
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        self.fig2 = Figure(figsize=(4, 4), dpi=140)
        self.ax_fft = self.fig2.add_subplot(111)
        self.canvas = FigureCanvas(self.fig2)
        self.toolbar = CustomMplToolbar(self.canvas, self,
                                   refresh_callback=self.redraw,
                                   toggle_dark_callback=self.set_dark_mode,)
        
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)
        
        # Match the main plotter's current dark mode state on open
        initial_dark = False
        if self.parent() is not None and hasattr(self.parent(), "EchemFig"):
            initial_dark = getattr(self.parent().EchemFig, "is_dark_fig", False)
        self.is_dark_fig = initial_dark
        self.toolbar.dark_action.setChecked(initial_dark)
        
        main_layout.addWidget(left_widget)
        main_layout.addWidget(right_widget, stretch=1)

    def set_data(self, echem_data):
        """Updates the dataset when reopened with new data and redraws."""
        self.data = echem_data
        self.redraw()

    def redraw(self):
        if self.data is None:
            print("Error: No data available for Fourier Transform.")
            return
        print("Fourier Transform Plot Redrawn")
        self.ax_fft.cla()
        self.draw()

    def draw(self):
        lines = [ln for ln in self.data.get_lines() if len(ln.get_xdata()) > 1]
        x_combined = np.concatenate([np.asarray(ln.get_xdata(), dtype=float) for ln in lines])
        y_combined = np.concatenate([np.asarray(ln.get_ydata(), dtype=float) for ln in lines])

        if x_combined.size == 0:
            print("Warning: No data points found in the plotted line.")
            return

        sort_idx = np.argsort(x_combined)
        x_sorted = x_combined[sort_idx]
        y_sorted = y_combined[sort_idx]

        dx = np.mean(np.diff(x_sorted))
        N = len(y_sorted)

        freqs = np.fft.fftfreq(N, d=dx)
        fft_vals = np.fft.fft(y_sorted)

        mask = freqs >= 0
        freqs = freqs[mask]
        fft_vals = np.abs(fft_vals[mask])

        try:
            div_c = float(self.div_const.text())
            if div_c == 0:
                div_c = 1.0
        except ValueError:
            div_c = 1.0

        scaled_fft = fft_vals / div_c
        self.ax_fft.plot(freqs, scaled_fft, lw=2)
        self.find_peaks_and_annotate(freqs, scaled_fft)

        self.ax_fft.set_xlabel(self.xlabel.text())
        self.ax_fft.set_ylabel(self.ylabel.text())
        self.update_plotlim()
        # Re-apply theme colors so labels/ticks/spines match Light or Dark mode
        self._apply_theme()

        # Prevent ticks and axis labels from clipping off the canvas
        self.fig2.tight_layout()
        self.canvas.draw_idle()

        # Reset the toolbar's Home view to the newly drawn FFT limits
        if hasattr(self, "toolbar"):
            self.toolbar.update()
            self.toolbar.push_current()

    def update_plotlim(self):
        xmin, xmax = self.echem_xminval.text().strip(), self.echem_xmaxval.text().strip()
        ymin, ymax = self.echem_yminval.text().strip(), self.echem_ymaxval.text().strip()

        if xmin and xmax:
            try:
                self.ax_fft.set_xlim(float(xmin), float(xmax))
            except Exception as e:
                print(f"Skipping x-axis limit due to error: {e}")

        if ymin and ymax:
            try:
                self.ax_fft.set_ylim(float(ymin), float(ymax))
            except Exception as e:
                print(f"Skipping y-axis limit due to error: {e}")

        self._apply_locator(self.ax_fft.xaxis, self.ax_fft.get_xlim(), self.x_axis_tickmultiple.text().strip(), major=True, name="major x")
        self._apply_locator(self.ax_fft.yaxis, self.ax_fft.get_ylim(), self.y_axis_tickmultiple.text().strip(), major=True, name="major y")
        self._apply_locator(self.ax_fft.xaxis, self.ax_fft.get_xlim(), self.x_axis_minor_tickmultiple.text().strip(), major=False, name="minor x")
        self._apply_locator(self.ax_fft.yaxis, self.ax_fft.get_ylim(), self.y_axis_minor_tickmultiple.text().strip(), major=False, name="minor y")

    def _apply_locator(self, axis, lims, step_str: str, major: bool, name: str):
        if not step_str:
            return
        try:
            step = float(step_str)
            n_ticks = abs((lims[1] - lims[0]) / step)
            if n_ticks > 100:
                print(f"Error: Too many {name}-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                locator = mpl_ticker.AutoLocator()
            else:
                locator = mpl_ticker.MultipleLocator(step)
            if major:
                axis.set_major_locator(locator)
            else:
                axis.set_minor_locator(locator)
        except Exception as e:
            print(f"Skipping {name}-tick multiple due to error: {e}")

    def find_peaks_and_annotate(self, freqs_fil, ft_V_fil):
        try:
            prominence_ = float(self.prominence.text())
            distance_ = float(self.distance.text())
            peaks1, _ = find_peaks(np.abs(ft_V_fil), prominence=prominence_, distance=distance_)
        except Exception as e:
            print(f"Error: Could not find peak locations: {e}")
            return

        if len(peaks1) == 0:
            print("No peaks found. Change prominence.")
            return

        deduped = []
        min_step = 1
        current_group = [peaks1[0]]
        for i in range(1, len(peaks1)):
            if freqs_fil[peaks1[i]] - freqs_fil[current_group[-1]] <= min_step:
                current_group.append(peaks1[i])
            else:
                deduped.append(max(current_group, key=lambda idx: abs(ft_V_fil[idx])))
                current_group = [peaks1[i]]

        if current_group:
            deduped.append(max(current_group, key=lambda idx: abs(ft_V_fil[idx])))

        self.ax_fft.plot(
            freqs_fil[deduped], np.abs(ft_V_fil)[deduped],
            color='r', marker='o', markersize=5, linewidth=0, zorder=5
        )
        
        text_color = "#e0e0e0" if getattr(self, "is_dark_fig", False) else "#000000"
        
        for idx in deduped:
            # Remove or raise the 60 Hz limit if you want to label 60 Hz / 120 Hz noise peaks
            if freqs_fil[idx] <= 60:
                self.ax_fft.annotate(
                    f"{round(freqs_fil[idx], 2)} Hz",
                    xy=(freqs_fil[idx], abs(ft_V_fil[idx])),
                    xytext=(5, 3),                    # 5 px right, 3 px up (scale-independent)
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=11,
                    color=text_color,
                    clip_on=True,                     # Hides label cleanly when outside xlim/ylim
                )

    def save(self):
        fmt = self.export_format_combo.currentText().lower()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export FFT Plot", f"fft_plot.{fmt}", f"{fmt.upper()} (*.{fmt});;All Files (*)"
        )
        if not path:
            print("Error: plot not saved")
            return
        if not path.lower().endswith(f".{fmt}"):
            path = f"{path}.{fmt}"

        transparency = (self.transparency_combo.currentText() == "True")
        try:
            dpi_val = int(self.dpi_field.text())
        except ValueError:
            dpi_val = 300

        self.fig2.savefig(path, transparent=transparency, dpi=dpi_val, format=fmt)
        print(f"Plot exported as {fmt} to {path}")
    
    def set_dark_mode(self, enabled: bool):
        """Called by CustomMplToolbar's dark_action toggle."""
        self.is_dark_fig = enabled
        self._apply_theme()
        self.canvas.draw_idle()

    def _apply_theme(self):
        """Applies light or dark colors to the FFT figure and axes."""
        if self.is_dark_fig:
            fig_bg = "#1e1e1e"
            ax_bg = "#1e1e1e"
            fg_color = "#e0e0e0"
        else:
            fig_bg = "#ffffff"
            ax_bg = "#ffffff"
            fg_color = "#000000"

        self.fig2.patch.set_facecolor(fig_bg)

        for ax in self.fig2.axes:
            ax.set_facecolor(ax_bg)
            ax.title.set_color(fg_color)
            ax.xaxis.label.set_color(fg_color)
            ax.yaxis.label.set_color(fg_color)
            ax.tick_params(axis="both", which="both", colors=fg_color, labelcolor=fg_color)

            for spine in ax.spines.values():
                spine.set_edgecolor(fg_color)
            
            for txt in ax.texts:
                txt.set_color(fg_color)
                
            leg = ax.get_legend()
            if leg is not None:
                leg.get_frame().set_facecolor(ax_bg)
                leg.get_frame().set_edgecolor(fg_color)
                for txt in leg.get_texts():
                    txt.set_color(fg_color)
                if leg.get_title() is not None:
                    leg.get_title().set_color(fg_color)


# =====================================================================
# 2. Reference Electrode & Unit Converter Popup
# =====================================================================
class ReferenceElecConvPopup(QDialog):
    REF_POTENTIALS = {
        "NHE (Normal Hydrogen Electrode)": 0.0000,
        "SHE (Standard Hydrogen Electrode)": 0.0000,
        "SCE (Saturated Calomel Electrode)": 0.2412,
        "Calomel (0.1 M KCl)": 0.3337,
        "Calomel (1.0 M KCl)": 0.2801,
        "Ag/AgCl (Saturated KCl)": 0.197,
        "Ag/AgCl (0.1 M KCl)": 0.2881,
        "Ag/AgCl (1.0 M KCl)": 0.235,
        "Hg/Hg₂SO₄ (Saturated K₂SO₄)": 0.640,
        "Hg/HgO (0.1 M NaOH)": 0.149,
        "Hg/HgO (1.0 M NaOH)": 0.108,
        "Fc/Fc⁺ (Ferrocene/Ferrocenium in MeCN)": 0.640,
    }

    REF_POTENTIALS_RHE = {
        "SHE (Standard Hydrogen Electrode)": 0,
        "RHE (Reversible Hydrogen Electrode)": 0,
    }

    UNIT_DIC = {
        "Peta (P)": 1e15,
        "Tera (T)": 1e12,
        "Giga (G)": 1e9,
        "Mega (M)": 1e6,
        "Kilo (k)": 1e3,
        "Hecto (h)": 1e2,
        "Deka (da)": 1e1,
        " - ": 1,
        "Deci (d)": 1e-1,
        "Centi (c)": 1e-2,
        "Milli (m)": 1e-3,
        "Micro (µ)": 1e-6,
        "Nano (n)": 1e-9,
        "Pico (p)": 1e-12,
        "Femto (f)": 1e-15,
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Reference Electrode and Units Converter")
        self._init_ui()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.addWidget(self._build_standard_column())
        main_layout.addWidget(self._build_rhe_column())
        main_layout.addWidget(self._build_unit_column())

    # -- Column 1: Standard Reference Electrodes --
    def _build_standard_column(self) -> QWidget:
        col = QWidget()
        layout = QVBoxLayout(col)

        title = QLabel("Standard")
        title.setFont(make_bold_font(11))
        layout.addWidget(title)

        in_group = QGroupBox("Input")
        in_grid = QGridLayout(in_group)
        self.input_potential = QLineEdit("0")
        self.input_potential.returnPressed.connect(self.convert_potentials)
        self.input_ref = QComboBox()
        self.input_ref.addItems(self.REF_POTENTIALS.keys())
        self.input_ref.setCurrentIndex(2)  # Default to SCE

        in_grid.addWidget(QLabel("Potential (V):"), 0, 0)
        in_grid.addWidget(self.input_potential, 0, 1)
        in_grid.addWidget(QLabel("Reference:"), 1, 0)
        in_grid.addWidget(self.input_ref, 1, 1)
        layout.addWidget(in_group)

        btn = QPushButton("Convert")
        btn.clicked.connect(self.convert_potentials)
        layout.addWidget(btn)

        out_group = QGroupBox("Converted Potentials")
        out_grid = QGridLayout(out_group)
        self.output_labels_std = {}
        for i, name in enumerate(self.REF_POTENTIALS):
            out_grid.addWidget(QLabel(f"{name}:"), i, 0)
            lbl = make_output_label("--.--")
            out_grid.addWidget(lbl, i, 1)
            self.output_labels_std[name] = lbl
        layout.addWidget(out_group)
        layout.addStretch()
        return col

    def convert_potentials(self):
        try:
            e_in = float(self.input_potential.text())
            ref_vs_nhe = self.REF_POTENTIALS[self.input_ref.currentText()]
            e_vs_nhe = e_in + ref_vs_nhe
            for name, val in self.REF_POTENTIALS.items():
                self.output_labels_std[name].setText(f"{e_vs_nhe - val:.4f} V")
        except ValueError:
            for lbl in self.output_labels_std.values():
                lbl.setText("Invalid Input")

    # -- Column 2: RHE (pH-dependent) --
    def _build_rhe_column(self) -> QWidget:
        col = QWidget()
        layout = QVBoxLayout(col)

        title = QLabel("RHE - pH dependent")
        title.setFont(make_bold_font(11))
        layout.addWidget(title)

        in_group = QGroupBox("Input")
        in_grid = QGridLayout(in_group)
        self.input_potential_rhe = QLineEdit("0")
        self.input_potential_rhe.returnPressed.connect(self.convert_rhe_potentials)
        self.input_ref_rhe = QComboBox()
        self.input_ref_rhe.addItems(self.REF_POTENTIALS_RHE.keys())
        self.temperature = QLineEdit("298")
        self.temperature.returnPressed.connect(self.convert_rhe_potentials)
        self.pH = QLineEdit("1")
        self.pH.returnPressed.connect(self.convert_rhe_potentials)

        in_grid.addWidget(QLabel("Potential (V):"), 0, 0)
        in_grid.addWidget(self.input_potential_rhe, 0, 1)
        in_grid.addWidget(QLabel("Reference:"), 1, 0)
        in_grid.addWidget(self.input_ref_rhe, 1, 1)
        in_grid.addWidget(QLabel("Temperature (K):"), 2, 0)
        in_grid.addWidget(self.temperature, 2, 1)
        in_grid.addWidget(QLabel("pH:"), 3, 0)
        in_grid.addWidget(self.pH, 3, 1)
        layout.addWidget(in_group)

        btn = QPushButton("Convert")
        btn.clicked.connect(self.convert_rhe_potentials)
        layout.addWidget(btn)

        out_group = QGroupBox("Converted Potential")
        out_grid = QGridLayout(out_group)
        self.output_labels_rhe = {}
        for i, name in enumerate(self.REF_POTENTIALS_RHE):
            out_grid.addWidget(QLabel(f"{name}:"), i, 0)
            lbl = make_output_label("--.--")
            out_grid.addWidget(lbl, i, 1)
            self.output_labels_rhe[name] = lbl
        layout.addWidget(out_group)
        layout.addStretch()
        return col

    def convert_rhe_potentials(self):
        try:
            e_in = float(self.input_potential_rhe.text())
            ref_name = self.input_ref_rhe.currentText()
            pH_ = float(self.pH.text())
            temp = float(self.temperature.text())
            shift = np.log(10) * 8.31446261815324 * temp * pH_ / 96485.33128

            if ref_name == "SHE (Standard Hydrogen Electrode)":
                self.output_labels_rhe["SHE (Standard Hydrogen Electrode)"].setText(f"{e_in:.4f} V")
                self.output_labels_rhe["RHE (Reversible Hydrogen Electrode)"].setText(f"{e_in + shift:.4f} V")
            else:
                self.output_labels_rhe["RHE (Reversible Hydrogen Electrode)"].setText(f"{e_in:.4f} V")
                self.output_labels_rhe["SHE (Standard Hydrogen Electrode)"].setText(f"{e_in - shift:.4f} V")
        except ValueError:
            for lbl in self.output_labels_rhe.values():
                lbl.setText("Invalid Input")

    # -- Column 3: Metric Unit Converter --
    def _build_unit_column(self) -> QWidget:
        col = QWidget()
        layout = QVBoxLayout(col)

        title = QLabel("Unit Converter")
        title.setFont(make_bold_font(11))
        layout.addWidget(title)

        in_group = QGroupBox("Input")
        in_grid = QGridLayout(in_group)
        self.input_unit_val = QLineEdit("1")
        self.input_unit_val.returnPressed.connect(self.convert_units)
        self.input_unit_combo = QComboBox()
        self.input_unit_combo.addItems(self.UNIT_DIC.keys())
        self.input_unit_combo.setCurrentIndex(7)  # Default to " - " (1)

        in_grid.addWidget(self.input_unit_val, 0, 0)
        in_grid.addWidget(self.input_unit_combo, 0, 1)
        layout.addWidget(in_group)

        btn = QPushButton("Convert")
        btn.clicked.connect(self.convert_units)
        layout.addWidget(btn)

        out_group = QGroupBox("Converted Units")
        out_grid = QGridLayout(out_group)
        self.output_labels_unit = {}
        for i, name in enumerate(self.UNIT_DIC):
            out_grid.addWidget(QLabel(f"{name}:"), i, 0)
            lbl = make_output_label("--")
            out_grid.addWidget(lbl, i, 1)
            self.output_labels_unit[name] = lbl
        layout.addWidget(out_group)
        layout.addStretch()
        return col

    def convert_units(self):
        try:
            val = float(self.input_unit_val.text())
            scale = self.UNIT_DIC[self.input_unit_combo.currentText()]
            base_val = val * scale

            for name, factor in self.UNIT_DIC.items():
                converted = base_val / factor
                abs_num = abs(converted)
                if abs_num >= 1e4 or (0 < abs_num < 1e-4):
                    self.output_labels_unit[name].setText(f"{converted:.3e}")
                else:
                    self.output_labels_unit[name].setText(f"{converted:.3f}")
        except ValueError:
            for lbl in self.output_labels_unit.values():
                lbl.setText("Invalid Input")


# =====================================================================
# 3. Macrodisk Randles–Ševčík Calculator Popup
# =====================================================================
class MacroRSPopup(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Macrodisk Randles–Ševčík Calculator")
        self._init_ui()
        self.update_diff_entry(self.redox_combo.currentText())

    def _init_ui(self):
        main_layout = QGridLayout(self)

        # ---- Equations Header ----
        lbl_rev = QLabel("Reversible")
        lbl_rev.setFont(make_bold_font())
        main_layout.addWidget(lbl_rev, 0, 0)
        main_layout.addWidget(load_equation_label(self, "Rev_macro.png"), 1, 0)

        desc = QLabel(
            "where Ip is the peak current, n is the number of electrons, F is Faraday's constant, "
            "A is the area of the working electrode, D is the diffusion coefficient of reactants "
            "with bulk concentration [A]bulk, and υ is the scan rate."
        )
        desc.setWordWrap(True)
        main_layout.addWidget(desc, 1, 1, 3, 1, Qt.AlignmentFlag.AlignVCenter)

        lbl_irr = QLabel("Irreversible")
        lbl_irr.setFont(make_bold_font())
        main_layout.addWidget(lbl_irr, 2, 0)
        main_layout.addWidget(load_equation_label(self, "Irr_macro.png"), 3, 0)

        # ---- Inputs Group ----
        in_group = QGroupBox("Randles–Ševčík Inputs")
        in_grid = QGridLayout(in_group)

        self.rev_combo = QComboBox()
        self.rev_combo.addItems(REV_OR_IRR)
        self.rev_combo.currentTextChanged.connect(
            lambda txt: self.alpha_entry.setEnabled(txt == "Irreversible")
        )

        self.alpha_entry = QLineEdit("0.3")
        self.alpha_entry.setEnabled(False)  # Disabled while Reversible is selected
        self.temp_entry = QLineEdit("298")

        self.redox_combo = QComboBox()
        self.redox_combo.addItems(list(REDOX_PROBES.keys()) + ["Custom"])
        self.redox_combo.currentTextChanged.connect(self.update_diff_entry)

        self.diff_entry = QLineEdit()
        self.n_entry = QLineEdit()
        self.peakcurrent_entry = QLineEdit("1.743e-5")
        self.conc_entry = QLineEdit("1e-3")
        self.scan_rate_entry = QLineEdit("0.1")
        self.diam_entry = QLineEdit("3.0")

        rows = [
            ("Option:", self.rev_combo, ""),
            ("Alpha - α:", self.alpha_entry, ""),
            ("Temperature - T:", self.temp_entry, "K"),
            ("Redox Probe:", self.redox_combo, ""),
            ("Diffusion coeff. - D:", self.diff_entry, "cm²/s"),
            ("Number of electrons - n:", self.n_entry, ""),
            ("Peak current - Ip:", self.peakcurrent_entry, "A"),
            ("Concentration - [A]bulk:", self.conc_entry, "M"),
            ("Scan rate - υ:", self.scan_rate_entry, "V/s"),
            ("Diameter of WE:", self.diam_entry, "mm"),
        ]
        for r, (label_txt, widget, unit) in enumerate(rows):
            in_grid.addWidget(QLabel(label_txt), r, 0, Qt.AlignmentFlag.AlignRight)
            in_grid.addWidget(widget, r, 1)
            if unit:
                in_grid.addWidget(QLabel(unit), r, 2)

        btn_calc = QPushButton("Calculate")
        btn_calc.clicked.connect(self.calculate_all)
        in_grid.addWidget(btn_calc, len(rows), 0, 1, 3)

        main_layout.addWidget(in_group, 4, 0)

        # ---- Outputs Group ----
        out_group = QGroupBox("Calculated Outputs")
        out_grid = QGridLayout(out_group)
        self.output_labels = {}
        for i, name in enumerate(["Peak current", "Concentration", "Area", "Diameter", "Diffusion coeff."]):
            out_grid.addWidget(QLabel(f"{name}:"), i, 0, Qt.AlignmentFlag.AlignRight)
            lbl = make_output_label("—")
            out_grid.addWidget(lbl, i, 1)
            self.output_labels[name] = lbl
        out_grid.setRowStretch(5, 1)

        main_layout.addWidget(out_group, 4, 1)

    def update_diff_entry(self, selected: str):
        if selected == "Custom":
            self.diff_entry.setEnabled(True)
            self.n_entry.setEnabled(True)
        else:
            D, n = REDOX_PROBES[selected]
            self.diff_entry.setText(str(D))
            self.n_entry.setText(str(n))
            self.diff_entry.setEnabled(False)
            self.n_entry.setEnabled(False)

    def calculate_all(self):
        try:
            T = float(self.temp_entry.text())
            D = float(self.diff_entry.text())
            n = float(self.n_entry.text())
            a = float(self.alpha_entry.text())
            C_M = float(self.conc_entry.text())
            v = float(self.scan_rate_entry.text())
            d_mm = float(self.diam_entry.text())
            Ip = float(self.peakcurrent_entry.text())
        except ValueError:
            print("Invalid input detected.")
            return

        if T <= 0 or C_M <= 0 or v <= 0 or d_mm <= 0 or D <= 0 or n <= 0:
            print("Invalid or missing values.")
            return

        C = C_M * 1e-3  # M -> mol/cm³
        r_cm = (d_mm / 2.0) / 10.0
        A = np.pi * r_cm ** 2

        if self.rev_combo.currentText() == 'Reversible':
            pref = 0.446 * n * F_CONST
        else:
            pref = 0.496 * n * F_CONST * a

        sqrt_term = np.sqrt((n * F_CONST * v * D) / (R_CONST * T))
        Ip_calc = pref * A * C * sqrt_term
        C_calc = Ip / (pref * A * sqrt_term)
        A_calc = Ip / (pref * C * sqrt_term)
        D_calc = (Ip / (pref * A * C * np.sqrt((n * F_CONST * v) / (R_CONST * T)))) ** 2

        self.output_labels["Peak current"].setText(f"{Ip_calc:.3e} A, {Ip_calc*1e3:.3g} mA, {Ip_calc*1e6:.3g} μA")
        self.output_labels["Concentration"].setText(f"{C_calc/1e-3:.3e} M, {C_calc*1e6:.3g} mM")
        self.output_labels["Area"].setText(f"{A_calc:.3e} cm²")
        self.output_labels["Diameter"].setText(f"{np.sqrt(A_calc/np.pi)*20:.3g} mm")
        self.output_labels["Diffusion coeff."].setText(f"{D_calc:.3e} cm²/s")


# =====================================================================
# 4. Macrodisk and Ring Levich Calculator Popup
# =====================================================================
class MacroLevichPopup(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Macrodisk and Ring Levich Calculator")
        self._init_ui()
        self.update_diff_entry(self.redox_combo.currentText())

    def _init_ui(self):
        main_layout = QGridLayout(self)

        # ---- Equations Header ----
        lbl_ring = QLabel("Limiting Ring Current")
        lbl_ring.setFont(make_bold_font())
        main_layout.addWidget(lbl_ring, 0, 0)
        main_layout.addWidget(load_equation_label(self, "Ring_RDE_macro.png"), 1, 0)

        desc = QLabel(
            "where i is the limiting current, n is the number of electrons, F is Faraday's constant, "
            "D is the diffusion coefficient of reactants with bulk concentration [A]bulk, "
            "ω is the angular rotation rate, and υ is the kinematic viscosity."
        )
        desc.setWordWrap(True)
        main_layout.addWidget(desc, 1, 1, 3, 1, Qt.AlignmentFlag.AlignVCenter)

        lbl_disk = QLabel("Limiting Disk Current")
        lbl_disk.setFont(make_bold_font())
        main_layout.addWidget(lbl_disk, 2, 0)
        main_layout.addWidget(load_equation_label(self, "Disk_RDE_macro.png"), 3, 0)

        # ---- Inputs Group ----
        in_group = QGroupBox("Levich Inputs")
        in_grid = QGridLayout(in_group)

        self.levich_combo = QComboBox()
        self.levich_combo.addItems(RING_OR_DISK)

        self.redox_combo = QComboBox()
        self.redox_combo.addItems(list(REDOX_PROBES.keys()) + ["Custom"])
        self.redox_combo.currentTextChanged.connect(self.update_diff_entry)

        self.diff_entry = QLineEdit()
        self.n_entry = QLineEdit()
        self.rotation_entry = QLineEdit("100")
        self.viscosity_entry = QLineEdit("0.01")
        self.limiting_curr_entry = QLineEdit("1.221e-5")
        self.conc_entry = QLineEdit("1e-3")
        self.diam_entry = QLineEdit("3.0")
        self.inner_rad_entry = QLineEdit("1")
        self.outer_rad_entry = QLineEdit("3")

        rows = [
            ("Option:", self.levich_combo, ""),
            ("Redox Probe:", self.redox_combo, ""),
            ("Diffusion coeff. - D:", self.diff_entry, "cm²/s"),
            ("Number of electrons - n:", self.n_entry, ""),
            ("Rotation rate - ω:", self.rotation_entry, "rpm"),
            ("Kinematic Viscosity - υ:", self.viscosity_entry, "cm²/s"),
            ("Limiting current - i:", self.limiting_curr_entry, "A"),
            ("Concentration - [A]bulk:", self.conc_entry, "M"),
            ("Diameter of Disk:", self.diam_entry, "mm"),
            ("Inner Radius of Ring:", self.inner_rad_entry, "cm"),
            ("Outer Radius of Ring:", self.outer_rad_entry, "cm"),
        ]
        for r, (label_txt, widget, unit) in enumerate(rows):
            in_grid.addWidget(QLabel(label_txt), r, 0, Qt.AlignmentFlag.AlignRight)
            in_grid.addWidget(widget, r, 1)
            if unit:
                in_grid.addWidget(QLabel(unit), r, 2)

        btn_calc = QPushButton("Calculate")
        btn_calc.clicked.connect(self.calculate_all)
        in_grid.addWidget(btn_calc, len(rows), 0, 1, 3)

        main_layout.addWidget(in_group, 4, 0)

        # ---- Outputs Group ----
        out_group = QGroupBox("Calculated Outputs")
        out_grid = QGridLayout(out_group)
        self.output_labels = {}
        for i, name in enumerate(["Limiting current", "Concentration", "Diffusion coeff."]):
            out_grid.addWidget(QLabel(f"{name}:"), i, 0, Qt.AlignmentFlag.AlignRight)
            lbl = make_output_label("—")
            out_grid.addWidget(lbl, i, 1)
            self.output_labels[name] = lbl
        out_grid.setRowStretch(3, 1)

        main_layout.addWidget(out_group, 4, 1)

    def update_diff_entry(self, selected: str):
        if selected == "Custom":
            self.diff_entry.setEnabled(True)
            self.n_entry.setEnabled(True)
        else:
            D, n = REDOX_PROBES[selected]
            self.diff_entry.setText(str(D))
            self.n_entry.setText(str(n))
            self.diff_entry.setEnabled(False)
            self.n_entry.setEnabled(False)

    def calculate_all(self):
        try:
            w = float(self.rotation_entry.text())
            D = float(self.diff_entry.text())
            n = float(self.n_entry.text())
            v = float(self.viscosity_entry.text())
            C_M = float(self.conc_entry.text())
            inner_ring = float(self.inner_rad_entry.text())
            outer_ring = float(self.outer_rad_entry.text())
            d_mm = float(self.diam_entry.text())
            I = float(self.limiting_curr_entry.text())
        except ValueError:
            print("Invalid input detected.")
            return

        if w <= 0 or C_M <= 0 or v <= 0 or d_mm <= 0 or inner_ring <= 0 or outer_ring <= inner_ring:
            print("Invalid or missing values.")
            return

        C = C_M * 1e-3  # M -> mol/cm³
        r_cm = (d_mm / 2.0) / 10.0
        A = np.pi * r_cm ** 2
        A_ring = np.pi * (outer_ring ** 3 - inner_ring ** 3) ** (2 / 3)
        w_rad = w * 2 * np.pi / 60.0

        area = A if self.levich_combo.currentText() == "Limiting Disk Current" else A_ring
        base = 0.62 * n * F_CONST * area * (w_rad ** 0.5) * (v ** (-1 / 6))

        Ip_calc = base * (D ** (2 / 3)) * C
        C_calc = I / (base * (D ** (2 / 3)))
        D_calc = (I / (base * C)) ** 1.5

        self.output_labels["Limiting current"].setText(f"{Ip_calc:.3e} A, {Ip_calc*1e3:.3g} mA, {Ip_calc*1e6:.3g} μA")
        self.output_labels["Concentration"].setText(f"{C_calc/1e-3:.3e} M, {C_calc*1e6:.3g} mM")
        self.output_labels["Diffusion coeff."].setText(f"{D_calc:.3e} cm²/s")


# =====================================================================
# 5. Microelectrode / NP Randles–Ševčík Calculator Popup
# =====================================================================
class MicroRSPopup(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Microelectrode Randles–Ševčík Calculator")
        self._init_ui()
        self.update_diff_entry(self.redox_combo.currentText())

    def _init_ui(self):
        main_layout = QGridLayout(self)

        # ---- Equations Header ----
        lbl_micro = QLabel("Microelectrode")
        lbl_micro.setFont(make_bold_font())
        main_layout.addWidget(lbl_micro, 0, 0)
        main_layout.addWidget(QLabel("Iss = 4nFDCr"), 1, 0, Qt.AlignmentFlag.AlignRight)
        desc1 = QLabel(
            ", where Iss is the amplitude of the current, n is the number of electrons, "
            "F is Faraday's constant, D is the diffusion coefficient of reactants at concentration C, "
            "and r is the radius of the electrode."
        )
        desc1.setWordWrap(True)
        main_layout.addWidget(desc1, 1, 1)

        lbl_np = QLabel("Nanoparticle on Microelectrode")
        lbl_np.setFont(make_bold_font())
        main_layout.addWidget(lbl_np, 2, 0)
        main_layout.addWidget(QLabel("Iss = 4π(ln 2)nFDCr"), 3, 0, Qt.AlignmentFlag.AlignRight)
        desc2 = QLabel(
            ", where I is the amplitude of the current, n is the number of electrons, "
            "F is Faraday's constant, D is the diffusion coefficient of reactants at concentration C, "
            "and r is the radius of the single-metal NP."
        )
        desc2.setWordWrap(True)
        main_layout.addWidget(desc2, 3, 1)

        # ---- Inputs Group ----
        in_group = QGroupBox("Randles–Ševčík Inputs")
        in_grid = QGridLayout(in_group)

        self.micro_combo = QComboBox()
        self.micro_combo.addItems(MICRO_OR_NP)

        self.redox_combo = QComboBox()
        self.redox_combo.addItems(list(REDOX_PROBES.keys()) + ["Custom"])
        self.redox_combo.currentTextChanged.connect(self.update_diff_entry)

        self.diff_entry = QLineEdit()
        self.n_entry = QLineEdit()
        self.iss_entry = QLineEdit("1.627e-9")
        self.conc_entry = QLineEdit("1e-3")
        self.radius_entry = QLineEdit("5.0")
        self.radius_np_entry = QLineEdit("35")

        rows = [
            ("Option:", self.micro_combo, ""),
            ("Redox Probe:", self.redox_combo, ""),
            ("Diffusion coeff. - D:", self.diff_entry, "cm²/s"),
            ("Number of electrons - n:", self.n_entry, ""),
            ("Steady state current - Iss:", self.iss_entry, "A"),
            ("Concentration - [A]bulk:", self.conc_entry, "M"),
            ("Radius of WE - r:", self.radius_entry, "μm"),
            ("Radius of Nanoparticle - r:", self.radius_np_entry, "nm"),
        ]
        for r, (label_txt, widget, unit) in enumerate(rows):
            in_grid.addWidget(QLabel(label_txt), r, 0, Qt.AlignmentFlag.AlignRight)
            in_grid.addWidget(widget, r, 1)
            if unit:
                in_grid.addWidget(QLabel(unit), r, 2)

        btn_calc = QPushButton("Calculate")
        btn_calc.clicked.connect(self.calculate_all)
        in_grid.addWidget(btn_calc, len(rows), 0, 1, 3)

        main_layout.addWidget(in_group, 4, 0)

        # ---- Outputs Group ----
        out_group = QGroupBox("Calculated Outputs")
        out_grid = QGridLayout(out_group)
        self.output_labels = {}
        for i, name in enumerate(["Steady state current", "Concentration", "Radius", "Diameter", "Diffusion coeff."]):
            out_grid.addWidget(QLabel(f"{name}:"), i, 0, Qt.AlignmentFlag.AlignRight)
            lbl = make_output_label("—")
            out_grid.addWidget(lbl, i, 1)
            self.output_labels[name] = lbl
        out_grid.setRowStretch(5, 1)

        main_layout.addWidget(out_group, 4, 1)

    def update_diff_entry(self, selected: str):
        if selected == "Custom":
            self.diff_entry.setEnabled(True)
            self.n_entry.setEnabled(True)
        else:
            D, n = REDOX_PROBES[selected]
            self.diff_entry.setText(str(D))
            self.n_entry.setText(str(n))
            self.diff_entry.setEnabled(False)
            self.n_entry.setEnabled(False)

    def calculate_all(self):
        try:
            D = float(self.diff_entry.text())
            n = float(self.n_entry.text())
            C_M = float(self.conc_entry.text())
            r_um = float(self.radius_entry.text())
            r_nm_NP = float(self.radius_np_entry.text())
            Iss = float(self.iss_entry.text())
        except ValueError:
            print("Invalid input detected.")
            return

        if n <= 0 or C_M <= 0 or r_um <= 0 or D <= 0:
            print("Invalid or missing values.")
            return

        C = C_M * 1e-3  # M -> mol/cm³
        r_cm = r_um / 10000.0
        r_cm_NP = r_nm_NP / 1e7

        if self.micro_combo.currentText() == "Microelectrode":
            factor = 4.0 * n * F_CONST
            r_used = r_cm
        else:
            factor = 4.0 * np.pi * np.log(2) * n * F_CONST
            r_used = r_cm_NP

        Iss_calc = factor * D * C * r_used
        C_calc = Iss / (factor * D * r_used)
        r_calc = Iss / (factor * D * C)
        D_calc = Iss / (factor * C * r_used)

        self.output_labels["Steady state current"].setText(f"{Iss_calc:.3e} A, {Iss_calc*1e9:.3g} nA, {Iss_calc*1e12:.3g} pA")
        self.output_labels["Concentration"].setText(f"{C_calc/1e-3:.3e} M, {C_calc*1e6:.3g} mM")
        self.output_labels["Radius"].setText(f"{r_calc*10000:.3g} μm, {r_calc*1e7:.3g} nm")
        self.output_labels["Diameter"].setText(f"{r_calc*20000:.3g} μm, {r_calc*2e7:.3g} nm")
        self.output_labels["Diffusion coeff."].setText(f"{D_calc:.3e} cm²/s")


class ColumnMapperDialog(QDialog):
    """
    Fallback popup shown when auto-detection fails.
    Lets the user inspect the file, adjust delimiter/skiprows, and map columns.
    """
    DELIMITERS = {
        "Tab (\\t)": "\t",
        "Comma (,)": ",",
        "Semicolon (;)": ";",
        "Whitespace": r"\s+",
    }

    CURRENT_SCALES = {
        "A (×1)": 1.0,
        "mA (×1e-3)": 1e-3,
        "µA (×1e-6)": 1e-6,
        "nA (×1e-9)": 1e-9,
        "pA (×1e-12)": 1e-12,
        "fA (×1e-15)": 1e-15,
    }

    def __init__(self, filepath: str, parent=None, show_apply_all: bool = False):
        super().__init__(parent)
        self.filepath = filepath
        self.is_excel = filepath.lower().endswith(('.xlsx', '.xls'))
        self.show_apply_all = show_apply_all  # <-- Only show checkbox for folders
        self.setWindowTitle(f"Manual Column Mapper — {os.path.basename(filepath)}")
        self.resize(820, 560)
        self.preview_df = None

        self._init_ui()
        if self.is_excel:
            self.delim_combo.setEnabled(False)
        else:
            self._auto_guess_delimiter()
        self.refresh_preview()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # ---- 1. File Parsing Controls ----
        parse_group = QGroupBox("1. File Format Preview Settings")
        parse_layout = QHBoxLayout(parse_group)

        parse_layout.addWidget(QLabel("Delimiter:"))
        self.delim_combo = QComboBox()
        self.delim_combo.addItems(self.DELIMITERS.keys())
        self.delim_combo.currentTextChanged.connect(self.refresh_preview)
        parse_layout.addWidget(self.delim_combo)

        parse_layout.addWidget(QLabel("Skip Top Rows:"))
        self.skip_spin = QSpinBox()
        self.skip_spin.setRange(0, 500)
        self.skip_spin.setValue(0)
        self.skip_spin.valueChanged.connect(self.refresh_preview)
        parse_layout.addWidget(self.skip_spin)

        parse_layout.addWidget(QLabel("Data Type:"))
        self.type_combo = QComboBox()
        self.type_combo.addItems(["Voltamperometric (Norm)", "EIS"])
        self.type_combo.currentTextChanged.connect(self._toggle_mode)
        parse_layout.addWidget(self.type_combo)

        parse_layout.addStretch()
        layout.addWidget(parse_group)

        # ---- 2. Live Table Preview ----
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, stretch=1)

        # ---- 3. Column Mapping Controls ----
        self.map_group = QGroupBox("2. Assign Columns")
        map_grid = QGridLayout(self.map_group)

        # Norm (I-V / t) widgets
        self.col_t = QComboBox()
        self.col_v = QComboBox()
        self.col_i = QComboBox()
        self.col_sweep = QComboBox()
        self.curr_unit = QComboBox()
        self.curr_unit.addItems(self.CURRENT_SCALES.keys())

        # EIS widgets
        self.col_freq = QComboBox()
        self.col_re_z = QComboBox()
        self.col_im_z = QComboBox()
        self.col_abs_z = QComboBox()
        self.col_phase = QComboBox()

        self.norm_widgets = [
            (QLabel("Time (t):"), self.col_t),
            (QLabel("Potential (V):"), self.col_v),
            (QLabel("Current (I):"), self.col_i),
            (QLabel("Current Units:"), self.curr_unit),
            (QLabel("Cycle # (opt):"), self.col_sweep),
        ]
        self.eis_widgets = [
            (QLabel("Freq (Hz):"), self.col_freq),
            (QLabel("Re(Z):"), self.col_re_z),
            (QLabel("Im(Z):"), self.col_im_z),
            (QLabel("|Z| (opt):"), self.col_abs_z),
            (QLabel("Phase (opt):"), self.col_phase),
        ]

        for idx, (lbl, cb) in enumerate(self.norm_widgets):
            map_grid.addWidget(lbl, 0, idx * 2, Qt.AlignmentFlag.AlignRight)
            map_grid.addWidget(cb, 0, idx * 2 + 1)

        for idx, (lbl, cb) in enumerate(self.eis_widgets):
            map_grid.addWidget(lbl, 1, idx * 2, Qt.AlignmentFlag.AlignRight)
            map_grid.addWidget(cb, 1, idx * 2 + 1)

        layout.addWidget(self.map_group)
        self._toggle_mode(self.type_combo.currentText())
        
        # ---- 3.5. Batch Checkbox (Visible only when loading a folder) ----
        self.apply_all_chk = QCheckBox("Apply this mapping to remaining unrecognized files in folder")
        self.apply_all_chk.setChecked(True)  # Default checked for convenience
        self.apply_all_chk.setVisible(self.show_apply_all)
        layout.addWidget(self.apply_all_chk)
        
        # ---- 4. OK / Cancel Buttons ----
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _auto_guess_delimiter(self):
        """Quickly inspects the first few lines to pick a sensible default delimiter."""
        try:
            with open(self.filepath, "r", encoding="utf-8-sig", errors="replace") as f:
                sample = "".join([f.readline() for _ in range(10)])
            if sample.count("\t") >= sample.count(",") and sample.count("\t") >= sample.count(";"):
                self.delim_combo.setCurrentText("Tab (\\t)")
            elif sample.count(";") > sample.count(","):
                self.delim_combo.setCurrentText("Semicolon (;)")
            else:
                self.delim_combo.setCurrentText("Comma (,)")
        except Exception:
            pass

    def _toggle_mode(self, mode: str):
        is_norm = (mode == "Voltamperometric (Norm)")
        for lbl, cb in self.norm_widgets:
            lbl.setVisible(is_norm)
            cb.setVisible(is_norm)
        for lbl, cb in self.eis_widgets:
            lbl.setVisible(not is_norm)
            cb.setVisible(not is_norm)

    def refresh_preview(self):
        sep = self.DELIMITERS[self.delim_combo.currentText()]
        skip = self.skip_spin.value()
        try:
            if self.is_excel:
                self.preview_df = pd.read_excel(self.filepath, skiprows=skip, nrows=20)
            else:
                sep = self.DELIMITERS[self.delim_combo.currentText()]
                self.preview_df = pd.read_csv(
                    self.filepath, sep=sep, skiprows=skip, nrows=20,
                    encoding="utf-8-sig", engine="python"
                )
        except Exception as e:
            self.table.setRowCount(1)
            self.table.setColumnCount(1)
            self.table.setItem(0, 0, QTableWidgetItem(f"Preview error: {e}"))
            return

        cols = [str(c) for c in self.preview_df.columns]
        self.table.setColumnCount(len(cols))
        self.table.setRowCount(len(self.preview_df))
        self.table.setHorizontalHeaderLabels(cols)

        for r in range(len(self.preview_df)):
            for c in range(len(cols)):
                val = str(self.preview_df.iat[r, c])
                self.table.setItem(r, c, QTableWidgetItem(val))

        # Populate all column dropdowns
        opt_cols = ["<None / Auto>"] + cols
        for cb in [self.col_t, self.col_v, self.col_i, self.col_sweep,
                   self.col_freq, self.col_re_z, self.col_im_z, self.col_abs_z, self.col_phase]:
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(opt_cols)
            cb.blockSignals(False)

        # Sensible defaults if enough columns exist
        if len(cols) >= 3:
            self.col_t.setCurrentIndex(1)
            self.col_v.setCurrentIndex(2)
            self.col_i.setCurrentIndex(3)

    def get_mapping_config(self) -> dict:
        """Captures the user's current dialog selections into a reusable dictionary."""
        return {
            "sep": self.DELIMITERS[self.delim_combo.currentText()],
            "skiprows": self.skip_spin.value(),
            "mode": self.type_combo.currentText(),
            # Norm fields
            "col_t": self.col_t.currentText() if self.col_t.currentIndex() > 0 else None,
            "col_v": self.col_v.currentText(),
            "col_i": self.col_i.currentText(),
            "curr_scale": self.CURRENT_SCALES[self.curr_unit.currentText()],
            "col_sweep": self.col_sweep.currentText() if self.col_sweep.currentIndex() > 0 else None,
            # EIS fields
            "col_freq": self.col_freq.currentText(),
            "col_re_z": self.col_re_z.currentText(),
            "col_im_z": self.col_im_z.currentText(),
            "col_abs_z": self.col_abs_z.currentText() if self.col_abs_z.currentIndex() > 0 else None,
            "col_phase": self.col_phase.currentText() if self.col_phase.currentIndex() > 0 else None,
        }

    @staticmethod
    def apply_mapping_config(filepath: str, cfg: dict, file_idx: int):
        """Reads CSV/TXT or Excel files using a saved mapping dictionary."""
        if filepath.lower().endswith(('.xlsx', '.xls')):
            df = pd.read_excel(filepath, skiprows=cfg["skiprows"])
        else:
            df = pd.read_csv(
                filepath, sep=cfg["sep"], skiprows=cfg["skiprows"],
                encoding="utf-8-sig", engine="python"
            )
        df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")

        if cfg["mode"] == "Voltamperometric (Norm)":
            v = df[cfg["col_v"]].to_numpy(dtype=float)
            i = df[cfg["col_i"]].to_numpy(dtype=float) * cfg["curr_scale"]
            t = df[cfg["col_t"]].to_numpy(dtype=float) if cfg["col_t"] else np.arange(len(v), dtype=float)

            if cfg["col_sweep"]:
                sweeps = df[cfg["col_sweep"]].to_numpy(dtype=int)
                num_sweeps = max(1, int(sweeps[-1]))
            else:
                num_sweeps = 1

            return [
                np.array_split(t, num_sweeps),
                np.array_split(v, num_sweeps),
                np.array_split(i, num_sweeps),
                num_sweeps, file_idx, "Norm"
            ]
        else:
            freq = df[cfg["col_freq"]].to_numpy(dtype=float)
            re_z = df[cfg["col_re_z"]].to_numpy(dtype=float)
            im_z = df[cfg["col_im_z"]].to_numpy(dtype=float)
            abs_z = (
                df[cfg["col_abs_z"]].to_numpy(dtype=float)
                if cfg["col_abs_z"]
                else np.hypot(re_z, im_z)
            )
            phase = (
                df[cfg["col_phase"]].to_numpy(dtype=float)
                if cfg["col_phase"]
                else np.degrees(np.arctan2(im_z, re_z))
            )
            num_sweeps = 1
            return [
                np.array_split(freq, num_sweeps),
                np.array_split(re_z, num_sweeps),
                np.array_split(im_z, num_sweeps),
                np.array_split(abs_z, num_sweeps),
                np.array_split(phase, num_sweeps),
                num_sweeps, file_idx, "EIS"
            ]
        
# =====================================================================
# Popup Manager (Replaces Popup_Generator)
# =====================================================================
class Popup_Generator:
    """
    Creates each popup once and reuses it so user inputs persist across close/reopen.
    """
    def __init__(self):
        self._popups = {}
        self.is_dark_mode()

    def get(self, parent, popup_type: str, data=None):
        popup_classes = {
            "Ref_converter": ReferenceElecConvPopup,
            "FT_data": FTdataPopup,
            "Macro_RS": MacroRSPopup,
            "Macro_RS_RDE": MacroLevichPopup,
            "Micro_RS": MicroRSPopup,
        }
        cls = popup_classes.get(popup_type)
        if cls is None:
            print(f"Unknown popup type: {popup_type}")
            return None

        if popup_type not in self._popups:
            if popup_type == "FT_data":
                self._popups[popup_type] = cls(parent=parent, echem_data=data)
            else:
                self._popups[popup_type] = cls(parent=parent)
        elif popup_type == "FT_data" and data is not None:
            self._popups[popup_type].set_data(data)

        dlg = self._popups[popup_type]
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg
    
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