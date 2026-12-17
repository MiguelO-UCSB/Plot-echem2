import os
import sys
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QGridLayout, QLabel,
                             QCheckBox, QDoubleSpinBox, QSpinBox, QComboBox,
                             QLineEdit, QPushButton, QTabWidget, QHBoxLayout,
                             QGroupBox)
from PyQt6.QtCore import Qt, pyqtSignal
import numpy as np
import matplotlib as mpl
from PyQt6.QtGui import QImage, QPixmap, QIcon
from PyQt6.QtCore import QSize
import ast
from matplotlib.colors import ListedColormap, to_rgba

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, ))

# ---- Lists for GUI (Unchanged)
Overlay_options = ['True', 'False']
Time_Units = ['hrs','min','s','ms','\u03BCs']
Current_Units = ['A', 'mA', '\u03BCA', 'nA', 'pA', 'fA']
Potential_Units = ['kV', 'V', 'mV', '\u03BCV']
Reference_ = ['SCE', 'Ag/AgCl', 'RHE', 'SHE', 'Ag wire', 'PdH\u2082', 'Fc/Fc\u207A']
Export_format_types = ['png', 'pdf', 'svg', 'jpg']
fig2Options = ['V vs t','I vs t','I vs V']
EIS_options = ['Nyquist', '|Z| Bode', 'Phase Bode']
Impedance_units = ['G\u03A9', 'M\u03A9', 'k\u03A9', '\u03A9']
Axis_scales = ['linear', 'log', 'logit', 'symlog']
Location_cbar = ['right', 'top', 'bottom', 'left']
Curr_den_units = ['m²', 'cm²']
Legend_loc = ['best', 'upper left', 'upper right',
              'lower left', 'lower right','upper center',
              'lower center', 'center left', 'center right', 'center']

Inset_loc = ['center', 'center left', 'center right',
             'upper center','upper left', 'upper right',
             'lower center','lower left', 'lower right']

mask_options = ['t', 'V', 'I']

# Data for the cascading OptionMenus
cmaps_data = {
    'Custom' : ['Manual list', 'Single color'],
    'Sequential 1': ['viridis', 'plasma', 'inferno', 'magma', 'cividis'],
    'Sequential 2': ['Greys', 'Purples', 'Blues', 'Greens', 'Oranges', 'Reds',
                      'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu',
                      'GnBu', 'PuBu', 'YlGnBu', 'PuBuGn', 'BuGn', 'YlGn'],
    'Sequential 3': ['binary', 'gist_yarg', 'gist_gray', 'gray', 'bone',
                      'pink', 'spring', 'summer', 'autumn', 'winter', 'cool',
                      'Wistia', 'hot', 'afmhot', 'gist_heat', 'copper'],
    'Diverging': ['PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu', 'RdYlBu',
                      'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic',
                      'berlin', 'managua', 'vanimo'],
    'Cyclic': ['twilight', 'twilight_shifted', 'hsv'],
    'Qualitative': ['Pastel1', 'Pastel2', 'Paired', 'Accent', 'Dark2',
                      'Set1', 'Set2', 'Set3', 'tab10', 'tab20', 'tab20b',
                      'tab20c'],
    'Miscellaneous': ['flag', 'prism', 'ocean', 'gist_earth', 'terrain',
                      'gist_stern', 'gnuplot', 'gnuplot2', 'CMRmap',
                      'cubehelix', 'brg', 'gist_rainbow', 'rainbow', 'jet',
                      'turbo', 'nipy_spectral', 'gist_ncar',],
    'StyleFile': ['Default']
}
cmaps = ['viridis', 'hot', 'gist_gray', 'afmhot', 'plasma', 'inferno', 
         'magma', 'cividis','Greys', 'Purples', 'Blues', 'Greens', 
         'Oranges', 'Reds', 'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 
         'BuPu','GnBu', 'PuBu', 'YlGnBu', 'PuBuGn', 'BuGn', 'YlGn',
         'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu', 'RdYlBu',
         'RdYlGn', 'coolwarm', 'bwr']

linestyle_str = ['solid', 'None', 'dotted', 'dashed', 'dashdot']

marker_str = ["None", ".", ",", "o", "v", "^", "<", ">", "1", "2", "3", "4", "8", "s",
              "p", "P", "*", "h", "H", "+", "x", "X", "D", "d", "|", "_", 0, 1, 2, 3]

peak_analysis_options = ['None', 'Reversible', 'Peak Finder']

class GUISetupMethods():
    """
    In PyQt, it's often cleaner to pass the parent layout to these setup methods
    rather than a raw frame.
    """
    
    # --- PyQt Helper Methods ---
    def add_label(self, layout, text, row, col, align_right=True):
        lbl = QLabel(text)
        alignment = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter if align_right else Qt.AlignmentFlag.AlignLeft
        layout.addWidget(lbl, row, col, alignment=alignment)
        return lbl

    def add_combo(self, layout, items, row, col, default_idx=0):
        cb = QComboBox()
        cb.addItems([str(item) for item in items])
        if 0 <= default_idx < len(items):
            cb.setCurrentIndex(default_idx)
        layout.addWidget(cb, row, col)
        return cb

    def add_lineedit(self, layout, default_text, row, col):
        le = QLineEdit(str(default_text))
        layout.addWidget(le, row, col)
        return le
    
    def add_doublespinbox(self, layout, default_val, row, col, min_val=0.5, max_val=50.0, step=0.5, suffix=" in"):
        sb = QDoubleSpinBox()
        sb.setRange(min_val, max_val)
        sb.setDecimals(2)
        sb.setSingleStep(step)
        sb.setValue(default_val)
        if suffix:
            sb.setSuffix(suffix)
        layout.addWidget(sb, row, col)
        return sb

    # --- Frame Builders ---

    def MakePlotParamsFrame(self, parent_widget):
        '''Plot Options Frame'''
        layout = QGridLayout(parent_widget)
        
        self.add_label(layout, 'Overlay: ', 0, 0)
        self.overlay_combo = self.add_combo(layout, Overlay_options, 0, 1, 1)
        
        self.add_label(layout, 'File selection: ', 0, 2)
        self.fig2ptselection_combo = self.add_combo(layout, ["1"], 0, 3, 0)

    def MakePlotTypeFrame(self, parent_widget):
        '''Main Frame for all Tabs (Replaces Notebook)'''
        layout = QVBoxLayout(parent_widget)
        self.main_tabs = QTabWidget()
        layout.addWidget(self.main_tabs)

        # Create the widgets that will act as tabs
        self.tab_volt = QWidget()
        self.tab_eis = QWidget()
        self.tab_customize = QWidget()
        self.tab_analysis = QWidget()
        self.tab_export = QWidget()

        # Add tabs to the QTabWidget
        self.main_tabs.addTab(self.tab_volt, 'Voltamperometric')
        self.main_tabs.addTab(self.tab_eis, 'EIS')
        self.main_tabs.addTab(self.tab_customize, 'Customize Plot')
        self.main_tabs.addTab(self.tab_analysis, 'Analysis')
        self.main_tabs.addTab(self.tab_export, 'Export')

        # Build out the Volt Tab (others are left as exercises/next steps)
        self.MakeVoltFrame(self.tab_volt)
        self.MakeEISFrame(self.tab_eis)
        self.MakeCustomizeFrame(self.tab_customize)
        self.MakeDataControlFrame(self.tab_analysis)
        self.MakeExportSettingsFrame(self.tab_export)

    def MakeVoltFrame(self, frame):
        '''Make Frame for Voltamperometric Tab'''
        main_layout = QVBoxLayout(frame)
        
        # ---- Top Section (NormFrame)
        top_widget = QWidget()
        top_layout = QGridLayout(top_widget)
        main_layout.addWidget(top_widget)

        self.add_label(top_layout, 'Plot type: ', 0, 0)
        self.IV_selection_combo = self.add_combo(top_layout, fig2Options, 0, 1, 2)
        # TODO: self.fig2selection

        self.add_label(top_layout, 'Title: ', 1, 0)
        self.title_name = self.add_lineedit(top_layout, '', 1, 1)

        self.add_label(top_layout, 'Time Units: ', 2, 0)
        self.time_units_combo = self.add_combo(top_layout, Time_Units, 2, 1, 2)

        self.add_label(top_layout, 'Reference Type: ', 3, 0)
        self.reference_combo = self.add_combo(top_layout, Reference_, 3, 1, 0)
        
        self.add_label(top_layout, 'Potential Units: ', 4, 0)
        self.potential_units_combo = self.add_combo(top_layout, Potential_Units, 4, 1, 1)

        self.add_label(top_layout, 'Current Units: ', 5, 0)
        self.current_units_combo = self.add_combo(top_layout, Current_Units, 5, 1, 0)

        # ---- Nested Tabs (Axis, Cycles, Shifts, Density, Colorbar)
        self.volt_inner_tabs = QTabWidget()
        main_layout.addWidget(self.volt_inner_tabs)

        # 1. Axis Tab
        tab_axis = QWidget()
        axis_main_layout = QVBoxLayout(tab_axis)

        # Top bar: Box aspect + Interactive Box Selector button
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Box aspect:"))
        self.box_aspect = QLineEdit("")
        self.box_aspect.setMaximumWidth(80)
        top_row.addWidget(self.box_aspect)
        top_row.addStretch()

        self.btn_box_limits = QPushButton("Drag Box for Limits")
        self.btn_box_limits.setCheckable(True)
        self.btn_box_limits.setToolTip("Click and drag a box on the plot to fill X/Y Min & Max")
        self.btn_box_limits.toggled.connect(lambda checked: self.toggle_axis_box_selector(checked, mode="volt"))
        top_row.addWidget(self.btn_box_limits)
        
        btn_clear_limits = QPushButton("Clear Limits")
        btn_clear_limits.setToolTip("Clear X/Y Min & Max and reset to auto-scale")
        btn_clear_limits.clicked.connect(lambda: self.clear_axis_limits(is_eis=False))
        top_row.addWidget(btn_clear_limits)
        axis_main_layout.addLayout(top_row)

        # Side-by-side X-axis and Y-axis GroupBoxes
        axes_row = QHBoxLayout()

        # -- X-axis GroupBox --
        x_group = QGroupBox("X-axis")
        x_grid = QGridLayout(x_group)
        self.add_label(x_grid, "Major tick multiple: ", 0, 0)
        self.x_axis_tickmultiple = self.add_lineedit(x_grid, "", 0, 1)
        self.add_label(x_grid, "Minor tick multiple: ", 1, 0)
        self.x_axis_minor_tickmultiple = self.add_lineedit(x_grid, "", 1, 1)
        self.add_label(x_grid, "Min: ", 2, 0)
        self.echem_xminval = self.add_lineedit(x_grid, "", 2, 1)
        self.add_label(x_grid, "Max: ", 3, 0)
        self.echem_xmaxval = self.add_lineedit(x_grid, "", 3, 1)
        axes_row.addWidget(x_group)

        # -- Y-axis GroupBox --
        y_group = QGroupBox("Y-axis")
        y_grid = QGridLayout(y_group)
        self.add_label(y_grid, "Major tick multiple: ", 0, 0)
        self.y_axis_tickmultiple = self.add_lineedit(y_grid, "", 0, 1)
        self.add_label(y_grid, "Minor tick multiple: ", 1, 0)
        self.y_axis_minor_tickmultiple = self.add_lineedit(y_grid, "", 1, 1)
        self.add_label(y_grid, "Min: ", 2, 0)
        self.echem_yminval = self.add_lineedit(y_grid, "", 2, 1)
        self.add_label(y_grid, "Max: ", 3, 0)
        self.echem_ymaxval = self.add_lineedit(y_grid, "", 3, 1)
        axes_row.addWidget(y_group)

        axis_main_layout.addLayout(axes_row)
        axis_main_layout.addStretch()

        self.volt_inner_tabs.addTab(tab_axis, "Axis")

        # 2. Cycles & Files Tab
        tab_cycles = QWidget()
        cycles_layout = QGridLayout(tab_cycles)
        self.add_label(cycles_layout, 'Cycles to Plot: ', 0, 0)
        self.cycles_to_plot = self.add_lineedit(cycles_layout, '', 0, 1)
        self.cycles_to_plot.setToolTip(
            "Choose the same cycle/s to plot across files")
        
        self.add_label(cycles_layout, 'Manual Input: ', 1, 0)
        self.cycles_to_plot_manual = self.add_combo(cycles_layout, Overlay_options, 1, 1, 1)
        self.cycles_to_plot_manual.setToolTip(
            "Using the console, choose the cycle/s to plot for each file")
        
        self.add_label(cycles_layout, '', 2, 0)
        self.add_label(cycles_layout, 'Files to Plot: ', 3, 0)
        self.files_to_plot = self.add_lineedit(cycles_layout, '', 3, 1)
        self.files_to_plot.setToolTip(
            "Choose which files to plot (only for overlay)")
        cycles_layout.setRowStretch(4, 1)  # Pushes controls cleanly to the top
        self.volt_inner_tabs.addTab(tab_cycles, "Cycles && Files")

        # 3. Shifts Tab
        tab_shifts = QWidget()
        shifts_layout = QGridLayout(tab_shifts)
        
        shifts_group = QGroupBox("Axis Offsets (Ref. Shift / Baseline)")
        shifts_grid = QGridLayout(shifts_group)
        self.add_label(shifts_grid, 'X-axis shifts: ', 0, 0)
        self.x_axis_shifts = self.add_lineedit(shifts_grid, '', 0, 1)
        self.x_axis_shifts.setToolTip(
            "Choose comma separated values to shift the whole plot"
            "\nCan be useful for changing reference potentials"
            "\nExample: -0.1, 0.5")
        
        self.add_label(shifts_grid, 'Y-axis shifts: ', 1, 0)
        self.y_axis_shifts = self.add_lineedit(shifts_grid, '', 1, 1)
        self.y_axis_shifts.setToolTip(
            "Choose comma separated values to shift the whole plot"
            "\nCan be useful for changing reference potentials"
            "\nExample: -0.1, 0.5")
        shifts_layout.addWidget(shifts_group)
        
        part_import_group = QGroupBox("Trim Data (Partial Import)")
        part_import_grid = QGridLayout(part_import_group)
        
        self.add_label(part_import_grid, 'Greater than: ', 4, 0)
        self.start_after_option = self.add_combo(part_import_grid, Overlay_options, 4, 1, 1)
        self.start_after_option.setToolTip(
            "Click the refresh button to apply!")
        self.start_after_var = self.add_combo(part_import_grid, mask_options, 5, 0, 0)
        self.start_after_var.setToolTip(
            "Choose to partially import part of the data based on dropdown menu options"
            "\nCan be useful to remove the first stabilization or remove data from CV"
            "\nExample: True, t > 5 (Removes the first 5 seconds of data)")
        self.start_after_float = self.add_lineedit(part_import_grid, '', 5, 1)
        self.start_after_float.setToolTip(
            "Choose to partially import part of the data based on dropdown menu options"
            "\nCan be useful to remove the first stabilization or remove data from CV"
            "\nExample: True, t > 5 (Removes the first 5 seconds of data)")
        
        self.add_label(part_import_grid, 'Less than: ', 6, 0)
        self.end_before_option = self.add_combo(part_import_grid, Overlay_options, 6, 1, 1)
        self.end_before_option.setToolTip(
            "Click the refresh button to apply!")
        self.end_before_var = self.add_combo(part_import_grid, mask_options, 7, 0, 0)
        self.end_before_var.setToolTip(
            "Choose to partially import part of the data based on dropdown menu options"
            "\nCan be useful to remove the first stabilization or remove data from CV"
            "\nExample: True, V < 0 (Removes points after 0 V)")
        self.end_before_float = self.add_lineedit(part_import_grid, '', 7, 1)
        self.end_before_float.setToolTip(
            "Choose to partially import part of the data based on dropdown menu options"
            "\nCan be useful to remove the first stabilization or remove data from CV"
            "\nExample: True, V < 0 (Removes points after 0 V)")
        shifts_layout.addWidget(part_import_group)
        
        shifts_layout.setRowStretch(8, 1)  # Pushes controls cleanly to the top
        
        self.volt_inner_tabs.addTab(tab_shifts, "Shifts && Trim")
        
        # 4. Density Tab
        tab_density = QWidget()
        density_layout = QGridLayout(tab_density)
        self.add_label(density_layout, 'Current Density: ', 0, 0)
        self.current_density_combo = self.add_combo(density_layout, Overlay_options, 0, 1, 1)
        self.current_density_combo.setToolTip(
            "Click the refresh button to apply!")
        self.add_label(density_layout, 'Area Units: ', 1, 0)
        self.curr_den_units = self.add_combo(density_layout, Curr_den_units, 1, 1, 1)
        self.add_label(density_layout, 'Area: ', 2, 0)
        self.curr_den_area = self.add_lineedit(density_layout, '', 2, 1)
        self.curr_den_area.setToolTip(
            "Choose area value in units of cm² to normalize the current"
            "\nExample: 3.14159 or 6.022e23")
        self.add_label(density_layout, 'cm²', 2, 2)
        self.add_label(density_layout, 'Manual Input: ', 3, 0)
        self.current_density_combo_manual = self.add_combo(density_layout, Overlay_options, 3, 1, 1)
        self.current_density_combo_manual.setToolTip(
            "If areas are different across files, set to true and "
            "use the console to enter the areas")
        density_layout.setRowStretch(4, 1)  # Pushes controls cleanly to the top
        self.volt_inner_tabs.addTab(tab_density, "Current Density")
        
        # 5. Colorbar Tab
        tab_colorbar = QWidget()
        colorbar_layout = QGridLayout(tab_colorbar)
        self.add_label(colorbar_layout, 'Colorbar: ', 0, 0)
        self.Colorbar_ = self.add_combo(colorbar_layout, Overlay_options, 0, 1, 1)
        self.add_label(colorbar_layout, 'Size: ', 1, 0)
        self.fraction_for_cbar = self.add_lineedit(colorbar_layout, '3', 1, 1)
        self.fraction_for_cbar.setToolTip(
            "Change the thickness of the colorbar")
        self.add_label(colorbar_layout, 'Pad: ', 2, 0)
        self.pad_for_cbar = self.add_lineedit(colorbar_layout, '5', 2, 1)
        self.pad_for_cbar.setToolTip(
            "Change the space between the figure and the colorbar")
        self.add_label(colorbar_layout, 'Label: ', 3, 0)
        self.cbar_label = self.add_lineedit(colorbar_layout, '', 3, 1)
        self.cbar_label.setToolTip(
            "Add a label for the colorbar"
            "\nExample: Time, Cycles, Runs...")
        self.add_label(colorbar_layout, 'Location: ', 4, 0)
        self.Location_for_cbar = self.add_combo(colorbar_layout, Location_cbar, 4, 1, 0)
        self.add_label(colorbar_layout, 'Tick Labels: ', 5, 0)
        self.labels_for_cbar = self.add_lineedit(colorbar_layout, '', 5, 1)
        self.labels_for_cbar.setToolTip(
            "Change the tick labels for the colorbar"
            "\nComma separated and has to match the number of ticks below"
            "\nExample: 0, 15, 45, 60")
        self.add_label(colorbar_layout, 'Number of Ticks: ', 6, 0)
        self.ticknum_for_cbar = self.add_lineedit(colorbar_layout, '', 6, 1)
        colorbar_layout.setRowStretch(7, 1)  # Pushes controls cleanly to the top
        self.volt_inner_tabs.addTab(tab_colorbar, "Colorbar")
    
        
    def MakeEISFrame(self, frame):
        '''Make Frame for EIS Tab'''
        main_layout = QVBoxLayout(frame)
        
        # ---- Top Section
        top_widget = QWidget()
        top_layout = QGridLayout(top_widget)
        main_layout.addWidget(top_widget)
        
        self.add_label(top_layout, 'Plot type: ', 0, 0)
        self.EIS_view_selection = self.add_combo(top_layout, EIS_options, 0, 1, 0)
        
        self.add_label(top_layout, 'Title: ', 1, 0)
        self.title_name_EIS = self.add_lineedit(top_layout, '', 1, 1)
        
        self.add_label(top_layout, 'Impedance Units: ', 2, 0)
        self.ImpedanceUnits_ = self.add_combo(top_layout, Impedance_units, 2, 1, 3)
        
        self.add_label(top_layout, 'Scale: ', 3, 0)
        self.Scale_EIS = self.add_combo(top_layout, Axis_scales, 3, 1, 0)
        
        top_layout.setRowStretch(4, 1)  # Pushes controls cleanly to the top
        
        # ---- Nested Tabs (Axis, Cycles, Shifts)
        self.eis_inner_tabs = QTabWidget()
        main_layout.addWidget(self.eis_inner_tabs)
        
        # 1. Axis Tab (EIS)
        tab_axis = QWidget()
        axis_main_layout = QVBoxLayout(tab_axis)

        # Top bar: Box aspect + Interactive Box Selector + Clear Limits
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Box aspect:"))
        self.box_aspect_EIS = QLineEdit("")
        self.box_aspect_EIS.setMaximumWidth(80)
        top_row.addWidget(self.box_aspect_EIS)
        top_row.addStretch()

        self.btn_box_limits_EIS = QPushButton("Drag Box for Limits")
        self.btn_box_limits_EIS.setCheckable(True)
        self.btn_box_limits_EIS.setToolTip("Click and drag a box on the plot to fill X/Y Min & Max")
        self.btn_box_limits_EIS.toggled.connect(lambda checked: self.toggle_axis_box_selector(checked, mode="eis"))
        top_row.addWidget(self.btn_box_limits_EIS)

        btn_clear_limits_EIS = QPushButton("Clear Limits")
        btn_clear_limits_EIS.setToolTip("Clear X/Y Min & Max and reset to auto-scale")
        btn_clear_limits_EIS.clicked.connect(lambda: self.clear_axis_limits(is_eis=True))
        top_row.addWidget(btn_clear_limits_EIS)
        axis_main_layout.addLayout(top_row)

        # Side-by-side X-axis and Y-axis GroupBoxes
        axes_row = QHBoxLayout()

        # -- X-axis GroupBox --
        x_group = QGroupBox("X-axis")
        x_grid = QGridLayout(x_group)
        self.add_label(x_grid, "Major tick multiple: ", 0, 0)
        self.x_axis_tickmultiple_EIS = self.add_lineedit(x_grid, "", 0, 1)
        self.add_label(x_grid, "Minor tick multiple: ", 1, 0)
        self.x_axis_minor_tickmultiple_EIS = self.add_lineedit(x_grid, "", 1, 1)
        self.add_label(x_grid, "Min: ", 2, 0)
        self.echem_xminval_EIS = self.add_lineedit(x_grid, "", 2, 1)
        self.add_label(x_grid, "Max: ", 3, 0)
        self.echem_xmaxval_EIS = self.add_lineedit(x_grid, "", 3, 1)
        axes_row.addWidget(x_group)

        # -- Y-axis GroupBox --
        y_group = QGroupBox("Y-axis")
        y_grid = QGridLayout(y_group)
        self.add_label(y_grid, "Major tick multiple: ", 0, 0)
        self.y_axis_tickmultiple_EIS = self.add_lineedit(y_grid, "", 0, 1)
        self.add_label(y_grid, "Minor tick multiple: ", 1, 0)
        self.y_axis_minor_tickmultiple_EIS = self.add_lineedit(y_grid, "", 1, 1)
        self.add_label(y_grid, "Min: ", 2, 0)
        self.echem_yminval_EIS = self.add_lineedit(y_grid, "", 2, 1)
        self.add_label(y_grid, "Max: ", 3, 0)
        self.echem_ymaxval_EIS = self.add_lineedit(y_grid, "", 3, 1)
        axes_row.addWidget(y_group)

        axis_main_layout.addLayout(axes_row)
        axis_main_layout.addStretch()

        self.eis_inner_tabs.addTab(tab_axis, "Axis")

        # 2. Cycles & Files Tab
        tab_cycles = QWidget()
        cycles_layout = QGridLayout(tab_cycles)
        self.add_label(cycles_layout, 'Cycles to Plot: ', 0, 0)
        self.cycles_to_plot_EIS = self.add_lineedit(cycles_layout, '', 0, 1)
        self.cycles_to_plot_EIS.setToolTip(
            "Choose the same cycle/s to plot across files")
        
        self.add_label(cycles_layout, 'Manual Input: ', 1, 0)
        self.cycles_to_plot_manual_EIS = self.add_combo(cycles_layout, Overlay_options, 1, 1, 1)
        self.cycles_to_plot_manual_EIS.setToolTip(
            "Using the console, choose the cycle/s to plot for each file")
        
        self.add_label(cycles_layout, '', 2, 0)
        self.add_label(cycles_layout, 'Files to Plot: ', 3, 0)
        self.files_to_plot_EIS = self.add_lineedit(cycles_layout, '', 3, 1)
        self.files_to_plot_EIS.setToolTip(
            "Choose which files to plot (only for overlay)")
        cycles_layout.setRowStretch(4, 1)  # Pushes controls cleanly to the top
        self.eis_inner_tabs.addTab(tab_cycles, "Cycles && Files")
        
        # 3. Shifts Tab
        tab_shifts = QWidget()
        shifts_layout = QGridLayout(tab_shifts)
        self.add_label(shifts_layout, 'X-axis shifts: ', 0, 0)
        self.x_axis_shifts_EIS = self.add_lineedit(shifts_layout, '', 0, 1)
        self.x_axis_shifts_EIS.setToolTip(
            "Choose comma separated values to shift the whole plot"
            "\nExample: -0.1, 0.5")
        self.add_label(shifts_layout, 'Y-axis shifts: ', 1, 0)
        self.y_axis_shifts_EIS = self.add_lineedit(shifts_layout, '', 1, 1)
        self.y_axis_shifts_EIS.setToolTip(
            "Choose comma separated values to shift the whole plot"
            "\nExample: -0.1, 0.5")
        shifts_layout.setRowStretch(3, 1)  # Pushes controls cleanly to the top
        self.eis_inner_tabs.addTab(tab_shifts, "Shifts")
    
    def MakeCustomizeFrame(self, frame):
        '''Make Frame for Color, Legend, Lines, and Markers'''
        main_layout = QVBoxLayout(frame)
        
        # ---- Top Section
        top_widget = QWidget()
        top_layout = QGridLayout(top_widget)
        main_layout.addWidget(top_widget)
        
        # ---- Color Frame
        # 1. Category Dropdown (replaces first OptionMenu)
        color_group = QGroupBox("Colormaps")
        color_grid = QGridLayout(color_group)
        
        self.add_label(color_grid, 'Category: ', 0, 0)
        self.category_combo = self.add_combo(color_grid, cmaps_data.keys(), 0, 1, 0)

        # 2. Colormap Dropdown (replaces second OptionMenu)
        self.add_label(color_grid, 'Cmap: ', 0, 2)
        self.cmap_combo = self.add_combo(color_grid, '', 0, 3, 0)

        # 3. Custom Colors Input (replaces Entry + StringVar)
        self.custom_entry = self.add_lineedit(color_grid, '#4C72B0, #55A868, #C44E52, #8172B2, #CCB974, #64B5CD', 1, 3)
        
        self.add_label(color_grid, 'Min: ', 2, 0)
        self.echem_cmap_minval = self.add_doublespinbox(color_grid, 0, 2, 1, min_val=0, max_val=1, step=0.05, suffix="")
        self.echem_cmap_minval.setToolTip(
            "Truncate the colormap from 0 to 1")
        
        self.add_label(color_grid, 'Max: ', 2, 2)
        self.echem_cmap_maxval = self.add_doublespinbox(color_grid, 1, 2, 3, min_val=0, max_val=1, step=0.05, suffix="")
        self.echem_cmap_maxval.setToolTip(
            "Truncate the colormap from 0 to 1")
        
        self.reverse_chk = QCheckBox("Reverse Cmap")
        color_grid.addWidget(self.reverse_chk, 1, 1)
        
        top_layout.addWidget(color_group)
        
        labels_group = QGroupBox("Custom Axis Labels")
        label_grid = QGridLayout(labels_group)
        
        self.add_label(label_grid, 'X-axis: ', 5, 0)
        self.x_custom_label = self.add_lineedit(label_grid, '', 5, 1)
        self.x_custom_label.setToolTip(
            "Set custom label for x axis")
        self.add_label(label_grid, 'Y-axis: ', 5, 2)
        self.y_custom_label = self.add_lineedit(label_grid, '', 5, 3)
        self.y_custom_label.setToolTip(
            "Set custom label for y axis")
        
        top_layout.addWidget(labels_group)
        
        # ---- Nested Tabs (Legend & Linestyle & Markers, Inset)
        self.custom_inner_tabs = QTabWidget()
        main_layout.addWidget(self.custom_inner_tabs)
        
        # 1. Legend Tab
        tab_legend = QWidget()
        legend_layout = QGridLayout(tab_legend)
        
            # Legend
        self.add_label(legend_layout, 'Legend: ', 0, 0)
        self.Legend_ = self.add_combo(legend_layout, Overlay_options, 0, 1, 1)
        self.add_label(legend_layout, 'Labels: ', 1, 0)
        self.labels_for_legend = self.add_lineedit(legend_layout, '', 1, 1)
        self.labels_for_legend.setToolTip(
            "Add comma separated custom labels for the legend"
            "\nAutomatically populates with integers based on cycles/files"
            "\nExample: Control, Condition 1, Condition 2")
        
        self.add_label(legend_layout, 'Location: ', 2, 0)
        self.location_for_legend = self.add_combo(legend_layout, Legend_loc, 2, 1, 0)
        self.add_label(legend_layout, 'Size: ', 3, 0)
        self.fontsize_for_legend = self.add_lineedit(legend_layout, '', 3, 1)
        self.fontsize_for_legend.setToolTip(
            "Change the fontsize of the labels")
        self.add_label(legend_layout, 'Handle Length: ', 4, 0)
        self.handle_length_legend = self.add_lineedit(legend_layout, '1.5', 4, 1)
        self.handle_length_legend.setToolTip(
            "Change the handle length of the labels"
            "\nExample: 0 (no handle)")
        legend_layout.setRowStretch(5, 1)  # Pushes controls cleanly to the top
        self.custom_inner_tabs.addTab(tab_legend, "Legend")
        
        # 2. Linestyle & Markers Tab
        tab_line_mark = QWidget()
        line_mark_layout = QGridLayout(tab_line_mark)
        
            # Linestyle
        self.add_label(line_mark_layout, 'Line width: ', 6, 0)
        self.line_width = self.add_lineedit(line_mark_layout, '2', 6, 1)
        self.add_label(line_mark_layout, 'Line Style: ', 7, 0)
        self.line_style = self.add_combo(line_mark_layout, linestyle_str, 7, 1, 0)
        self.manual_line_styles = self.add_lineedit(line_mark_layout, '', 7, 2)
        self.manual_line_styles.setToolTip(
            "Add custom comma separated line styles"
            "\nNeeds to match the number of cycles or files"
            "\nExample: solid, dotted, dashed (for 3 files/cycles)")
        self.add_label(line_mark_layout, '', 8, 0)
        
            # Makers
        self.add_label(line_mark_layout, 'Marker size: ', 9, 0)
        self.marker_width = self.add_lineedit(line_mark_layout, '5', 9, 1)
        self.add_label(line_mark_layout, 'Marker Style: ', 10, 0)
        self.marker_style = self.add_combo(line_mark_layout, marker_str, 10, 1, 0)
        self.manual_marker_styles = self.add_lineedit(line_mark_layout, '', 10, 2)
        self.manual_marker_styles.setToolTip(
            "Add custom space separated marker styles"
            "\nNeeds to match the number of cycles or files"
            "\nExample: . , < (for 3 files/cycles)")
        line_mark_layout.setRowStretch(11, 1)  # Pushes controls cleanly to the top
        
        self.custom_inner_tabs.addTab(tab_line_mark, "Linestyle && Makers")
        
        # 3. Inset Tab
        tab_inset = QWidget()
        inset_main_layout = QVBoxLayout(tab_inset)
        
            # Main
        inset_layout = QGridLayout()
        self.add_label(inset_layout, 'Inset: ', 0, 0)
        self.Inset_ = self.add_combo(inset_layout, Overlay_options, 0, 1, 1)
        self.add_label(inset_layout, '% Width: ', 1, 0)
        self.percent_width_Inset = self.add_lineedit(inset_layout, '25', 1, 1)
        self.add_label(inset_layout, '% Height: ', 1, 2)
        self.percent_height_Inset = self.add_lineedit(inset_layout, '25', 1, 3)
        self.add_label(inset_layout, 'Location: ', 2, 0)
        self.location_for_Inset = self.add_combo(inset_layout, Inset_loc, 2, 1, 0)
        self.add_label(inset_layout, 'Color: ', 2, 2)
        self.Color_Inset = self.add_lineedit(inset_layout, 'red', 2, 3)
        inset_main_layout.addLayout(inset_layout)
        
        # Axis Ticks + Drag Box for Inset
        top_row = QGridLayout()
        self.add_label(top_row, 'Axis Ticks: ', 0, 0)
        self.Ticks_Inset = self.add_combo(top_row, Overlay_options, 0, 1, 1)

        self.btn_box_limits_Inset = QPushButton("Drag Box for Inset")
        self.btn_box_limits_Inset.setCheckable(True)
        self.btn_box_limits_Inset.setToolTip("Click and drag a box on the plot to set Inset X/Y limits")
        self.btn_box_limits_Inset.toggled.connect(
            lambda checked: self.toggle_axis_box_selector(checked, mode="inset")
        )
        top_row.addWidget(self.btn_box_limits_Inset, 0, 2, 1, 2)
        inset_main_layout.addLayout(top_row)
        
                # Side-by-side X-axis and Y-axis GroupBoxes
        axes_row = QHBoxLayout()
                # -- X-axis GroupBox --
        x_group = QGroupBox("X-axis")
        x_grid = QGridLayout(x_group)
        self.add_label(x_grid, "Major tick multiple: ", 0, 0)
        self.x_axis_tickmultiple_Inset = self.add_lineedit(x_grid, "", 0, 1)
        self.add_label(x_grid, "Min: ", 2, 0)
        self.xminval_Inset = self.add_lineedit(x_grid, "", 2, 1)
        self.add_label(x_grid, "Max: ", 3, 0)
        self.xmaxval_Inset = self.add_lineedit(x_grid, "", 3, 1)
        axes_row.addWidget(x_group)
                # -- Y-axis GroupBox --
        y_group = QGroupBox("Y-axis")
        y_grid = QGridLayout(y_group)
        self.add_label(y_grid, "Major tick multiple: ", 0, 0)
        self.y_axis_tickmultiple_Inset = self.add_lineedit(y_grid, "", 0, 1)
        self.add_label(y_grid, "Min: ", 2, 0)
        self.yminval_Inset = self.add_lineedit(y_grid, "", 2, 1)
        self.add_label(y_grid, "Max: ", 3, 0)
        self.ymaxval_Inset = self.add_lineedit(y_grid, "", 3, 1)
        axes_row.addWidget(y_group)
        inset_main_layout.addLayout(axes_row)
        
            # Spines and Lines
        spines_lines_group = QGroupBox("Inset Spines and Connectors")
        spines_lines_grid = QGridLayout(spines_lines_group)
        self.add_label(spines_lines_grid, 'Spine Line Style: ', 10, 0)
        self.spine_line_style_Inset = self.add_combo(spines_lines_grid, linestyle_str, 10, 1, 0)
        self.add_label(spines_lines_grid, 'Zoom Line Style: ', 10, 2)
        self.zoom_line_style_Inset = self.add_combo(spines_lines_grid, linestyle_str, 10, 3, 0)
        
        self.add_label(spines_lines_grid, 'Upper Left: ', 11, 0)
        self.upperleft_line_style_Inset = self.add_combo(spines_lines_grid, linestyle_str, 11, 1, 1)
        self.add_label(spines_lines_grid, 'Upper Right: ', 11, 2)
        self.upperright_line_style_Inset = self.add_combo(spines_lines_grid, linestyle_str, 11, 3, 1)
        self.add_label(spines_lines_grid, 'Lower Left: ', 12, 0)
        self.lowerleft_line_style_Inset = self.add_combo(spines_lines_grid, linestyle_str, 12, 1, 1)
        self.add_label(spines_lines_grid, 'Lower Right: ', 12, 2)
        self.lowerright_line_style_Inset = self.add_combo(spines_lines_grid, linestyle_str, 12, 3, 1)
        
        inset_main_layout.addWidget(spines_lines_group)
        
        self.custom_inner_tabs.addTab(tab_inset, "Inset")
        
        # Initialize color customization
        self.color_connect_signals()
        self.on_category_changed("Custom")
    
    def MakeDataControlFrame(self, frame):
        '''Frame for analysis functions'''
        main_layout = QVBoxLayout(frame)
        
        # ---- Top Section
        top_widget = QWidget()
        top_layout = QGridLayout(top_widget)
        main_layout.addWidget(top_widget)
        
        # ---- Notch Filter
        self.add_label(top_layout, 'Apply Notch Filter: ', 0, 0)
        self.apply_notch_filter = self.add_combo(top_layout, Overlay_options, 0, 1, 1)
        self.add_label(top_layout, 'Frequencies: ', 1, 0)
        self.freqs_for_notch_filter = self.add_lineedit(top_layout, '', 1, 1)
        self.freqs_for_notch_filter.setToolTip(
            "Choose comma separated frequencies to filter the data"
            "\nUse 'Extra Tools/Fourier Transform Data' to find prominent noise peaks"
            "\nExample: 10, 20 (applies notch filter for 10 and 20 Hz)")
        self.add_label(top_layout, '', 2, 0)
        
        # ---- Peak Finder & Analysis
        self.add_label(top_layout, 'Peak Analysis: ', 3, 0)
        self.AnalyzePeak_ = self.add_combo(top_layout, peak_analysis_options, 3, 1, 0)
        self.add_label(top_layout, 'Prominence: ', 4, 0)
        self.prominence_peak = self.add_lineedit(top_layout, '1e-2', 4, 1)
        self.add_label(top_layout, 'Height: ', 4, 2)
        self.height_peak = self.add_lineedit(top_layout, '1e-2', 4, 3)
        self.add_label(top_layout, 'Oxidative Volt: ', 5, 0)
        self.oxidative_baseline_voltage = self.add_lineedit(top_layout, '', 5, 1)
        self.oxidative_baseline_voltage.setToolTip(
            "For analysis of CVs:"
            "\nChoose an approximate baseline x value (V)"
            "\nExample: 0.2 (finds point near 0.2 V, draws baseline and calcultes Ip_oxidative)")
        self.add_label(top_layout, 'Reductive Volt: ', 5, 2)
        self.reductive_baseline_voltage = self.add_lineedit(top_layout, '', 5, 3)
        self.reductive_baseline_voltage.setToolTip(
            "For analysis of CVs:"
            "\nChoose an approximate baseline x value (V)"
            "\nExample: 0.2 (finds point near 0.2 V, draws baseline and calcultes Ip_reductive)")
        
        self.btn_pick_ox_base = QPushButton("Pick Ox. Baseline on Plot")
        self.btn_pick_ox_base.setCheckable(True)
        self.btn_pick_ox_base.setToolTip("Click on the plot to set the Oxidative baseline potential")
        self.btn_pick_ox_base.toggled.connect(lambda checked: self.toggle_baseline_picker(checked, "ox"))
        top_layout.addWidget(self.btn_pick_ox_base, 6, 0, 1, 2)

        self.btn_pick_red_base = QPushButton("Pick Red. Baseline on Plot")
        self.btn_pick_red_base.setCheckable(True)
        self.btn_pick_red_base.setToolTip("Click on the plot to set the Reductive baseline potential")
        self.btn_pick_red_base.toggled.connect(lambda checked: self.toggle_baseline_picker(checked, "red"))
        top_layout.addWidget(self.btn_pick_red_base, 6, 2, 1, 2)
        
        self.add_label(top_layout, 'Peak Color: ', 7, 0)
        self.peak_analysis_color = self.add_lineedit(top_layout, '#C44E52', 7, 1)
        self.add_label(top_layout, 'Baseline Color: ', 7, 2)
        self.baseline_analysis_color = self.add_lineedit(top_layout, '#55A868', 7, 3)
        self.add_label(top_layout, 'Line Width: ', 8, 0)
        self.baseline_analysis_line_width = self.add_lineedit(top_layout, '1', 8, 1)
        self.add_label(top_layout, 'Line Style: ', 8, 2)
        self.baseline_analysis_line_style = self.add_combo(top_layout, linestyle_str, 8, 3, 3)
        self.add_label(top_layout, '', 9, 0)
        
        # ---- Integration Analysis
        self.add_label(top_layout, 'Apply Integration: ', 10, 0)
        self.apply_integration = self.add_combo(top_layout, Overlay_options, 10, 1, 1)
        
        self.btn_span_integrate = QPushButton("Drag on Plot")
        self.btn_span_integrate.setCheckable(True)
        self.btn_span_integrate.setToolTip("Click and drag horizontally across the plot to set Left/Right bounds")
        self.btn_span_integrate.toggled.connect(self.toggle_integration_span)
        top_layout.addWidget(self.btn_span_integrate, 10, 2, 1, 2)
        
        self.add_label(top_layout, 'Left Bound: ', 11, 0)
        self.left_target = self.add_lineedit(top_layout, '0', 11, 1)
        self.left_target.setToolTip(
            "For analysis of CAs to obtain charge:"
            "\nChoose an approximate left target x value (t)"
            "\nExample: 15 (Sets the left bound to 15 and uses trapezoidal integration to calcualte the charge)")
        self.add_label(top_layout, 'Right Bound: ', 11, 2)
        self.right_target = self.add_lineedit(top_layout, '1', 11, 3)
        self.right_target.setToolTip(
            "For analysis of CAs to obtain charge:"
            "\nChoose an approximate right target x value (t)"
            "\nExample: 30 (Sets the right bound to 30 and uses trapezoidal integration to calcualte the charge)")
        self.add_label(top_layout, 'Marker Style: ', 12, 0)
        self.marker_style_int = self.add_combo(top_layout, marker_str, 12, 1, 1)
        self.add_label(top_layout, 'Marker Color: ', 12, 2)
        self.int_color = self.add_lineedit(top_layout, '#C44E52', 12, 3)
        self.add_label(top_layout, 'Area Alpha: ', 13, 0)
        self.int_alpha = self.add_lineedit(top_layout, '0.5', 13, 1)
        self.add_label(top_layout, 'Area Color: ', 13, 2)
        self.int_area_color = self.add_lineedit(top_layout, '#000000', 13, 3)
        top_layout.setRowStretch(14, 1)  # Pushes controls cleanly to the top
    
    def MakeExportSettingsFrame(self, frame):
        '''Frame for Exporting Plots'''
        main_layout = QVBoxLayout(frame)
        
        # ---- Top Section
        top_widget = QWidget()
        top_layout = QGridLayout(top_widget)
        main_layout.addWidget(top_widget)
        
        # Row 0: Presets (optional convenience for journal columns)
        self.add_label(top_layout, "Size Preset: ", 0, 0)
        self.export_preset_combo = self.add_combo(
            top_layout,
            ["Custom", "Square (4 x 4 in)", "ACS Single Col (3.33 x 2.5 in)", "ACS Double Col (7.0 x 4.5 in)", "Slide (8 x 6 in)"],
            0, 1, 0
        )
        
        # Row 1: Width & Height
        self.add_label(top_layout, "Width: ", 1, 0)
        self.plot_width = self.add_doublespinbox(top_layout, 4.0, 1, 1)

        self.add_label(top_layout, "Height: ", 1, 2)
        self.plot_height = self.add_doublespinbox(top_layout, 4.0, 1, 3)

        # Row 2: Format & DPI
        self.add_label(top_layout, "Format: ", 2, 0)
        self.export_format_combo = self.add_combo(top_layout, Export_format_types, 2, 1, 0)

        self.add_label(top_layout, "DPI: ", 2, 2)
        self.export_dpi = QSpinBox()
        self.export_dpi.setRange(72, 1200)
        self.export_dpi.setSingleStep(50)
        self.export_dpi.setValue(300)
        top_layout.addWidget(self.export_dpi, 2, 3)
        
        self.add_label(top_layout, 'Transparent: ', 3, 0)
        self.Transparency = self.add_combo(top_layout, Overlay_options, 3, 1, 1)
        
        top_layout.setRowStretch(5, 1)  # Pushes controls cleanly to the top
        
    # ---- Other functions        
    def color_connect_signals(self):
        self.category_combo.currentTextChanged.connect(self.on_category_changed)
        self.cmap_combo.currentTextChanged.connect(self._emit_change)
        
        # When custom text changes or Reverse is toggled, refresh the icons AND emit!
        self.custom_entry.editingFinished.connect(self._on_custom_or_reverse_changed)
        self.reverse_chk.toggled.connect(self._on_custom_or_reverse_changed)
        
    def _on_custom_or_reverse_changed(self, *_):
        """Refreshes the dropdown icons (so Custom/reversed icons update live) and emits."""
        self.refresh_cmap_icons()
        self._emit_change()

    def refresh_cmap_icons(self):
        """Updates the icons in cmap_combo without resetting the user's current selection."""
        for i in range(self.cmap_combo.count()):
            item_name = self.cmap_combo.itemText(i)
            self.cmap_combo.setItemIcon(i, self.create_cmap_icon(item_name))

    def on_category_changed(self, category: str):
        self.cmap_combo.blockSignals(True)
        self.cmap_combo.clear()
        self.cmap_combo.setIconSize(QSize(64, 14))
        
        new_items = cmaps_data.get(category, [])
        for item in new_items:
            self.cmap_combo.addItem(self.create_cmap_icon(item), item)
            
        self.cmap_combo.blockSignals(False)

        is_custom = (category == "Custom")
        self.custom_entry.setEnabled(is_custom)
        # Note: Reverse (_r) can now work on Custom and StyleFile too if you want!
        # Or keep it disabled for Custom:
        self.reverse_chk.setEnabled(not is_custom)

        self._emit_change()

    def parse_color_list(self, text: str) -> list:
        colors = []
        for token in text.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                if token.startswith("("):
                    val = ast.literal_eval(token)
                else:
                    val = token
                to_rgba(val)  # Validate with matplotlib
                colors.append(val)
            except Exception as e:
                print(f"Error parsing color '{token}': {e}")
                return ['k']
        return colors if colors else ['k']

    def get_base_cmap(self, category: str, cmap_name: str):
        """
        Single source of truth for building the Matplotlib colormap object.
        Used by BOTH the GUI icon generator and your plotter!
        """
        if category == "Custom":
            colors = self.parse_color_list(self.custom_entry.text())
            if cmap_name == "Single color":
                base_cmap = ListedColormap([colors[0]], name="custom_single")
            else:  # 'Manual list'
                base_cmap = ListedColormap(colors, name="custom_list")

        elif cmap_name == "Default":
            prop_cycle = mpl.rcParams['axes.prop_cycle']
            default_colors = prop_cycle.by_key()['color']
            base_cmap = ListedColormap(default_colors, name="style_cycle_cmap")

        else:
            # Handle standard colormaps (and reverse flag if checked)
            target_name = cmap_name
            if self.reverse_chk.isChecked() and not target_name.endswith("_r"):
                if f"{target_name}_r" in mpl.colormaps:
                    target_name = f"{target_name}_r"
            base_cmap = mpl.colormaps.get_cmap(target_name)

        return base_cmap

    def create_cmap_icon(self, cmap_name: str, width: int = 64, height: int = 14) -> QIcon:
        """Generates a horizontal colorbar QIcon for ANY category (Standard, Custom, or Default)."""
        category = self.category_combo.currentText()
        try:
            cmap = self.get_base_cmap(category, cmap_name)
        except Exception:
            return QIcon()

        gradient = np.linspace(0, 1, width)
        rgba = (cmap(gradient) * 255).astype(np.uint8)
        rgba = np.repeat(rgba[np.newaxis, :, :], height, axis=0)
        
        # Keep reference to bytes buffer for QImage
        data = rgba.tobytes()
        qimg = QImage(data, width, height, width * 4, QImage.Format.Format_RGBA8888)
        return QIcon(QPixmap.fromImage(qimg))

    def _emit_change(self, *_):
        category = self.category_combo.currentText()
        cmap = self.cmap_combo.currentText()
        raw_colors = self.parse_color_list(self.custom_entry.text())
        
        if self.reverse_chk.isChecked() and category not in ("Custom", "StyleFile"):
            cmap = f"{cmap}_r"
            
        self.cmap_changed.emit(category, cmap, raw_colors)