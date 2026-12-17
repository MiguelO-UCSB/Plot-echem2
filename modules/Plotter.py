import matplotlib as mpl
from matplotlib import pyplot as plt, cm, ticker as tk
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, is_color_like, to_rgba
import ast
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.patches import Rectangle, Polygon
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PyQt6.QtWidgets import (QFileDialog)
import numpy as np
import os
import codecs
from scipy import optimize, signal
from scipy.signal import find_peaks, savgol_filter
import sys
# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Add a directory relative to the script's location
sys.path.append(os.path.join(script_dir, ))

# from utils import Logger, nearest, threads

bool_map = {"true": True, 'True': True,
            "false": False, 'False': False}

time_unit_conv = {'hrs': 3600,
             'min': 60,
             's': 1,
             'ms': 1E-3,
             '\u03BCs': 1E-6}

potential_unit_conv = {'kV': 1000,
                       'V': 1,
                       'mV': 1E-3,
                       '\u03BCV': 1E-6}

current_unit_conv = {'fA': 1E-15,
             'pA': 1E-12,
             'nA': 1E-9,
             '\u03BCA': 1E-6,
             'mA': 1E-3,
             'A': 1}

Impedance_units_conv = {'G\u03A9': 1E9,
                        'M\u03A9': 1E6,
                        'k\u03A9': 1E3,
                        '\u03A9': 1}

def print_point(d:float,dec=0):
    '''
    Returns value as string with SI unit prefix
    
    e.g. unit_label(1e-9) --> '1 n'
         unit_label(7.7e-10): --> '770 p'
    '''
    inc_prefixes = ['k', 'M', 'G', 'T', 'P', 'E']
    dec_prefixes = ['m', 'µ', 'n', 'p', 'f', 'a']

    if d == 0:
        return f'0.0'

    degree = int(np.floor(np.log10(np.fabs(d)) / 3))

    prefix = ''

    if abs(degree) > 1:
        sign = degree / np.fabs(degree)
        if sign == 1:
            if degree - 1 < len(inc_prefixes):
                prefix = inc_prefixes[degree - 1]
            else:
                prefix = inc_prefixes[-1]
                degree = len(inc_prefixes)

        elif sign == -1:
            if -degree - 1 < len(dec_prefixes):
                prefix = dec_prefixes[-degree - 1]
            else:
                prefix = dec_prefixes[-1]
                degree = -len(dec_prefixes)

        scaled = float(d * pow(1000, -degree))

        s = f"{scaled:0.{dec}f}".rjust(4, ' ') + f" {prefix}"

    else:
        s = f"{d:0.4f}".rjust(4, ' ')
    return s


class EchemFig():
    def __init__(self, fig, GUI):
        self.GUI = GUI
        self.fig = fig
        self.ax = self.fig.axes[0] if self.fig.axes else self.fig.add_subplot(111)
        
        self.cbar = None
        self.cax = None
        self.user_style_path = None   # Path to custom .mplstyle loaded from Menu Bar
        self.is_dark_fig = False      # Toggled by toolbar button
        self.extracted_data = None
        self.file_max = 0

        # Load reference to analysis objects
        self.Peak_analysis = Peak_analysis(self.ax, self.GUI)
        self.Integration_analysis = Integration_analysis(self.ax, self.GUI)
        
        # TODO: Interactive Events (Click to Print Coords / Drag to Zoom)
        
        # Interactive selection/zoom state
        self.press_event = None
        self.rect = None
        # self.cid_press = self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        # self.cid_release = self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        # self.cid_motion = self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)

        self.initialize()

    


    # ---- Starting / Resetting the Plotter
    def initialize(self):
        """Clears the main axes and removes any secondary axes (like colorbars or insets)."""
        for ax in list(self.fig.axes):
            if ax is not self.ax:
                self.fig.delaxes(ax)
        self.ax.cla()
    
    def load_style_file(self, style_path: str):
        """Called by your Menu Bar QAction when the user picks a .mplstyle file."""
        self.user_style_path = style_path
        print(f"Style loaded: {style_path}")
        self.apply_style()

    def set_dark_mode(self, enabled: bool):
        """Called by CustomMplToolbar's dark_action toggle."""
        self.is_dark_fig = enabled
        self.apply_style()

    def apply_style(self):
        """
        Combines the user's .mplstyle (if any) with 'dark_background' (if toggled),
        then updates the current figure in-place without resetting data or zoom.
        """
        # 1. Reset to Matplotlib defaults first so leftover settings from a previous style don't stick
        mpl.rcdefaults()

        # 2. Build the ordered style stack
        styles = []
        if self.user_style_path:
            styles.append(self.user_style_path)
        if self.is_dark_fig:
            styles.append("dark_background")

        if styles:
            plt.style.use(styles)

        # 3. Refresh the 'Default' swatch icon in the GUI dropdown so it reflects the new prop_cycle
        if hasattr(self.GUI, "refresh_cmap_icons"):
            self.GUI.refresh_cmap_icons()

        # 4. Restyle the existing figure/axes in-place (instant toggle, keeps current zoom!)
        self._restyle_existing_figure()
        self.fig.canvas.draw_idle()

    def _restyle_existing_figure(self):
        """Applies current rcParams colors to already-drawn figure elements without re-plotting."""
        fig_bg = mpl.rcParams["figure.facecolor"]
        axes_bg = mpl.rcParams["axes.facecolor"]
        edge_color = mpl.rcParams["axes.edgecolor"]
        text_color = mpl.rcParams["text.color"]
        label_color = mpl.rcParams["axes.labelcolor"]
        xtick_color = mpl.rcParams["xtick.color"]
        ytick_color = mpl.rcParams["ytick.color"]
        grid_color = mpl.rcParams["grid.color"]

        self.fig.patch.set_facecolor(fig_bg)

        for ax in self.fig.axes:
            ax.set_facecolor(axes_bg)
            ax.title.set_color(text_color)
            ax.xaxis.label.set_color(label_color)
            ax.yaxis.label.set_color(label_color)
            ax.tick_params(axis="x", colors=xtick_color, which="both")
            ax.tick_params(axis="y", colors=ytick_color, which="both")

            for spine in ax.spines.values():
                spine.set_edgecolor(edge_color)

            # Update gridlines if visible
            for line in ax.get_xgridlines() + ax.get_ygridlines():
                line.set_color(grid_color)

            # Update legend text & frame if present
            leg = ax.get_legend()
            if leg is not None:
                leg.get_frame().set_facecolor(mpl.rcParams["legend.facecolor"])
                leg.get_frame().set_edgecolor(mpl.rcParams["legend.edgecolor"])
                for txt in leg.get_texts():
                    txt.set_color(text_color)
                    
    def set_data_from_file(self, extracted_data, file_max):
        self.file_max = file_max
        self.extracted_data = extracted_data

    def update_plot(self, *_):
        """Redraws the figure based on current GUI settings."""
        if not self.extracted_data:
            return

        # Check Overlay state (using new PyQt6 QComboBox getter)
        Overlay = (self.GUI.overlay_combo.currentText() == "True")

        if not Overlay:
            self.initialize()
            file_to_plot = int(self.GUI.fig2ptselection_combo.currentText()) - 1
            self._plot_single_file(file_to_plot)
            print(f"Plotting file {file_to_plot + 1}")
        else:
            # Verify we aren't mixing EIS and Voltamperometric files
            types_of_plots = {self.extracted_data[f][-1] for f in range(self.file_max)}
            if len(types_of_plots) > 1:
                print("\nError: Cannot Overlay EIS and Voltamperometric plots. Separate them in different folders!\n")
                return

            self.initialize()
            for file_idx in range(self.file_max):
                self._plot_single_file(file_idx)
            print("Plot updated")

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()

    def _plot_single_file(self, file_idx: int):
        """Helper to unpack and route a single file's data (eliminates duplicate if/else blocks!)."""
        record = self.extracted_data[file_idx]
        file_type = record[-1]

        if file_type == 'Norm':
            self.T, self.V, self.I, self.NUM_SWEEPS, self.file_num, self.file_type = record
            self.set_params_IV()
        elif file_type == 'EIS':
            self.freq, self.real_Z, self.imag_Z, self.abs_Z, self.phase, self.NUM_SWEEPS, self.file_num, self.file_type = record
            self.set_params_EIS()

    def export_figure(self, filepath: str):
        """Saves the figure at the exact user-specified inches and DPI without warping the GUI canvas."""
        orig_size = self.fig.get_size_inches().copy()
        target_w = self.GUI.plot_width.value()
        target_h = self.GUI.plot_height.value()
        dpi = self.GUI.export_dpi.value()
        transparency = (self.GUI.Transparency.currentText() == "True")
        
        try:
            self.fig.set_size_inches(target_w, target_h)
            self.fig.tight_layout()
            self.fig.savefig(filepath, dpi=dpi, bbox_inches="tight", transparent=transparency)
            print(f"Figure exported ({target_w} x {target_h} in @ {dpi} DPI) to {filepath}")
        finally:
            # Restore original GUI canvas size so the live plot never jumps
            self.fig.set_size_inches(orig_size)
            self.fig.tight_layout()
            self.fig.canvas.draw_idle()
            
    # ---- Voltamperometric Plots
    def set_params_IV(self):
        '''
        Grab display options from the GUI and initiate redrawing the plot.

        Returns
        -------
        None.
        '''
        IV_selection = self.GUI.IV_selection_combo.currentText()
        
        # Check Overlay state (using new PyQt6 QComboBox getter)
        Overlay = (self.GUI.overlay_combo.currentText() == "True")
        
        # Unit and axis labels
        time_unit_val = self.GUI.time_units_combo.currentText()
        ref_val = self.GUI.reference_combo.currentText()
        ref_unit_val = self.GUI.potential_units_combo.currentText()
        current_unit_val = self.GUI.current_units_combo.currentText()
        IV_unit_params = [time_unit_val, ref_val, ref_unit_val, current_unit_val]
        
        # print('Params Set')
        self.plot_IV(IV_selection, IV_unit_params, Overlay)
        
             
    def plot_IV(self, IV_selection, IV_unit_params, Overlay):
        '''
        Function for drawing voltammetric (I-V, I-t, or V-t) data

        Parameters
        ----------
        IV_selection : string, display setting pulled from GUI

        Returns
        -------
        None.
        '''
        orig_pos = self.ax.get_position()
        
        if not hasattr(self, "T") or self.T is None:
            print("Error: No data loaded yet.")
            return
        
        d = {'t':self.T, 'V':self.V, 'I':self.I}
        
        self.time_units, ref_label, self.ref_units, self.current_units = IV_unit_params
        ylabel, xlabel = IV_selection.split(' vs ')
    
        # Decide how many colors are needed
        
        # When opening multiple files
        if self.file_max > 1 and Overlay == False and self.NUM_SWEEPS > 1:
            n_colors = self.NUM_SWEEPS
        
        # When opening one file
        elif self.file_max == 1:
            n_colors = self.NUM_SWEEPS
        
        elif self.file_max > 1 and Overlay == True:
            n_colors = self.file_max
            
        else:
            n_colors = self.NUM_SWEEPS
        
        sm, colors, cmap = self.set_colormap_for_plot(n_colors)
        
        marker_styles, marker_sizes, line_styles, line_sizes = self.set_line_markers_params(n_colors)
        
        try:
            selected_files = self.parse_selection(self.GUI.files_to_plot.currentText(), self.file_max)
        except Exception:
            selected_files = list(range(self.file_max))
        
        if self.file_num in selected_files:
            x_shifts, y_shifts, cycles_to_plot = self.set_IV_cycles_to_plot_and_shifts(n_colors, selected_files, self.NUM_SWEEPS)

        if Overlay:
            selected_indices = selected_files
        else:
            selected_indices = cycles_to_plot
            
        legend_labels = self.set_legend_labels(n_colors, selected_indices)
        
        file_num = getattr(self, "file_num", 0)
        area = 1                                            # Area of electrode
        Apply_current_density = (self.GUI.current_density_combo.currentText() == "True")
        if Apply_current_density == True:
            if file_num in selected_files:
                area = self.set_area_for_current_density()
        
        labeled_colors = set()
        
        for count in range(self.NUM_SWEEPS):
            if file_num not in selected_files:
                continue
            if count not in cycles_to_plot:
                continue
            
            yvals, xvals = d[ylabel][count], d[xlabel][count]
                
            if xlabel == 't':
                    xunits = time_unit_conv[self.time_units]
                    xvals = xvals/xunits
            
            if xlabel == 'V':
                    xunits = potential_unit_conv[self.ref_units]
                    xvals = xvals/xunits
            
            if ylabel == 'V':
                    yunits = potential_unit_conv[self.ref_units]
                    yvals = yvals/yunits
            
            if ylabel == 'I':
                    yunits = current_unit_conv[self.current_units]
                    yvals = yvals/yunits/area
            
            # Option to import partical data set
            start_mask = None
            end_mask = None
            skip_sweep = False
            
            Start_After = (self.GUI.start_after_option.currentText() == "True")
            cutoff = self.GUI.start_after_float.text()
            if Start_After:
                if cutoff == '' and count == 0:
                    print('Error: input start after number')
                else:
                    key = self.GUI.start_after_var.currentText()
                    try:
                        ref_array = d[key][count]
                        if key == 't':
                            units = time_unit_conv[self.time_units]
                        if key == 'V':
                            units = potential_unit_conv[self.ref_units]
                        if key == 'I':
                            units = current_unit_conv[self.current_units]
                            
                        start_mask = ref_array/units > float(cutoff)
                    except ValueError:
                        pass
            
            End_Before = (self.GUI.end_before_option.currentText() == "True")
            cutoff = self.GUI.end_before_float.text()
            if End_Before:
                if cutoff == '' and count == 0:
                    print('Error: input end before number')
                else:
                    key = self.GUI.end_before_var.currentText()
                    try:
                        ref_array = d[key][count]
                        if key == 't':
                            units = time_unit_conv[self.time_units]
                        if key == 'V':
                            units = potential_unit_conv[self.ref_units]
                        if key == 'I':
                            units = current_unit_conv[self.current_units]
                            
                        end_mask = ref_array/units < float(cutoff)
                    except ValueError:
                        pass
                    
            # ----- Apply masks -----
            if start_mask is not None and end_mask is not None:
                mask = start_mask & end_mask
            elif start_mask is not None:
                mask = start_mask
            elif end_mask is not None:
                mask = end_mask
            else:
                mask = None
            
            # ----- Apply mask safely -----
            if mask is not None:
                if len(mask) != len(xvals):  
                    print(f"Warning: skipping filtering sweep {count}, mask length mismatch.")
                else:
                    xvals = xvals[mask]
                    yvals = yvals[mask]
            
                    if len(xvals) == 0 or len(yvals) == 0:
                        print(f"Warning: no data left to plot after filtering sweep {count}. Skipping.")
                        skip_sweep = True
                    else:
                        skip_sweep = False
            
            if Overlay:
                color_idx = self.file_num
            else:
                color_idx = count
            
            # Apply notch filter and calculate sampling rate
            try:
                calc_samp_freq = int(1 / np.mean(np.diff(d['t'][count])))
            except Exception as e:
                print(f'Error: Cannot calculate sampling frequency because {e}')
            
            APPLY_NOTCH_FILTER = (self.GUI.apply_notch_filter.currentText() == "True")
            
            if APPLY_NOTCH_FILTER == True:
                yvals = self.notch_filter(yvals, calc_samp_freq)
                
            
            # ✅ final check outside try/except to control plotting
            if skip_sweep:
                continue
            
            # --- Determine label for this plotted line ---
            if Overlay:
                # Only label the first time each color is used
                # E.g. each file once
                if color_idx not in labeled_colors:
                    label = legend_labels[color_idx]
                    labeled_colors.add(color_idx)
                else:
                    label = None
            else:
                # Each cycle gets its own label
                label = legend_labels[color_idx]
            # print(color_idx)
            self.ln, = self.ax.plot(xvals + x_shifts[color_idx],
                         yvals[:len(xvals)] + y_shifts[color_idx],
                         color=colors[color_idx],
                         marker = marker_styles[color_idx],
                         markersize = marker_sizes[color_idx],
                         linestyle = line_styles[color_idx],
                         linewidth = line_sizes[color_idx], 
                         label=label)
            
            analyze_peak = self.GUI.AnalyzePeak_.currentText()
            if ylabel == 'I' and xlabel == 'V' and analyze_peak == 'Reversible':
                self.Peak_analysis.rev_peak_finder(d['t'][count][:len(xvals)]/time_unit_conv[self.time_units],
                                               xvals + x_shifts[color_idx],
                                               yvals[:len(xvals)] + y_shifts[color_idx])
            
            if ylabel == 'I' and xlabel == 'V' and analyze_peak == 'Peak Finder':
                self.Peak_analysis.irr_peak_finder(d['t'][count][:len(xvals)]/time_unit_conv[self.time_units],
                                               xvals + x_shifts[color_idx],
                                               yvals[:len(xvals)] + y_shifts[color_idx])
            
            integrate = (self.GUI.apply_integration.currentText() == "True")
            if integrate == True:
                if ylabel == 'I' and xlabel == 'V':
                    Ts = d['t'][count]
                    indices = np.arange(len(Ts))
                    
                    if mask is not None and len(mask) == len(Ts):
                        Ts = Ts[mask]
                        indices = indices[mask]
                        
                    self.Integration_analysis.integrate_cv_charge(
                        xvals + x_shifts[color_idx],
                        yvals[:len(xvals)] + y_shifts[color_idx],
                        Ts, indices,
                        current_unit_conv[self.current_units]*area,
                        potential_unit_conv[self.ref_units])
                    
                else:
                    self.Integration_analysis.integrate_(xvals + x_shifts[color_idx], yvals[:len(xvals)] + y_shifts[color_idx])
                
            add_inset = (self.GUI.Inset_.currentText() == "True")
            if add_inset == True:
                try:
                    width = float(self.GUI.percent_width_Inset.text())
                    height = float(self.GUI.percent_height_Inset.text())
                except:
                    print('Error: Set width and height for inset. Default = 35')
                    width = 25
                    height = 25
                    
                location = self.GUI.location_for_Inset.currentText()
                xmin = self.GUI.xminval_Inset.text()
                xmax = self.GUI.xmaxval_Inset.text()
                ymin = self.GUI.yminval_Inset.text()
                ymax = self.GUI.ymaxval_Inset.text()
                xlim = (xmin, xmax)
                ylim = (ymin, ymax)
                
                if all(x == '' for x in xlim) and all(y == '' for y in ylim):
                    print('Error: set x and y limits for inset')
                    xlim = (0, 1)
                    ylim = (0, 1)
                    
                axins = inset_axes(self.ax, width=f"{width}%", height=f"{height}%", loc=location,)
                axins.plot(xvals + x_shifts[color_idx],
                             yvals[:len(xvals)] + y_shifts[color_idx],
                             color=colors[color_idx],
                             marker = marker_styles[color_idx],
                             markersize = marker_sizes[color_idx],
                             linestyle = line_styles[color_idx],
                             linewidth = line_sizes[color_idx],)
                axins.set_facecolor('none')
                
                add_ticks_inset = bool_map.get(self.GUI.Ticks_Inset.currentText().strip().lower(), False)
                if add_ticks_inset == False:
                    axins.tick_params(labelleft=False, labelbottom=False, left=False, bottom=False)
                
                zoom_color = self.GUI.Color_Inset.text()
                
                # Update x-axis limits if both are provided
                try:
                    axins.set_xlim(float(xlim[0]), float(xlim[1]))
                except Exception as e:
                    print(f'Skiping setting x axis limit because of error: {e}')
                    axins.set_xlim(0, 1)
                    pass  # Could log or print warning
                
                # Update y-axis limits if both are provided
                try:
                    axins.set_ylim(float(ylim[0]), float(ylim[1]))
                except Exception as e:
                    print(f'Skiping setting y axis limit because of error: {e}')
                    axins.set_ylim(0, 1)
                    pass
                
                xmultiple = self.GUI.x_axis_tickmultiple_Inset.text()
                if xmultiple != '':
                    try:
                        axins.xaxis.set_major_locator(tk.MultipleLocator(float(xmultiple)))
                    except Exception as e:
                        print(f'Skiping setting x axis major tick multiple because of error: {e}')
                        pass
                
                ymultiple = self.GUI.y_axis_tickmultiple_Inset.text()
                if ymultiple != '':
                    try:
                        axins.yaxis.set_major_locator(tk.MultipleLocator(float(ymultiple)))
                    except Exception as e:
                        print(f'Skiping setting x axis major tick multiple because of error: {e}')
                        pass
                
                spine_LS = self.GUI.spine_line_style_Inset.currentText()
                axins.spines['bottom'].set_color(zoom_color)
                axins.spines['bottom'].set_linestyle(spine_LS)
                axins.spines['top'].set_color(zoom_color) 
                axins.spines['top'].set_linestyle(spine_LS)
                axins.spines['right'].set_color(zoom_color)
                axins.spines['right'].set_linestyle(spine_LS)
                axins.spines['left'].set_color(zoom_color)
                axins.spines['left'].set_linestyle(spine_LS)
                
                axins.tick_params(
                    labelsize=8,
                    length=4,
                    color=zoom_color,
                    which='both')
                zoom_LS = self.GUI.zoom_line_style_Inset.currentText()
                rect, lines = self.ax.indicate_inset_zoom(axins, edgecolor=zoom_color,
                                                     linewidth = 1, linestyle=zoom_LS)
                
                lines[0].set_visible(True)      # Lower left
                lines[0].set_linestyle(self.GUI.lowerleft_line_style_Inset.currentText())
                lines[1].set_visible(True)        # Upper left
                lines[1].set_linestyle(self.GUI.upperleft_line_style_Inset.currentText())
                lines[2].set_visible(True)        # Lower right
                lines[2].set_linestyle(self.GUI.lowerright_line_style_Inset.currentText())
                lines[3].set_visible(True)      # Upper right
                lines[3].set_linestyle(self.GUI.upperright_line_style_Inset.currentText())
            
        axis_labels = {'t': f'Time ({self.time_units})', 'V': f'E vs. {ref_label} ({self.ref_units})', 'I': f'Current ({self.current_units})'}
        
        if Apply_current_density == True:
            area_units = self.GUI.curr_den_units.currentText()
            axis_labels['I'] = f'J ({self.current_units}/{area_units})'
        
        if ref_label == 'Custom':
            axis_labels['V'] = f'{self.GUI.custom_ref_var.currentText()} ({self.ref_units})'
            
        box_asp = self.GUI.box_aspect.text()
        if box_asp != '':
            try:
                self.ax.set_box_aspect(abs(float(box_asp)))
            except ValueError as e:
                print(f'Error: Box aspect not set beacuse of {e}')
                self.ax.set_box_aspect(None)
        else:
            self.ax.set_box_aspect(None)
        
        cus_xlabel = self.GUI.x_custom_label.text()
        cus_ylabel = self.GUI.y_custom_label.text()
        if cus_xlabel == '':
            self.ax.set_xlabel(axis_labels[xlabel])
        else:
            self.ax.set_xlabel(cus_xlabel)
        
        if cus_ylabel == '':
            self.ax.set_ylabel(axis_labels[ylabel])
        else:
            self.ax.set_ylabel(cus_ylabel)
            
        self.ax.set_xscale('linear')
        self.update_plotlim()
        
        title = self.GUI.title_name.text()
        if title != '':
            try:
                self.ax.set_title(title)
            except ValueError:
                pass
        
        add_legend = bool_map.get(self.GUI.Legend_.currentText().strip().lower(), False)
        if add_legend == True:
            self.add_legend_to_plot()
        
        self.add_colorbar_to_plot(cmap, sm, n_colors)
        
        self.ax.set_position(orig_pos)
        self.fig.tight_layout()
    
    def add_colorbar_to_plot(self, cmap, sm, n_colors):
        color_bar = bool_map.get(self.GUI.Colorbar_.currentText().strip().lower(), False)
        
        # ---- Remove old colorbar and cax if disabling
        if not color_bar:
            if hasattr(self, "cbar") and self.cbar:
                try:
                    self.cbar.remove()
                    print("Cbar removed")
                except Exception:
                    pass
                self.cbar = None
    
            if hasattr(self, "cax") and self.cax:
                try:
                    self.fig.delaxes(self.cax)
                    print("Cax removed")
                except Exception:
                    pass
                self.cax = None
    
            # 🔑 Force layout recalculation so plot expands back
            # self.fig.subplots_adjust(right=0.9)   # reset padding
            self.fig.tight_layout()               # let Matplotlib reclaim space
            return
        
        # ---- Otherwise, create a fresh cax
        divider = make_axes_locatable(self.ax)
        
        # ---- Get location and orientation
        location = self.GUI.Location_for_cbar.currentText()
        if location in ['top', 'bottom']:
            orientation = 'horizontal'
        else:
            orientation = 'vertical'
        
        # ---- Get sizing parameters
        try:
            fraction_val = float(self.GUI.fraction_for_cbar.text())
        except (ValueError, AttributeError):
            fraction_val = 3
            
        try:
            pad_val = float(self.GUI.pad_for_cbar.text())
        except (ValueError, AttributeError):
            pad_val = 5
            
        size_str = f"{fraction_val}%"
        pad_str  = f"{pad_val}%"
        self.cax = divider.append_axes(location, size=size_str, pad=pad_str)
        
        # Create dummy mappable just to initialize
        dummy_norm = mpl.colors.Normalize(vmin=1, vmax=1)
        dummy_sm = mpl.cm.ScalarMappable(norm=dummy_norm, cmap=cmap)
        
        # ---- Create the new colorbar
        self.cbar = self.fig.colorbar(dummy_sm, cax=self.cax, orientation=orientation)
        self.cbar.update_normal(sm)
        
        # ---- Get labels from GUI
        label = self.GUI.cbar_label.text()
        if label != '':
            try:
                self.cbar.set_label(label)
            except Exception as e:
                print(f'Error: Colorbar title not set because of error {e}')
        
        label_strs = self.GUI.labels_for_cbar.text().split(',')
        cbar_labels = [lbl.strip() for lbl in label_strs if lbl.strip() != '']
        try:
            num_ticks = int(self.GUI.ticknum_for_cbar.text().strip())
        except ValueError:
            num_ticks = None
            
        # Generate ticks
        if num_ticks and num_ticks > 1:
            cbar_ticks = np.linspace(1, n_colors, num_ticks)
        else:
            cbar_ticks = np.linspace(1, n_colors, n_colors)
        self.cbar.set_ticks(cbar_ticks)
        
        # If labels provided, must match number of ticks
        if cbar_labels and len(cbar_labels) != len(cbar_ticks):
            print("Warning: Number of labels does not match number of ticks.\nLabels are separated by commas\nIgnoring labels.")
            cbar_labels = []
        
        if cbar_labels:
            if orientation == 'vertical':
                self.cbar.ax.set_yticklabels(cbar_labels)
            else:
                self.cbar.ax.set_xticklabels(cbar_labels)
        
        if orientation == 'horizontal' and location == 'top':
            # Set the ticks position to the top
            self.cbar.ax.xaxis.set_ticks_position('top')
            self.cbar.ax.xaxis.set_label_position('top')
            
        if orientation == 'horizontal' and location == 'bottom':
            self.cbar.ax.xaxis.set_ticks_position('bottom')
            self.cbar.ax.xaxis.set_label_position('bottom')
            
        if orientation == 'vertical' and location == 'left':
            self.cbar.ax.yaxis.set_ticks_position('left')
            self.cbar.ax.yaxis.set_label_position('left')
    
    def set_IV_cycles_to_plot_and_shifts(self, n_colors, selected_indices, num_sweeps):
        """
        Process manual or user input cycles to plot.
        Create shifts based on user input, automatically filling
        missing positions with numeric placeholders. Works with selective
        file/cycle plotting.
    
        Parameters
        ----------
        n_colors : int
            Total number of color slots (files or cycles)
        selected_indices : list[int] or None
            Indices of files/cycles being plotted (0-based)
        num_sweeps : int
            Total number of sweeps/cycles available to bound the parsing
        """
        
        # --- Get cycles to plot from GUI or manual from Console ---
        manual = bool_map.get(self.GUI.cycles_to_plot_manual.currentText().strip().lower(), False)
        
        if manual == False:
            cycles_strs = self.GUI.cycles_to_plot.text()
            
        else:
            cycles_strs = self.GUI.console_input(f'Input cycles to plot for file {self.file_num+1} (comma separated)>>\n')
            print(f'Plotting cycles {cycles_strs} for file {self.file_num+1}')
        
        cycles_to_plot = self.parse_selection(cycles_strs, num_sweeps)
        
        # --- Get x shifts from GUI ---
        x_shifts_strs = self.GUI.x_axis_shifts.text().split(',')
        user_x_shifts = [float(lbl.strip()) for lbl in x_shifts_strs if lbl.strip() != '']
        
        # Start with default numeric shifts
        x_shifts = [0 for i in range(n_colors)]
        
        if len(user_x_shifts) == 0:
            # No user shifts given → just use numbers
            x_shifts = [0 for _ in range(n_colors)]
            # print(x_shifts)
        else:
            # --- Match user labels to selected indices ---
            if len(user_x_shifts) > len(selected_indices):
                # Too many labels, ignore extras
                user_x_shifts = user_x_shifts[:len(selected_indices)]
            elif len(user_x_shifts) < len(selected_indices):
                # Too few labels, fill the remaining with numbers
                # e.g. user_x_shifts = ['A', 'B'], selected_indices=[0,2,4]
                fill_count = len(selected_indices) - len(user_x_shifts)
                user_x_shifts += [0 for i in range(len(user_x_shifts), len(user_x_shifts) + fill_count)]
            
            # Map labels to the correct selected indices
            for idx, user_x_shifts in zip(selected_indices, user_x_shifts):
                if 0 <= idx < n_colors:
                    x_shifts[idx] = user_x_shifts
            
        # --- Get y shifts from GUI ---
        y_shifts_strs = self.GUI.y_axis_shifts.text().split(',')
        user_y_shifts = [float(lbl.strip()) for lbl in y_shifts_strs if lbl.strip() != '']
        
        # Start with default numeric shifts
        y_shifts = [int(i + 1) for i in range(n_colors)]
        
        if len(user_y_shifts) == 0:
            # No user shifts given → just use numbers
            y_shifts = [0 for _ in range(n_colors)]
        
        else:
            # --- Match user labels to selected indices ---
            if len(user_y_shifts) > len(selected_indices):
                # Too many labels, ignore extras
                user_y_shifts = user_y_shifts[:len(selected_indices)]
            elif len(user_y_shifts) < len(selected_indices):
                # Too few labels, fill the remaining with numbers
                # e.g. user_y_shifts = ['A', 'B'], selected_indices=[0,2,4]
                fill_count = len(selected_indices) - len(user_y_shifts)
                user_y_shifts += [int(i + 1) for i in range(len(user_y_shifts), len(user_y_shifts) + fill_count)]
            
            # Map labels to the correct selected indices
            for idx, user_y_shifts in zip(selected_indices, user_y_shifts):
                if 0 <= idx < n_colors:
                    y_shifts[idx] = user_y_shifts
        
        return x_shifts, y_shifts, cycles_to_plot
    
    def set_area_for_current_density(self):
        # --- Get area from GUI or manual from Console ---
        manual = False
        if hasattr(self.GUI, 'curr_den_area_manual'):
            manual = bool_map.get(self.GUI.curr_den_area_manual.currentText().strip().lower(), False)
        
        if manual == False:
            area_str = self.GUI.curr_den_area.text()
            
        else:
            area_str = self.GUI.console_input(f'Input electrode area for file {self.file_num+1}>>\n')
            print(f'Setting {area_str} cm² as area for file {self.file_num+1}')
        
        try:
            areas = [float(a.strip()) for a in area_str.split(',')]
            area_float = areas[0] if len(areas) == 1 else areas[self.file_num]
            if self.GUI.curr_den_units.currentText() == 'm²':
                area_float = area_float/10000                # 1 m² = 10000 cm²
                
        except Exception as e:
            print(f'Error: Input for area incorrect becuase of {e}\nSetting area = 1')
            area_float = 1
        
        return area_float
            
    def update_plotlim(self):
        '''
        Set Axis limits and tick multiples for IV plots
        '''
        # Grab values from GUI ('' if empty)
        x_multiple = self.GUI.x_axis_tickmultiple.text()
        xmin = self.GUI.echem_xminval.text()
        xmax = self.GUI.echem_xmaxval.text()
        
        y_multiple = self.GUI.y_axis_tickmultiple.text()
        ymin = self.GUI.echem_yminval.text()
        ymax = self.GUI.echem_ymaxval.text()
        # lim = (xmin, xmax), (ymin, ymax)
        
        x_minor_multiple = self.GUI.x_axis_minor_tickmultiple.text()
        y_minor_multiple = self.GUI.y_axis_minor_tickmultiple.text()
        
        xlim = (xmin, xmax)
        ylim = (ymin, ymax)
        
        # Update x-axis limits if both are provided
        if all(x != '' for x in xlim):
            try:
                self.ax.set_xlim(float(xlim[0]), float(xlim[1]))
            except Exception as e:
                print(f'Skiping setting x axis limit because of error: {e}')
                pass  # Could log or print warning
        
        # Update y-axis limits if both are provided
        if all(y != '' for y in ylim):
            try:
                self.ax.set_ylim(float(ylim[0]), float(ylim[1]))
            except Exception as e:
                print(f'Skiping setting y axis limit because of error: {e}')
                pass
        
        # Update x-axis tick multiple if provided
        if x_multiple != '':
            try:
                step = float(x_multiple)
                xmin, xmax = self.ax.get_xlim()
                n_ticks = abs((xmax - xmin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many major x-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.xaxis.set_major_locator(tk.AutoLocator())
                else:
                    self.ax.xaxis.set_major_locator(tk.MultipleLocator(float(x_multiple)))
            except Exception as e:
                print(f'Skiping setting x axis major tick multiple because of error: {e}')
                pass
        
        # Update y-axis tick multiple if provided
        if y_multiple != '':
            try:
                step = float(y_multiple)
                ymin, ymax = self.ax.get_ylim()
                n_ticks = abs((ymax - ymin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many major y-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.yaxis.set_major_locator(tk.AutoLocator())
                else:
                    self.ax.yaxis.set_major_locator(tk.MultipleLocator(float(y_multiple)))
            except Exception as e:
                print(f'Skiping setting y axis major tick multiple because of error: {e}')
                pass
        
        # Update x-axis minor tick multiple if provided
        if x_minor_multiple != '':
            try:
                step = float(x_minor_multiple)
                xmin, xmax = self.ax.get_xlim()
                n_ticks = abs((xmax - xmin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many minor x-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.xaxis.set_minor_locator(tk.AutoLocator())
                else:
                    self.ax.xaxis.set_minor_locator(tk.MultipleLocator(float(x_minor_multiple)))
            except Exception as e:
                print(f'Skiping setting x axis minor tick multiple because of error: {e}')
                pass
        
        # Update y-axis minor tick multiple if provided
        if y_minor_multiple != '':
            try:
                step = float(y_minor_multiple)
                ymin, ymax = self.ax.get_ylim()
                n_ticks = abs((ymax - ymin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many minor y-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.yaxis.set_minor_locator(tk.AutoLocator())
                else:
                    self.ax.yaxis.set_minor_locator(tk.MultipleLocator(float(y_minor_multiple)))
            except Exception as e:
                print(f'Skiping setting y axis minor tick multiple because of error: {e}')
                pass
        
        self.original_xlim = self.ax.get_xlim()
        self.original_ylim = self.ax.get_ylim()
    
    # ---- Analysis
    def notch_filter(self, i, calc_samp_freq):
        freq_strs = self.GUI.freqs_for_notch_filter.text().split(',')
        freqs = [lbl.strip() for lbl in freq_strs if lbl.strip() != '']
        
        if len(freqs) == 0:
            print('Error: Notch filter not set\nSet Frequencies with "," as delimiter')
            return i
        
        for freq in freqs:
            notch_freq = freq # Frequency to be removed (Hz)
            quality_factor = 30 # Quality factor. A higher Q results in a narrower notch.
            print(f'Calculated sampling frequency at {calc_samp_freq} Hz with {notch_freq} Hz filtered')
            
            b_notch, a_notch = signal.iirnotch(notch_freq, quality_factor, calc_samp_freq)

            # Apply the filter
            filtered_signal = signal.filtfilt(b_notch, a_notch, i)
            i = filtered_signal
        
        return i
    
    # ---- Plot Customizations
    def set_colormap_for_plot(self, n_colors):
        # 1. Read min/max and current selections from PyQt GUI
        cmin, cmax = self.update_colormap()
        category = self.GUI.category_combo.currentText()
        cmap_name = self.GUI.cmap_combo.currentText()

        # 2. Get the base colormap directly from the shared helper
        base_cmap = self.GUI.get_base_cmap(category, cmap_name)

        # 3. Truncate / sample for n_colors
        if n_colors == 1:
            cmap = mpl.colors.ListedColormap([base_cmap(0)])
        else:
            cmap = self.truncate_colormap(base_cmap, cmin,
                                          cmax, n_colors)

        # 4. Build ScalarMappable for plotting & colorbar
        norm = mpl.colors.Normalize(vmin=1, vmax=n_colors)
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        colors = [sm.to_rgba(i) for i in range(1, n_colors + 1)]

        return sm, colors, cmap
    
    def truncate_colormap(self, cmap, minval, maxval, n):
        """Return a truncated copy of a colormap"""
        new_cmap = LinearSegmentedColormap.from_list(
            f"trunc({cmap.name},{minval:.2f},{maxval:.2f})",
            cmap(np.linspace(minval, maxval, n)))
        return new_cmap
    
    def set_legend_labels(self, n_colors, selected_indices=None):
        """
        Create legend labels based on user input, automatically filling
        missing positions with numeric placeholders. Works with selective
        file/cycle plotting.
    
        Parameters
        ----------
        n_colors : int
            Total number of color slots (files or cycles)
        selected_indices : list[int] or None
            Indices of files/cycles being plotted (0-based)
        """
        # --- Get labels from GUI ---
        label_strs = self.GUI.labels_for_legend.text()
        decoded = self.interpret_user_string(label_strs).split(',')
        user_labels = [lbl.strip() for lbl in decoded if lbl.strip() != '']
        
        # Start with default numeric labels
        legend_labels = [str(i + 1) for i in range(n_colors)]
        
        if not user_labels:
            # No user labels given → just use numbers
            return legend_labels
    
        # --- Match user labels to selected indices ---
        if len(user_labels) > len(selected_indices):
            # Too many labels, ignore extras
            # print(f"Warning: {len(user_labels)} labels provided but only {len(selected_indices)} plotted. Extra labels ignored.")
            user_labels = user_labels[:len(selected_indices)]
        elif len(user_labels) < len(selected_indices):
            # Too few labels, fill the remaining with numbers
            # e.g. user_labels = ['A', 'B'], selected_indices=[0,2,4]
            fill_count = len(selected_indices) - len(user_labels)
            user_labels += [str(i + 1) for i in range(len(user_labels), len(user_labels) + fill_count)]
        
        # Map labels to the correct selected indices
        for idx, user_label in zip(selected_indices, user_labels):
            if 0 <= idx < n_colors:
                legend_labels[idx] = user_label
        
        return legend_labels
    
    def interpret_user_string(self, s):
        try:
            return codecs.decode(s, "unicode_escape")
        except Exception:
            return s
    
    def add_legend_to_plot(self):
        location = self.GUI.location_for_legend.currentText()
        handle_length = float(self.GUI.handle_length_legend.text())
        fontsize_ = self.GUI.fontsize_for_legend.text()
        if fontsize_ == '':
            fontsize_ = None
            
        self.ax.legend(fontsize=fontsize_,
                  labelcolor= 'k',
                  handlelength = handle_length,
                  loc = location)
    
    def set_line_markers_params(self, n_colors):
        '''Get line and marker styles from GUI'''
        marker_style = self.GUI.marker_style.currentText()
        marker_size = self.GUI.marker_width.text()
        line_style = self.GUI.line_style.currentText()
        line_size = self.GUI.line_width.text()
        
        # --- Get manual styles from GUI ---
        manual_ls_strs = self.GUI.manual_line_styles.text().split(',')
        manual_ls = [lbl.strip() for lbl in manual_ls_strs if lbl.strip() != '']
        
        manual_ms_strs = self.GUI.manual_marker_styles.text().split(',')
        manual_ms = [lbl.strip() for lbl in manual_ms_strs if lbl.strip() != '']
        
        # If no line styles provided
        if len(manual_ls)==0:
            line_style = [line_style for _ in range(n_colors)]
        # If line styles provided, must match number of colors
        elif len(manual_ls)>0 and len(manual_ls) != n_colors:
            print("Warning: Number of line styles does not match number of colors.\nLine styles are separated by commas\nIgnoring Manual LS...")
            line_style = [line_style for _ in range(n_colors)]
        else:
            line_style = manual_ls
        
        # If no marker styles provided
        if len(manual_ms)==0:
            marker_style = [marker_style for _ in range(n_colors)]
        # If marker styles provided, must match number of colors
        elif len(manual_ms)>0 and len(manual_ms) != n_colors:
            print("Warning: Number of marker styles does not match number of colors.\nMarker styles are separated by commas\nIgnoring Manual MS...")
            marker_style = [marker_style for _ in range(n_colors)]
        else:
            marker_style = manual_ms
        
        # Marker and Line size are always automatic
        marker_size = [marker_size for _ in range(n_colors)]
        line_size = [line_size for _ in range(n_colors)]
        
        return marker_style, marker_size, line_style, line_size
    
    def update_colormap(self):
        cmin = float(self.GUI.echem_cmap_minval.text())
        cmax = float(self.GUI.echem_cmap_maxval.text())
        
        
        if (cmin < 0) or (cmin > 1) or (cmax < 0) or (cmax > 1):
            print('\nInvalid colormap input! Min and max must be between 0 and 1.\n')
            return 0, 1
        
        return cmin, cmax
    
    # ---- EIS Plots
    def set_params_EIS(self):
        '''
        Grab display options from the GUI and initiate redrawing the plot.

        Returns
        -------
        None.
        '''
        
        EIS_selection = self.GUI.EIS_view_selection.currentText()
        
        overlay_val = self.GUI.overlay_combo.currentText()
        # Convert string to boolean using the dictionary
        Overlay = bool_map.get(overlay_val.strip().lower(), False)
        
        # Unit and axis labels
        impedance_unit_val = self.GUI.ImpedanceUnits_.currentText()
        
        # print('Params Set')
        if EIS_selection == 'Nyquist':
            self.plot_Nyquist(Overlay, impedance_unit_val)
        if EIS_selection == '|Z| Bode':
            self.plot_Bode('Z', Overlay, impedance_unit_val)
        if EIS_selection == 'Phase Bode':
            self.plot_Bode('Phase', Overlay, impedance_unit_val)
        
    def plot_Nyquist(self, Overlay, impedance_units):
        '''
        Make a Nyquist plot.
        '''
        
        # Decide how many colors are needed
        if self.file_max > 1 and Overlay == False and self.NUM_SWEEPS > 1:
            n_colors = self.NUM_SWEEPS
        else:
            n_colors = self.file_max if self.file_max > 1 else self.NUM_SWEEPS
        
        sm, colors, cmap = self.set_colormap_for_plot(n_colors)
        
        marker_styles, marker_sizes, line_styles, line_sizes = self.set_line_markers_params(n_colors)
        
        try:
            selected_files = self.parse_selection(self.GUI.files_to_plot_EIS.text(), self.file_max)
        except Exception:
            selected_files = list(range(self.file_max))
        
        if self.file_num in selected_files:
            x_shifts, y_shifts, cycles_to_plot = self.set_EIS_shifts(self.NUM_SWEEPS)
        
        if Overlay:
            selected_indices = selected_files
        else:
            selected_indices = cycles_to_plot
            
        units = Impedance_units_conv[impedance_units]
        
        legend_labels = self.set_legend_labels(n_colors, selected_indices)
        
        for count in range(self.NUM_SWEEPS):
            
            file_num = getattr(self, "file_num", 0)
            if file_num not in selected_files:
                continue
            if count not in cycles_to_plot:
                continue
            
            if Overlay:
                color_idx = self.file_num
            else:
                color_idx = count
            
            labeled_colors = set()
            # --- Determine label for this plotted line ---
            if Overlay:
                # Only label the first time each color is used
                # E.g. each file once
                if color_idx not in labeled_colors:
                    label = legend_labels[color_idx]
                    labeled_colors.add(color_idx)
                else:
                    label = None
            else:
                # Each cycle gets its own label
                label = legend_labels[color_idx]
                
            self.ax.plot(self.real_Z[count]/units  + x_shifts[count],
                         self.imag_Z[count]/units  + y_shifts[count],
                         color=colors[color_idx],
                         marker = marker_styles[color_idx],
                         markersize = marker_sizes[color_idx],
                         linestyle = line_styles[color_idx],
                         linewidth = line_sizes[color_idx], 
                         label = label)
            
            add_inset = bool_map.get(self.GUI.Inset_.currentText().strip().lower(), False)
            if add_inset == True:
                try:
                    width = float(self.GUI.percent_width_Inset.text())
                    height = float(self.GUI.percent_height_Inset.text())
                except:
                    print('Error: Set width and height for inset. Default = 35')
                    width = 25
                    height = 25
                    
                location = self.GUI.location_for_Inset.currentText()
                xmin = self.GUI.xminval_Inset.text()
                xmax = self.GUI.xmaxval_Inset.text()
                ymin = self.GUI.yminval_Inset.text()
                ymax = self.GUI.ymaxval_Inset.text()
                xlim = (xmin, xmax)
                ylim = (ymin, ymax)
                
                if all(x == '' for x in xlim) and all(y == '' for y in ylim):
                    print('Error: set x and y limits for inset')
                    xlim = (0, 1)
                    ylim = (0, 1)
                    
                axins = inset_axes(self.ax, width=f"{width}%", height=f"{height}%", loc=location,)
                axins.plot(self.real_Z[count]/units  + x_shifts[count],
                             self.imag_Z[count]/units  + y_shifts[count],
                             color=colors[color_idx],
                             marker = marker_styles[color_idx],
                             markersize = marker_sizes[color_idx],
                             linestyle = line_styles[color_idx],
                             linewidth = line_sizes[color_idx], )
                axins.set_facecolor('none')
                
                add_ticks_inset = bool_map.get(self.GUI.Ticks_Inset.currentText().strip().lower(), False)
                if add_ticks_inset == False:
                    axins.tick_params(labelleft=False, labelbottom=False, left=False, bottom=False)
                
                zoom_color = self.GUI.Color_Inset.text()
                
                # Update x-axis limits if both are provided
                try:
                    axins.set_xlim(float(xlim[0]), float(xlim[1]))
                except Exception as e:
                    print(f'Skiping setting x axis limit because of error: {e}')
                    axins.set_xlim(0, 1)
                    pass  # Could log or print warning
                
                # Update y-axis limits if both are provided
                try:
                    axins.set_ylim(float(ylim[0]), float(ylim[1]))
                except Exception as e:
                    print(f'Skiping setting y axis limit because of error: {e}')
                    axins.set_ylim(0, 1)
                    pass
                
                xmultiple = self.GUI.x_axis_tickmultiple_Inset.text()
                if xmultiple != '':
                    try:
                        axins.xaxis.set_major_locator(tk.MultipleLocator(float(xmultiple)))
                    except Exception as e:
                        print(f'Skiping setting x axis major tick multiple because of error: {e}')
                        pass
                
                ymultiple = self.GUI.y_axis_tickmultiple_Inset.text()
                if ymultiple != '':
                    try:
                        axins.yaxis.set_major_locator(tk.MultipleLocator(float(ymultiple)))
                    except Exception as e:
                        print(f'Skiping setting x axis major tick multiple because of error: {e}')
                        pass
                
                spine_LS = self.GUI.spine_line_style_Inset.currentText()
                axins.spines['bottom'].set_color(zoom_color)
                axins.spines['bottom'].set_linestyle(spine_LS)
                axins.spines['top'].set_color(zoom_color) 
                axins.spines['top'].set_linestyle(spine_LS)
                axins.spines['right'].set_color(zoom_color)
                axins.spines['right'].set_linestyle(spine_LS)
                axins.spines['left'].set_color(zoom_color)
                axins.spines['left'].set_linestyle(spine_LS)
                
                axins.tick_params(
                    labelsize=8,
                    length=4,
                    color=zoom_color,
                    which='both')
                zoom_LS = self.GUI.zoom_line_style_Inset.currentText()
                rect, lines = self.ax.indicate_inset_zoom(axins, edgecolor=zoom_color,
                                                     linewidth = 1, linestyle=zoom_LS)
                
                lines[0].set_visible(True)      # Lower left
                lines[0].set_linestyle(self.GUI.lowerleft_line_style_Inset.currentText())
                lines[1].set_visible(True)        # Upper left
                lines[1].set_linestyle(self.GUI.upperleft_line_style_Inset.currentText())
                lines[2].set_visible(True)        # Lower right
                lines[2].set_linestyle(self.GUI.lowerright_line_style_Inset.currentText())
                lines[3].set_visible(True)      # Upper right
                lines[3].set_linestyle(self.GUI.upperright_line_style_Inset.currentText())
        
        box_asp = self.GUI.box_aspect_EIS.text()
        if box_asp != '':
            try:
                self.ax.set_box_aspect(abs(float(box_asp)))
            except ValueError as e:
                print(f'Error: Box aspect not set beacuse of {e}')
                self.ax.set_box_aspect(None)
        else:
            self.ax.set_box_aspect(None)
            
        self.ax.set_xscale(self.GUI.Scale_EIS.currentText())
        
        cus_xlabel = self.GUI.x_custom_label.text()
        cus_ylabel = self.GUI.y_custom_label.text()
        if cus_xlabel == '':
            self.ax.set_xlabel(f"Z ' ({impedance_units})")
        else:
            self.ax.set_xlabel(cus_xlabel)
        
        if cus_ylabel == '':
            self.ax.set_ylabel(f"- Z '' ({impedance_units})")
        else:
            self.ax.set_ylabel(cus_ylabel)
        
        self.update_plotlim_EIS()
        
        title = self.GUI.title_name_EIS.text()
        if title != '':
            try:
                self.ax.set_title(title)
            except ValueError:
                pass
        
        add_legend = bool_map.get(self.GUI.Legend_.currentText().strip().lower(), False)
        if add_legend == True:
            self.add_legend_to_plot()
            
    
    def plot_Bode(self, option, Overlay, impedance_units):
        '''
        Make a Bode plot
        '''
        
        # Decide how many colors are needed
        if self.file_max > 1 and Overlay == False and self.NUM_SWEEPS > 1:
            n_colors = self.NUM_SWEEPS
        else:
            n_colors = self.file_max if self.file_max > 1 else self.NUM_SWEEPS
        
        sm, colors, cmap = self.set_colormap_for_plot(n_colors)
        
        marker_styles, marker_sizes, line_styles, line_sizes = self.set_line_markers_params(n_colors) 
        
        try:
            selected_files = self.parse_selection(self.GUI.files_to_plot_EIS.text(), self.file_max)
        except Exception:
            selected_files = list(range(self.file_max))
        
        if self.file_num in selected_files:
            x_shifts, y_shifts, cycles_to_plot = self.set_EIS_shifts(n_colors)
        
        if Overlay:
            selected_indices = selected_files
        else:
            selected_indices = cycles_to_plot
            
        units = Impedance_units_conv[impedance_units]
        
        legend_labels = self.set_legend_labels(n_colors, selected_indices)
        
        for count in range(self.NUM_SWEEPS):
            file_num = getattr(self, "file_num", 0)
            if file_num not in selected_files:
                continue
            if count not in cycles_to_plot:
                continue
            
            if Overlay:
                color_idx = self.file_num
            else:
                color_idx = count
            
            labeled_colors = set()
            # --- Determine label for this plotted line ---
            if Overlay:
                # Only label the first time each color is used
                # E.g. each file once
                if color_idx not in labeled_colors:
                    label = legend_labels[color_idx]
                    labeled_colors.add(color_idx)
                else:
                    label = None
            else:
                # Each cycle gets its own label
                label = legend_labels[color_idx]
                
            if option == 'Z':
                self.ax.plot(self.freq[count]  + x_shifts[count],
                             np.log10(self.abs_Z[count])/units + y_shifts[count],
                             color=colors[color_idx],
                             marker = marker_styles[color_idx],
                             markersize = marker_sizes[color_idx],
                             linestyle = line_styles[color_idx],
                             linewidth = line_sizes[color_idx], 
                             label = label)
                ylabel = f'log(|Z|) ({impedance_units})'
                
            elif option == 'Phase':
                self.ax.plot(self.freq[count]  + x_shifts[count], 
                             self.phase[count] + y_shifts[count],
                             color=colors[color_idx],
                             marker = marker_styles[color_idx],
                             markersize = marker_sizes[color_idx],
                             linestyle = line_styles[color_idx],
                             linewidth = line_sizes[color_idx], 
                             label = label)
                ylabel = r'Phase ($\degree$)'
            
            add_inset = bool_map.get(self.GUI.Inset_.currentText().strip().lower(), False)
            if add_inset == True:
                try:
                    width = float(self.GUI.percent_width_Inset.text())
                    height = float(self.GUI.percent_height_Inset.text())
                except:
                    print('Error: Set width and height for inset. Default = 35')
                    width = 25
                    height = 25
                    
                location = self.GUI.location_for_Inset.currentText()
                xmin = self.GUI.xminval_Inset.text()
                xmax = self.GUI.xmaxval_Inset.text()
                ymin = self.GUI.yminval_Inset.text()
                ymax = self.GUI.ymaxval_Inset.text()
                xlim = (xmin, xmax)
                ylim = (ymin, ymax)
                
                if all(x == '' for x in xlim) and all(y == '' for y in ylim):
                    print('Error: set x and y limits for inset')
                    xlim = (0, 1)
                    ylim = (0, 1)
                    
                axins = inset_axes(self.ax, width=f"{width}%", height=f"{height}%", loc=location,)
                
                if option == 'Z':
                    axins.plot(self.freq[count]  + x_shifts[count],
                                 np.log10(self.abs_Z[count])/units + y_shifts[count],
                                 color=colors[color_idx],
                                 marker = marker_styles[color_idx],
                                 markersize = marker_sizes[color_idx],
                                 linestyle = line_styles[color_idx],
                                 linewidth = line_sizes[color_idx],)
                elif option == 'Phase':
                    axins.plot(self.freq[count]  + x_shifts[count], 
                                 self.phase[count] + y_shifts[count],
                                 color=colors[color_idx],
                                 marker = marker_styles[color_idx],
                                 markersize = marker_sizes[color_idx],
                                 linestyle = line_styles[color_idx],
                                 linewidth = line_sizes[color_idx],)
                axins.set_facecolor('none')
                
                add_ticks_inset = bool_map.get(self.GUI.Ticks_Inset.currentText().strip().lower(), False)
                if add_ticks_inset == False:
                    axins.tick_params(labelleft=False, labelbottom=False, left=False, bottom=False)
                
                zoom_color = self.GUI.Color_Inset.text()
                
                # Update x-axis limits if both are provided
                try:
                    axins.set_xlim(float(xlim[0]), float(xlim[1]))
                except Exception as e:
                    print(f'Skiping setting x axis limit because of error: {e}')
                    axins.set_xlim(0, 1)
                    pass  # Could log or print warning
                
                # Update y-axis limits if both are provided
                try:
                    axins.set_ylim(float(ylim[0]), float(ylim[1]))
                except Exception as e:
                    print(f'Skiping setting y axis limit because of error: {e}')
                    axins.set_ylim(0, 1)
                    pass
                
                xmultiple = self.GUI.x_axis_tickmultiple_Inset.text()
                if xmultiple != '':
                    try:
                        axins.xaxis.set_major_locator(tk.MultipleLocator(float(xmultiple)))
                    except Exception as e:
                        print(f'Skiping setting x axis major tick multiple because of error: {e}')
                        pass
                
                ymultiple = self.GUI.y_axis_tickmultiple_Inset.text()
                if ymultiple != '':
                    try:
                        axins.yaxis.set_major_locator(tk.MultipleLocator(float(ymultiple)))
                    except Exception as e:
                        print(f'Skiping setting x axis major tick multiple because of error: {e}')
                        pass
                
                spine_LS = self.GUI.spine_line_style_Inset.currentText()
                axins.spines['bottom'].set_color(zoom_color)
                axins.spines['bottom'].set_linestyle(spine_LS)
                axins.spines['top'].set_color(zoom_color) 
                axins.spines['top'].set_linestyle(spine_LS)
                axins.spines['right'].set_color(zoom_color)
                axins.spines['right'].set_linestyle(spine_LS)
                axins.spines['left'].set_color(zoom_color)
                axins.spines['left'].set_linestyle(spine_LS)
                
                axins.tick_params(
                    labelsize=8,
                    length=4,
                    color=zoom_color,
                    which='both')
                zoom_LS = self.GUI.zoom_line_style_Inset.currentText()
                rect, lines = self.ax.indicate_inset_zoom(axins, edgecolor=zoom_color,
                                                     linewidth = 1, linestyle=zoom_LS)
                
                lines[0].set_visible(True)      # Lower left
                lines[0].set_linestyle(self.GUI.lowerleft_line_style_Inset.currentText())
                lines[1].set_visible(True)        # Upper left
                lines[1].set_linestyle(self.GUI.upperleft_line_style_Inset.currentText())
                lines[2].set_visible(True)        # Lower right
                lines[2].set_linestyle(self.GUI.lowerright_line_style_Inset.currentText())
                lines[3].set_visible(True)      # Upper right
                lines[3].set_linestyle(self.GUI.upperright_line_style_Inset.currentText())
            count += 1
        
        box_asp = self.GUI.box_aspect_EIS.text()
        if box_asp != '':
            try:
                self.ax.set_box_aspect(abs(float(box_asp)))
            except ValueError as e:
                print(f'Error: Box aspect not set beacuse of {e}')
                self.ax.set_box_aspect(None)
        else:
            self.ax.set_box_aspect(None)
            
        self.ax.set_xscale(self.GUI.Scale_EIS.currentText())
        
        cus_xlabel = self.GUI.x_custom_label.text()
        cus_ylabel = self.GUI.y_custom_label.text()
        if cus_xlabel == '':
            self.ax.set_xlabel('Frequency (Hz)')
        else:
            self.ax.set_xlabel(cus_xlabel)
        
        if cus_ylabel == '':
            self.ax.set_ylabel(ylabel)
        else:
            self.ax.set_ylabel(cus_ylabel)
        
        self.update_plotlim_EIS()
        
        title = self.GUI.title_name_EIS.text()
        if title != '':
            try:
                self.ax.set_title(title)
            except ValueError:
                pass
            
        add_legend = bool_map.get(self.GUI.Legend_.currentText().strip().lower(), False)
        if add_legend == True:
            self.add_legend_to_plot()
            
    
    def update_plotlim_EIS(self):
        '''
        Set Axis limits and tick multiples for EIS plots
        '''
        x_multiple = self.GUI.x_axis_tickmultiple_EIS.text()
        xmin = self.GUI.echem_xminval_EIS.text()
        xmax = self.GUI.echem_xmaxval_EIS.text()
        
        y_multiple = self.GUI.y_axis_tickmultiple_EIS.text()
        ymin = self.GUI.echem_yminval_EIS.text()
        ymax = self.GUI.echem_ymaxval_EIS.text()
        # lim = (xmin, xmax), (ymin, ymax)
        
        x_minor_multiple = self.GUI.x_axis_minor_tickmultiple_EIS.text()
        y_minor_multiple = self.GUI.y_axis_minor_tickmultiple_EIS.text()
        
        xlim = (xmin, xmax)
        ylim = (ymin, ymax)
        
        # Update x-axis limits if both are provided
        if all(x != '' for x in xlim):
            try:
                self.ax.set_xlim(float(xlim[0]), float(xlim[1]))
            except Exception as e:
                print(f'Skiping setting x axis limit because of error: {e}')
                pass  # Could log or print warning
        
        # Update y-axis limits if both are provided
        if all(y != '' for y in ylim):
            try:
                self.ax.set_ylim(float(ylim[0]), float(ylim[1]))
            except Exception as e:
                print(f'Skiping setting y axis limit because of error: {e}')
                pass
        
        # Update x-axis tick multiple if provided
        if x_multiple != '':
            try:
                step = float(x_multiple)
                xmin, xmax = self.ax.get_xlim()
                n_ticks = abs((xmax - xmin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many major x-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.xaxis.set_major_locator(tk.AutoLocator())
                else:
                    self.ax.xaxis.set_major_locator(tk.MultipleLocator(float(x_multiple)))
            except Exception as e:
                print(f'Skiping setting x axis major tick multiple because of error: {e}')
                pass
        
        # Update y-axis tick multiple if provided
        if y_multiple != '':
            try:
                step = float(y_multiple)
                ymin, ymax = self.ax.get_ylim()
                n_ticks = abs((ymax - ymin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many major y-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.yaxis.set_major_locator(tk.AutoLocator())
                else:
                    self.ax.yaxis.set_major_locator(tk.MultipleLocator(float(y_multiple)))
            except Exception as e:
                print(f'Skiping setting y axis major tick multiple because of error: {e}')
                pass
        
        # Update x-axis minor tick multiple if provided
        if x_minor_multiple != '':
            try:
                step = float(x_minor_multiple)
                xmin, xmax = self.ax.get_xlim()
                n_ticks = abs((xmax - xmin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many minor x-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.xaxis.set_minor_locator(tk.AutoLocator())
                else:
                    self.ax.xaxis.set_minor_locator(tk.MultipleLocator(float(x_minor_multiple)))
            except Exception as e:
                print(f'Skiping setting x axis minor tick multiple because of error: {e}')
                pass
        
        # Update y-axis minor tick multiple if provided
        if y_minor_multiple != '':
            try:
                step = float(y_minor_multiple)
                ymin, ymax = self.ax.get_ylim()
                n_ticks = abs((ymax - ymin) / step)
                if n_ticks > 100:
                    print(f"Error ⚠️ Too many minor y-ticks ({int(n_ticks)}). Using AutoLocator instead...")
                    self.ax.yaxis.set_minor_locator(tk.AutoLocator())
                else:
                    self.ax.yaxis.set_minor_locator(tk.MultipleLocator(float(y_minor_multiple)))
            except Exception as e:
                print(f'Skiping setting y axis minor tick multiple because of error: {e}')
                pass
        
        self.original_xlim = self.ax.get_xlim()
        self.original_ylim = self.ax.get_ylim()
    
    def set_EIS_shifts(self, n_colors):
        # --- Get cycles to plot from GUI or manual from Console ---
        manual = bool_map.get(self.GUI.cycles_to_plot_manual_EIS.currentText().strip().lower(), False)
        
        if manual == False:
            cycles_strs = self.GUI.cycles_to_plot_EIS.text()
            
        else:
            cycles_strs = self.GUI.console_input(f'Input cycles to plot for file {self.file_num+1} (comma separated)>>\n')
        
        cycles_to_plot = self.parse_selection(cycles_strs, n_colors)
        
        # --- Get x shifts from GUI ---
        x_shifts_strs = self.GUI.x_axis_shifts_EIS.text().split(',')
        x_shifts = [float(lbl.strip()) for lbl in x_shifts_strs if lbl.strip() != '']
        
        if len(x_shifts)==0:
            x_shifts = [0 for _ in range(n_colors)]
            
        # If labels provided, must match number of colors
        if len(x_shifts)>0 and len(x_shifts) != n_colors:
            print("Warning: Number of x shifts does not match number of colors.\nShifts are separated by commas\nIgnoring shifts...")
            x_shifts = [0 for _ in range(n_colors)]
            
        # --- Get y shifts from GUI ---
        y_shifts_strs = self.GUI.y_axis_shifts_EIS.text().split(',')
        y_shifts = [float(lbl.strip()) for lbl in y_shifts_strs if lbl.strip() != '']
        
        if len(y_shifts)==0:
            y_shifts = [0 for _ in range(n_colors)]
            
        # If labels provided, must match number of colors
        if len(y_shifts)>0 and len(y_shifts) != n_colors:
            print("Warning: Number of y shifts does not match number of colors.\nShifts are separated by commas\nIgnoring shifts...")
            y_shifts = [0 for _ in range(n_colors)]
        
        return x_shifts, y_shifts, cycles_to_plot
    
    # ---- Extra Functions
    def parse_selection(self, selection_str, max_val):
        """
        Parse selection strings like '1,3-5' or 'all' into a list of integers.
        max_val ensures we don’t exceed available indices.
        """
        selection_str = selection_str.strip().lower()
        if selection_str in ('all', ''):
            return list(range(max_val))
        
        result = set()
        for part in selection_str.split(','):
            part = part.strip()
            if '-' in part:
                start, end = part.split('-')
                result.update(range(int(start)-1, int(end)))  # zero-indexed
            else:
                try:
                    idx = int(part) - 1
                    if 0 <= idx < max_val:
                        result.add(idx)
                    else:
                        print(f'Warning {idx+1} is out of bounds for cycles or files to plot')
                except ValueError:
                    print('Error: Cycles and Files are integers separated by commas\nIgnoring...')
                    pass
        return sorted(result)
        
        
class Peak_analysis():
    def __init__(self, ax, GUI):
        self.ax = ax
        self.GUI = GUI
        
    def choose_most_prominent(self, peaks, props):
        idx_max = [i for i, prom in enumerate(props['prominences']) 
               if prom == max(props['prominences'])][0]
        
        peak_max = np.array([peaks[idx_max]])
        prop_max = {key: np.array([arr[idx_max]]) for key, arr in props.items()}
        
        return peak_max, prop_max
    
    def split_into_segments(self):
        """
        Returns a list of (start_idx, end_idx) tuples for each sweep segment.
        Identifies all vertices where the sweep direction changes.
        """
        V_smooth = savgol_filter(self.V, window_length=51, polyorder=3)
        dV = np.diff(V_smooth)
        sign_change = np.where(np.sign(dV[:-1]) != np.sign(dV[1:]))[0] + 1
        
        # Plot segments (optional)
        # for s in sign_change:
        #     self.ax.plot(self.V[s], self.I[s], 'o', color='k')
            
        # Build segment boundaries
        segments = []
        prev = 0
        for v in sign_change:
            segments.append((prev, v))
            prev = v
        segments.append((prev, len(self.V) - 1))  # final segment
        # print(segments)
        return segments
    
    def nearest_on_same_segment(self, target_V, peak_idx):
        """
        Finds the nearest index to target_V within the SAME CV sweep segment
        that contains the peak.
        """
        segments = self.split_into_segments()
    
        # Find which segment the peak belongs to
        for (start, end) in segments:
            if start <= peak_idx <= end:
                segment_start, segment_end = start, end
                break
        else:
            raise RuntimeError("Peak index not in any segment — unexpected!")
    
        # Select that segment
        V_seg = self.V[segment_start:segment_end+1]
        
        # Find nearest point within that sweep
        local_idx = np.argmin(np.abs(V_seg - target_V))
        global_idx = local_idx + segment_start
    
        return global_idx
    
    def draw_baseline_and_correct_peak(self, idx_base, peak_idx, pc, bc):
        """
        Draws a baseline from (idx_base) using the next 5 points,
        clips the line so it ends exactly at the peak potential,
        draws a vertical connector, returns Ip_corrected.
        """
        # Safety check
        if idx_base + 5 >= len(self.V):
            raise ValueError("Baseline reference point + 5 exceeds data length.")
    
        # Two baseline points
        x1, y1 = self.V[idx_base],     self.I[idx_base]
        x2, y2 = self.V[idx_base+10],   self.I[idx_base+10]
    
        # Linear fit (baseline slope & intercept)
        m = (y2 - y1) / (x2 - x1)
        b = y1 - m * x1
    
        # Peak position
        Vp = self.V[peak_idx]
        Ip = self.I[peak_idx]
    
        # Baseline value at peak potential
        I_baseline_at_peak = m * Vp + b
    
        # Corrected Ip
        Ip_corrected = Ip - I_baseline_at_peak
    
        # Plotting
        try:
            linewidth = float(self.GUI.baseline_analysis_line_width.text())
        except Exception as e:
            print(f'Linewidth set to 1 because of error: {e}')
            linewidth = 1
        linestyle = self.GUI.baseline_analysis_line_style.currentText()

        # Draw the clipped baseline segment
        self.ax.plot([x1, Vp], [m*x1 + b, I_baseline_at_peak],
                color=bc, linestyle=linestyle, linewidth=linewidth)
    
        # Vertical connection from peak to baseline
        self.ax.plot([Vp, Vp], [I_baseline_at_peak, Ip],
                color=pc, linestyle=linestyle, linewidth=linewidth)
    
        return Ip_corrected, I_baseline_at_peak
    
    def rev_peak_finder(self, t, V, I):
        self.t = t
        self.V = V
        self.I = I
        self.ref_units = self.GUI.potential_units_combo.currentText()
        self.current_units = self.GUI.current_units_combo.currentText()
        peak_color = self.GUI.peak_analysis_color.text()
        base_color = self.GUI.baseline_analysis_color.text()
        if not is_color_like(peak_color):
            peak_color = '#C44E52'
            print('Invalid peak color. Setting default = "red"')
        if not is_color_like(base_color):
            peak_color = '#55A868'
            print('Invalid baseline color. Setting default = "green"')
        
        prominence = float(self.GUI.prominence_peak.text())
        height = float(self.GUI.height_peak.text())
        
        peak_max, prop_max = find_peaks(I, prominence=prominence, height=height)
        peak_min, prop_min = find_peaks(-I, prominence=prominence, height=height)        
        
        if (len(peak_max) == 0) :                  # Cathodic scan
            print('No oxidative peaks found')
        else:
            prom_peak_max, prom_prop_max = self.choose_most_prominent(peak_max, prop_max)
            E_pc = V[prom_peak_max]
            self.ax.plot(E_pc, I[prom_peak_max], 'o', color=peak_color)
            
            volt_ox_input = self.GUI.oxidative_baseline_voltage.text()
            
            if volt_ox_input != '':
                try:
                    volt = float(volt_ox_input)
                    idx = self.nearest_on_same_segment(volt, prom_peak_max[0])
                    self.ax.plot(V[idx], I[idx], 'o', color=base_color)
                    Ip_corr, I_base_at_peak = self.draw_baseline_and_correct_peak(
                        idx,
                        prom_peak_max[0],
                        peak_color,
                        base_color)
                    print(f"Ip_oxidative = {Ip_corr:.3f} {self.current_units}")
                    
                except Exception as e:
                    print(f'Skiping baseline correction and peak current analysis because of error: {e}')
                    Ip_corr = None
                    pass
        
        if (len(peak_min) == 0) :                 # Anodic scan
            print('No reductive peaks found')
        else:
            prom_peak_min, prom_prop_min = self.choose_most_prominent(peak_min, prop_min)
            E_pa = V[prom_peak_min]
            self.ax.plot(E_pa, I[prom_peak_min], 'o', color=peak_color)
            
            volt_red_input = self.GUI.reductive_baseline_voltage.text()
            
            if volt_red_input != '':
                try:
                    volt = float(volt_red_input)
                    idx = self.nearest_on_same_segment(volt, prom_peak_min[0])
                    self.ax.plot(V[idx], I[idx], 'o', color=base_color)
                    Ip_corr, I_base_at_peak = self.draw_baseline_and_correct_peak(
                        idx,
                        prom_peak_min[0],
                        peak_color,
                        base_color)
                    print(f"Ip_reductive = {Ip_corr:.3f} {self.current_units}")
                    
                except Exception as e:
                    print(f'Skiping baseline correction and peak current analysis because of error: {e}')
                    pass
        
        if (len(peak_max) != 0) and (len(peak_min) != 0):
            E_half = 0.5 * (E_pa + E_pc)
            dE = E_pa - E_pc
            dI = I[prom_peak_max] - I[prom_peak_min]
            print(f'\u0394E = {dE[0]:.3f} {self.ref_units}\n'+
                  f'\u0394I = {dI[0]:.3f} {self.current_units}\n'+
                  f'E½ = {E_half[0]:.3f} {self.ref_units}\n')
    
    def irr_peak_finder(self, t, V, I):
        self.t = t
        self.V = V
        self.I = I
        self.ref_units = self.GUI.potential_units_combo.currentText()
        self.current_units = self.GUI.current_units_combo.currentText()
        peak_color = self.GUI.peak_analysis_color.text()
        if not is_color_like(peak_color):
            peak_color = '#C44E52'
            print('Invalid peak color. Setting default = "red"')
        
        prominence = float(self.GUI.prominence_peak.text())
        height = float(self.GUI.height_peak.text())
        
        peak_max, prop_max = find_peaks(I, prominence=prominence, height=height)
        peak_min, prop_min = find_peaks(-I, prominence=prominence, height=height)        
        
        if (len(peak_max) == 0) :                  # Cathodic scan
            print('No oxidative peaks found')
        else:
            for idx in peak_max:
                self.ax.plot(V[idx], I[idx], 'o', color=peak_color)
                print(f'( {V[idx]:.3f} {self.ref_units}, {I[idx]:.3f} {self.current_units} )')
            
        
        if (len(peak_min) == 0) :                 # Anodic scan
            print('No reductive peaks found')
        else:
            for idx in peak_min:
                self.ax.plot(V[idx], I[idx], 'o', color=peak_color)
                print(f'( {V[idx]:.3f} {self.ref_units}, {I[idx]:.3f} {self.current_units} )')
            
class Integration_analysis():
    def __init__(self, ax, GUI):
        self.ax = ax
        self.GUI = GUI
        
    def integrate_cv_charge(self, x, y, t, indices, current_scale, potential_scale):
        """Integrate a single directed CV interval with an endpoint baseline.

        Bounds are in displayed potential units; time is in seconds.
        High-to-low bounds select cathodic, low-to-high select anodic.
        """
        from scipy.integrate import trapezoid
        try:
            start = float(self.GUI.left_target.text())
            end = float(self.GUI.right_target.text())
            x, y, t = (np.asarray(a, dtype=float) for a in (x, y, t))
            indices = np.asarray(indices)
            if not (len(x) == len(y) == len(t) == len(indices)):
                raise ValueError('Potential, current and time arrays are not aligned.')
            if not np.all(np.isfinite([start, end, current_scale, potential_scale])) or start == end or current_scale <= 0:
                raise ValueError('Enter two distinct finite bounds and valid units.')
            direction = 1 if end > start else -1
            # Find directional crossings, without joining gaps in filtered data.
            segments = np.split(np.arange(len(x)), np.flatnonzero(np.diff(indices) != 1) + 1)
            matches = []
            for seg in segments:
                if len(seg) < 2:
                    continue
                xx, yy, tt = x[seg], y[seg], t[seg]
                if not np.all(np.isfinite([xx, yy, tt])) or np.any(np.diff(tt) <= 0):
                    continue
                z = direction * xx
                a, b = direction * start, direction * end
                starts = np.flatnonzero((z[:-1] <= a) & (z[1:] > a))
                ends = np.flatnonzero((z[:-1] < b) & (z[1:] >= b))
                for j in starts:
                    later = ends[ends >= j]
                    if not len(later):
                        continue
                    k = later[0]
                    # Reject a path that returned outside the interval before reaching its end.
                    if np.any(z[j+1:k+1] < a) or np.any(z[j+1:k+1] > b):
                        continue
                    f0 = (start - xx[j]) / (xx[j+1] - xx[j])
                    f1 = (end - xx[k]) / (xx[k+1] - xx[k])
                    xs = np.r_[start, xx[j+1:k+1], end]
                    ys = np.r_[yy[j]+f0*(yy[j+1]-yy[j]), yy[j+1:k+1], yy[k]+f1*(yy[k+1]-yy[k])]
                    ts = np.r_[tt[j]+f0*(tt[j+1]-tt[j]), tt[j+1:k+1], tt[k]+f1*(tt[k+1]-tt[k])]
                    keep = np.r_[True, np.diff(ts) > 0]
                    matches.append((xs[keep], ys[keep], ts[keep]))
            if len(matches) != 1:
                raise ValueError(f'Found {len(matches)} matching sweep intervals; select one cycle or adjust bounds.')
            xs, ys, ts = matches[0]
            baseline = ys[0] + (ys[-1]-ys[0])*(xs-start)/(end-start)
            corrected = (ys-baseline)*current_scale
            charge = trapezoid(corrected, ts)
            integral = trapezoid(corrected, xs*potential_scale)
            print(f'{"Anodic" if direction > 0 else "Cathodic"} integration')
            print(f'Integral: {integral:.8g} A·V')
            print(f'Charge: {charge:.8g} C ({charge*1e6:.6g} µC)')
            marker = self.GUI.marker_style_int.currentText()
            color = self.GUI.int_color.text()
            face = self.GUI.int_area_color.text()
            alpha = float(self.GUI.int_alpha.text())
            if not is_color_like(color):
                color = '#C44E52'
            if not is_color_like(face):
                face = '#000000'
            self.ax.plot(xs[[0,-1]], ys[[0,-1]], linestyle='None', marker=marker, color=color)
            self.ax.plot(xs, baseline, linestyle='--', color=color)
            self.ax.fill_between(xs, ys, baseline, color=face, alpha=alpha)
            return charge
        except Exception as e:
            print(f'Error with CV charge integration: {e}')
            return None
        
    def integrate_(self, x, y):
        try:
            left_target = float(self.GUI.left_target.text())
            left_bound = min(range(len(x)), key=lambda i: abs(x[i] - left_target))
            # print(v[left_bound])
            
            right_target = float(self.GUI.right_target.text())
            right_bound = min(range(len(x)), key=lambda i: abs(x[i] - right_target))
            # print(v[right_bound])
            
            integral = np.trapz(y[left_bound:right_bound]-y[left_bound], x[left_bound:right_bound])
            print(f'Integral: {integral}')
            
            marker_style = self.GUI.marker_style_int.currentText()
            peak_color = self.GUI.int_color.text()
            alpha = float(self.GUI.int_alpha.text())
            face_color = self.GUI.int_area_color.text()
            if not is_color_like(peak_color):
                peak_color = '#C44E52'
                print('Invalid marker color. Setting default = "red"')
            if not is_color_like(face_color):
                face_color = '#000000'
                print('Invalid face color. Setting default = "black"')
                
            self.ax.plot(x[left_bound], y[left_bound],
                         marker=marker_style, color=peak_color)
            self.ax.plot(x[right_bound], y[right_bound],
                         marker=marker_style, color=peak_color)
            
            verts = [(x[left_bound], y[left_bound]),
                      *zip(x[left_bound:right_bound +1],
                           y[left_bound:right_bound +1]),
                      (x[right_bound], y[left_bound])]
            polygon = Polygon(verts, closed=True, facecolor=face_color, edgecolor='k', alpha=alpha)
    
            # 4. Add the polygon to the axes
            self.ax.add_patch(polygon)
        except Exception as e:
            print(f'Error with Integration analysis: {e}')
            
            
            
