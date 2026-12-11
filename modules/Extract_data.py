import numpy as np
from io import StringIO
import scipy.io
import os
import traceback
import pandas as pd

from PyQt6.QtWidgets import QDialog, QInputDialog

from modules.Popups import ColumnMapperDialog

'''
If multiple files to plot, add them to data folder and set Muti_files to True
'''

class extract_data:
    def __init__(self):
        self._folder_manual_mapping = None

    def read_file(self, folder, MF, GUI):
        self.GUI = GUI
        self._folder_manual_mapping = None  # Reset batch mapping on every new load

        # ---- Single File ----
        if not MF:
            records = self._parse_file(folder, file_idx=0, is_multi=False)
            if not records:
                return None, 0
            return records[0], 0

        # ---- Multiple Files ----
        extracted_data = []
        file_num = 0
        supported_exts = ('.txt', '.csv', '.mat', '.asc', '.xlsx', '.xls')

        # Collect and sort all supported files in the folder
        all_files = sorted([
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if not f.startswith('.') and f.lower().endswith(supported_exts)
        ])

        for filepath in all_files:
            records = self._parse_file(filepath, file_idx=file_num, is_multi=True)
            for rec in records:
                extracted_data.append(rec)
                file_num += 1

        return extracted_data, file_num

    def _parse_file(self, filepath: str, file_idx: int, is_multi: bool) -> list:
        """
        Unified parser for a single file.
        Always returns a list of records (usually 1, multiple for .mat series, or [] if skipped).
        """
        filename = os.path.basename(filepath)  # Fixes Windows backslash paths
        ext = os.path.splitext(filepath)[1].lower()

        if ext == '.mat':
            return self._parse_mat_file(filepath, file_idx, is_multi)

        Ts, Vs, Is = None, None, None
        freq, real_Z, imag_Z, abs_Z, phase = None, None, None, None, None
        NUM_SWEEPS = 1  # Safe default (fixes Autolab EIS UnboundLocalError)

        try:
            if ext == '.txt':
                Ts, Vs, Is, freq, real_Z, imag_Z, abs_Z, phase, NUM_SWEEPS = self._parse_txt_file(filepath, filename)

            elif ext == '.asc':
                Ts, Vs, Is, sweeps = extract.heka_data(filepath)
                NUM_SWEEPS = max(1, int(sweeps[-1]))
                print(f'\nPlotting HEKA .asc file: {filename} (Cycles: {NUM_SWEEPS})')

            elif ext == '.csv':
                cols = [str(c).strip().lower() for c in pd.read_csv(filepath, nrows=1).columns]
                # Only auto-load if it matches the 3-column SECCM signature (e.g., starts with 't')
                if len(cols) == 3 and cols[0] == 't/s':
                    Ts, Vs, Is = extract.seccm_data(filepath)
                    NUM_SWEEPS = 1
                    print(f'\nPlotting SECCM .csv file: {filename}')
                # Otherwise Ts stays None -> automatically opens ColumnMapperDialog!

            elif ext in ('.xlsx', '.xls'):
                # Always route Excel files to the manual ColumnMapperDialog
                pass

        except Exception:
            print(f"Auto-parse error on {filename}:")
            traceback.print_exc()
            Ts, freq = None, None

        # Package standard Voltamperometric data
        if Ts is not None:
            T, V, I = (
                np.array_split(Ts, NUM_SWEEPS),
                np.array_split(Vs, NUM_SWEEPS),
                np.array_split(Is, NUM_SWEEPS),
            )
            return [[T, V, I, NUM_SWEEPS, file_idx, 'Norm']]

        # Package standard EIS data
        if freq is not None:
            return [[
                np.array_split(freq, NUM_SWEEPS),
                np.array_split(real_Z, NUM_SWEEPS),
                np.array_split(imag_Z, NUM_SWEEPS),
                np.array_split(abs_Z, NUM_SWEEPS),
                np.array_split(phase, NUM_SWEEPS),
                NUM_SWEEPS, file_idx, 'EIS'
            ]]

        # Fallback: Nothing matched (or parsing failed) -> launch ColumnMapperDialog
        manual_record = self._fallback_column_mapper(filepath, file_idx, is_multi=is_multi)
        return [manual_record] if manual_record is not None else []

    def _parse_txt_file(self, filepath: str, filename: str):
        """Detects .txt potentiostat format using clean if/elif branching."""
        Ts = Vs = Is = None
        freq = real_Z = imag_Z = abs_Z = phase = None
        NUM_SWEEPS = 1

        get_col = list(pd.read_csv(filepath, sep='\t', nrows=1).columns)
        if len(get_col) == 1:
            get_col = list(pd.read_csv(filepath, sep=';', nrows=1).columns)

        col0 = get_col[0] if get_col else ""
        n_cols = len(get_col)

        # ---- Autolab ----
        if col0 == 'Index':
            freq, real_Z, imag_Z, abs_Z, phase = extract.autolab_data_PEIS(filepath, 'Raw')
            print(f'\nPlotting Autolab EIS .txt file: {filename}')

        elif col0 == "Z' (Ω)":
            freq, real_Z, imag_Z, abs_Z, phase = extract.autolab_data_PEIS(filepath, 'Fit')
            print(f'\nPlotting Autolab EIS fit .txt file: {filename}')

        elif col0 == "Potential applied (V)" and n_cols == 9:
            Ts, Vs, Is, sweeps = extract.autolab_data_norm(filepath)
            NUM_SWEEPS = max(1, int(sweeps[-1]))
            print(f'\nPlotting Autolab .txt file: {filename} (Cycles: {NUM_SWEEPS})')

        # ---- Biologic EIS ----
        elif col0 == 'freq/Hz':
            if n_cols == 6:
                freq, real_Z, imag_Z, abs_Z, phase = extract.bio_data_PEIS(filepath)
            elif n_cols == 7:
                freq, real_Z, imag_Z, abs_Z, phase, sweeps = extract.bio_data_PEIS_cycles(filepath)
                NUM_SWEEPS = max(1, int(sweeps[-1]))
            print(f'\nPlotting Biologic EIS .txt file: {filename}')

        # ---- Biologic Voltamperometric ----
        elif col0 == 'time/s' and n_cols == 3:
            Ts, Vs, Is = extract.bio_data_OVP(filepath)
            print(f'\nPlotting OCV .txt file: {filename}')

        elif col0 == 'time/s' and n_cols == 4 and 'cycle number' not in get_col:
            if get_col[2] == 'I delta/A':
                Ts, Vs, Is = extract.bio_data_DPV(filepath)
            else:
                Ts, Vs, Is = extract.bio_data_no_cycle(filepath)
            print(f'\nPlotting Biologic .txt file: {filename}')

        elif col0 == 'time/s' and n_cols in (4,5) and 'cycle number' in get_col:
            Ts, Vs, Is, sweeps = extract.bio_data_norm(filepath)
            NUM_SWEEPS = max(1, int(sweeps[-1]))
            print(f'\nPlotting Biologic .txt file: {filename} (Cycles: {NUM_SWEEPS})')

        elif col0 == 'time/s' and n_cols == 6:
            Ts, Vs, Is, sweeps = extract.bio_data_5norm(filepath)
            NUM_SWEEPS = max(1, int(sweeps[-1]))
            print(f'\nPlotting Biologic .txt file: {filename} (Cycles: {NUM_SWEEPS})')

        # ---- Header-Scan Formats (CHI & Other Potentiostat) ----
        else:
            with open(filepath, "r", encoding="latin1", errors="replace") as f:
                head_lines = [f.readline() for _ in range(50)]

            is_chi = any("Potential/V" in line and "Current/A" in line for line in head_lines)
            is_otherpot = any(
                line.startswith("Index,") and "Potential (V)" in line and "Current" in line
                for line in head_lines
            )

            if is_chi:
                Ts, Vs, Is, sweeps = extract.CHIPot_data_norm(filepath)
                NUM_SWEEPS = max(1, int(sweeps[-1]))
                print(f'\nPlotting CHI .txt file: {filename} (Cycles: {NUM_SWEEPS})')
            elif is_otherpot:
                Ts, Vs, Is, sweeps = extract.otherpot_data_norm(filepath)
                NUM_SWEEPS = max(1, int(sweeps[-1]))
                print(f'\nPlotting Other potentiostat .txt file: {filename} (Cycles: {NUM_SWEEPS})')

        return Ts, Vs, Is, freq, real_Z, imag_Z, abs_Z, phase, NUM_SWEEPS

    def _parse_mat_file(self, filepath: str, start_idx: int, is_multi: bool) -> list:
        """Replaces blocking console_input() with a non-freezing PyQt6 QInputDialog."""
        filename = os.path.basename(filepath)
        prompt = (
            f"File: {filename}\nEnter groups separated by spaces (e.g., 1 2 3) or 'all':"
            if is_multi
            else f"File: {filename}\nEnter a single series integer to plot:"
        )

        text, ok = QInputDialog.getText(self.GUI, "HEKA .mat Series Selection", prompt)
        if not ok or not text.strip():
            print(f"Skipped .mat file: {filename}")
            return []

        raw = text.strip().lower()
        if is_multi and raw == 'all':
            groups = extract.matlab_iv_data(filepath, 1, True)
            print(f'Extracting all groups of length {groups}')
            series_list = list(range(1, groups))
        else:
            try:
                series_list = [int(float(x)) for x in raw.split()]
            except ValueError:
                print(f'Invalid series input "{text}" for {filename}.')
                return []

            if not is_multi and len(series_list) > 1:
                print('Warning: multiple series detected... only plotting first.')
                series_list = [series_list[0]]

        records = []
        current_idx = start_idx
        for series_num in series_list:
            result = extract.matlab_iv_data(filepath, series_num, False)
            if result is None:
                continue
            Ts, Vs, Is, sweeps = result
            NUM_SWEEPS = max(1, int(sweeps))
            print(f'\nPlotting HEKA Series {series_num} from {filename} (Cycles: {NUM_SWEEPS})')
            T, V, I = (
                np.array_split(Ts, NUM_SWEEPS),
                np.array_split(Vs, NUM_SWEEPS),
                np.array_split(Is, NUM_SWEEPS),
            )
            records.append([T, V, I, NUM_SWEEPS, current_idx, 'Norm'])
            current_idx += 1

        return records

    def _fallback_column_mapper(self, filepath: str, file_idx: int, is_multi: bool = False):
        """Applies saved folder mapping if available; otherwise opens ColumnMapperDialog."""
        filename = os.path.basename(filepath)

        if is_multi and self._folder_manual_mapping is not None:
            try:
                record = ColumnMapperDialog.apply_mapping_config(
                    filepath, self._folder_manual_mapping, file_idx
                )
                print(f"Applied saved manual mapping to {filename}")
                return record
            except Exception as e:
                print(f"Saved mapping failed on {filename} ({e}). Reopening mapper...")

        print(f"Auto-detection failed for {filename}. Opening manual column mapper...")
        dlg = ColumnMapperDialog(filepath, parent=self.GUI, show_apply_all=is_multi)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                cfg = dlg.get_mapping_config()
                if is_multi and dlg.apply_all_chk.isChecked():
                    self._folder_manual_mapping = cfg
                return ColumnMapperDialog.apply_mapping_config(filepath, cfg, file_idx)
            except Exception as e:
                print(f"Error applying manual column mapping to {filename}: {e}")

        return None
    
class extract:
    # ---- Biologic
    def bio_data_OVP(file):
        df = pd.read_csv(file, names=('t', 'v'), skiprows=1, sep='\t' )
        
        t = np.array(df['t'])
        v = np.array(df['v'])
        i = [0 for _ in range(len(t))]
        
        return t, v, i
    
    def bio_data_PEIS(file):
        df = pd.read_csv(file, names=('freq', 'r(Z)', 'im(Z)', '|Z|', 'phase'), skiprows=1, sep='\t' )
        
        freq = np.array(df['freq'])
        real_Z = np.array(df['r(Z)'])
        imag_Z = np.array(df['im(Z)'])
        abs_Z = np.array(df['|Z|'])
        phase = np.array(df['phase'])
        
        return freq, real_Z, imag_Z, abs_Z, phase
    
    def bio_data_PEIS_cycles(file):
        df = pd.read_csv(file, names=('freq', 'r(Z)', 'im(Z)', '|Z|', 'phase', 'nc'), skiprows=1, sep='\t' )
        
        freq = np.array(df['freq'])
        real_Z = np.array(df['r(Z)'])
        imag_Z = np.array(df['im(Z)'])
        abs_Z = np.array(df['|Z|'])
        phase = np.array(df['phase'])
        sweeps = np.array(df['nc'])
        
        return freq, real_Z, imag_Z, abs_Z, phase, sweeps
    
    def bio_data_no_cycle(file):
        df = pd.read_csv(file, names=('t', 'v', 'i'), skiprows=1, sep='\t' )
        
        t = np.array(df['t'])
        v = np.array(df['v'])
        i = np.array(df['i'])*1e-3            # Conversion to amps. i.e. data in mA
        
        return t, v, i
    
    def bio_data_norm(file):
        df = pd.read_csv(file, names=('t', 'v', 'i', 'cycle number'), skiprows=1, sep='\t' )
        
        t = np.array(df['t'])
        v = np.array(df['v'])
        i = np.array(df['i'])*1e-3            # Conversion to amps. i.e. data in mA
        sweeps = np.array(df['cycle number'])
        
        return t, v, i, sweeps
    
    def bio_data_5norm(file):
        df = pd.read_csv(file, names=('t', 'v', 'i', 'cycle number', 'ns'), skiprows=1, sep='\t' )
        
        t = np.array(df['t'])
        v = np.array(df['v'])
        i = np.array(df['i'])*1e-3            # Conversion to amps. i.e. data in mA
        sweeps = np.array(df['cycle number'])
        
        return t, v, i, sweeps
    
    def bio_data_DPV(file):
        df = pd.read_csv(file, names=('t', 'v', 'i'), skiprows=1, sep='\t' )
        
        t = np.array(df['t'])
        v = np.array(df['v'])
        i = np.array(df['i'])*1e-6            # Conversion to amps. i.e. data in uA
        
        return t, v, i
    
    # ---- AutoLab
    def autolab_data_norm(file):
        df = pd.read_csv(file, names=('Potential applied', 't', 'i', 'v', 'cycle number', 'Index', 'Q+', 'Q-', 'current range'), skiprows=1, sep=';' )
        
        t = np.array(df['t'])
        v = np.array(df['v'])
        i = np.array(df['i'])
        sweeps = np.array(df['cycle number'])
        
        return t, v, i, sweeps
    
    def autolab_data_PEIS(file, type_):
        if type_ == 'Raw':
            df = pd.read_csv(file, names=('Index', 'freq', 'r(Z)', 'im(Z)', '|Z|', 'phase', 't'), skiprows=1, sep=';' )
            
        if type_ == 'Fit':
            df = pd.read_csv(file, names=('r(Z)', 'im(Z)', 'Error r(Z)', 'Error im(Z)', '|Z|', 'phase', 'freq', 'convergence', 'number of iterations', 'Chi-squared'), skiprows=1, sep=';' )
        
        freq = np.array(df['freq'])
        real_Z = np.array(df['r(Z)'])
        imag_Z = np.array(df['im(Z)'])
        abs_Z = np.array(df['|Z|'])
        phase = np.array(df['phase'])
        
        return freq, real_Z, imag_Z, abs_Z, phase
    
    # ---- Other
    def seccm_data(file):
        df = pd.read_csv(file, names=('t', 'v', 'i'), skiprows=1 )
        
        t = np.array(df['t'])
        v = np.array(df['v'])
        i = np.array(df['i'])
        
        return t, v, i
    
    def heka_data(file):
        '''
        Parse PATCHMASTER-output csv files.
        
        Use StringIO to parse through file (fastest method I've found)
        Convert only floats to np arrays
        '''
        
        def isFloat(x):
            try: 
                float(x)
                return True
            except: 
                return False
        
        sweeps = []
        s = StringIO()
        with open(file, 'r') as f:
            for line in f:
                if isFloat(line.split(',')[0]):
                    # Check for index number
                    s.write(line)
                if line.startswith('Sweep'):
                    # print(line)
                    # print(line.split(','))
                    sweep_text = line.split(',')
                    sweep_text = sweep_text[0].split('_')
                    # print(sweep_text)
                    sweeps.append(int(sweep_text[-1]))
        
        if s.getvalue() != '':
            s.seek(0)
            array = np.genfromtxt(s, delimiter=',')
            array = array.T
            _, t, i, _, v = array
        
        return t, v, i, sweeps
    
    def matlab_iv_data(file, plot, extract_groups):
        '''
        Extracts I-V type data from a PATHCMASTER-generated .mat file.
        Assumes Trace 1 in PATCHMASTER is I (Current)
        Assumes Trace 2 in PATCHMASTER is V (Voltage)
        
        Returns times, voltages, currents
        
        Exporting binary .mat files from PATCHMASTER is much, much faster
        than exporting as csv files    
        '''
        d = scipy.io.loadmat(file)
        # print(d)
        groups = []
        series = []
        sweeps = []
        traces = []
        
        for key in d.keys():
            if not key.startswith('Trace'):
                continue
            root , group, season, sweep, trace = key.split('_')
            groups.append(int(group))
            series.append(int(season))
            sweeps.append(int(sweep))
            traces.append(int(trace))
        
        groups = np.array(groups)
        series = np.array(series)
        sweeps = np.array(sweeps)
        traces = np.array(traces)
        
        groups = groups[np.where(traces == 1)]
        series = series[np.where(traces == 1)]
        sweeps = sweeps[np.where(traces == 1)]
        traces = traces[np.where(traces == 1)]
        
        if extract_groups == True:
            return len(series)
        
        if plot > len(groups):
            # print(len(groups))
            print(f'Warning: Cycle input out of bounds for data with length {len(groups)}')
            return None
        
        # print(series)
        data = dict()
        count = 0
        # print(groups, series, sweeps, traces)
        while count < len(groups):
            
            T = np.array([])
            V = np.array([])
            I = np.array([])
            
            trace = 1
            key = f'{root}_{groups[count]}_{series[count]}_{sweeps[count]}_{trace}'
            arr = d[key]           # [ [t1, v1], [t2, v2], ...]
            arr = arr.transpose()  # [ [t1, t2, ...], [v1, v2, ...] ]
            # print(arr)
            ts, vals = arr
            
            if trace == traces[0]:
                T = np.append(T, ts)
            if trace == 1:
                I = np.append(I, vals)
            
            trace = 2
            key = f'{root}_{groups[count]}_{series[count]}_{sweeps[count]}_{trace}'
            arr = d[key]           # [ [t1, v1], [t2, v2], ...]
            arr = arr.transpose()  # [ [t1, t2, ...], [v1, v2, ...] ]
            # print(arr)
            ts, vals = arr
            
            if trace == 2:
                V = np.append(V, vals)
            
            if series[count] in data:
                data[series[count]].append([T, V, I]) # [ [[T1],[V1],[I1]], [[T2],[V2],[I2]], ...]
            else:
                data[series[count]] = list([[T, V, I]])
            count += 1
        
        t = []
        v = []
        i = []
        
        # print(len(data[plot]))
        # print(len(data[plot][0]))
        for cycles in data[plot]:
            t.append(cycles[0]) # [[T1], [T2], [T3], ...]
            v.append(cycles[1]) # [[V1], [V2], [V3], ...]
            i.append(cycles[2]) # [[I1], [I2], [I3], ...]
        # print(len(t))
        
        '''From: https://stackoverflow.com/questions/952914/how-do-i-make-a-flat-list-out-of-a-list-of-lists
        Flaten list of lists if multiple cycles'''
        
        if len(t)>1:
            t = [[tss for ts in t for tss in ts]]   # [[T1, T2, T3, ...]]
            v = [[vss for vs in v for vss in vs]]   # [[V1, V2, V3, ...]]
            i = [[iss for i_s in i for iss in i_s]] # [[I1, I2, I3, ...]]
        # print(len(t))
        
        t_return = t[0]
        v_return = v[0]
        i_return = i[0]
        
        # Option to import partical data set
        START_AFTER = False
        if type(START_AFTER) == int:    
            variable = t_return    # Choose variable to cut
            t_return = t_return[variable >= START_AFTER]
            v_return = v_return[variable >= START_AFTER]
            i_return = i_return[variable >= START_AFTER]
            print('Partial data extracted (Start {variable} at {START_AFTER})')
        
        END_BEFORE = False
        if type(END_BEFORE) == int:
            variable = t_return    # Choose variable to cut
            t_return = t_return[variable <= END_BEFORE]
            v_return = v_return[variable <= END_BEFORE]
            i_return = i_return[variable <= END_BEFORE]
            print('Partial data extracted (End {variable} at {END_BEFORE})')
        
        return t_return, v_return, i_return, len(data[plot])
    
    def CHIPot_data_norm(file):
        with open(file, "r", encoding="latin1") as f:
            lines = f.readlines()

        scan_rate = float([line for line in lines if "Scan Rate" in line][0].split("=")[1])
        sample_interval = float([line for line in lines if "Sample Interval" in line][0].split("=")[1])

        skip = [n for n, line in enumerate(lines)
        if "Potential/V" in line and "Current/A" in line][0] + 1

        df = pd.read_csv(
            file,
            names=("v", "i"),
            skiprows=skip,
            sep=",",
            encoding="latin1"
        )
        df = df.dropna()

        v = np.array(df["v"])
        i = np.array(df["i"])   # CHI current is in A

        t = np.arange(len(v)) * sample_interval / scan_rate

        sweeps = np.ones(len(v)) # CHI file does not include cycle number column

        return t, v, i, sweeps  
    
    def otherpot_data_norm(file):
        """
        Parser for files like:
        Plot Name:,Voltammogram
        ,Trace Name:,Current vs Potential,
        Index,Current vs Potential Potential (V),Current (µA)
    
        Returns:
            t, v, i, sweeps
        where current is converted from µA to A.
        """
    
        # Read lines first to find the real data header
        with open(file, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()
    
        header_row = [
            n for n, line in enumerate(lines)
            if line.startswith("Index,")
            and "Potential (V)" in line
            and "Current" in line
        ][0]
    
        df = pd.read_csv(
            file,
            skiprows=header_row,
            sep=",",
            encoding="utf-8-sig"
        )
    
        df = df.dropna()
    
        index_col = df.columns[0]
        potential_col = [c for c in df.columns if "Potential (V)" in c][0]
        current_col = [c for c in df.columns if "Current" in c and c != potential_col][0]
    
        # No real time column in this file, so use index as pseudo-time
        t = np.array(df[index_col], dtype=float)
    
        # Potential is already in V
        v = np.array(df[potential_col], dtype=float)
    
        # Current is in µA, convert to A
        i = np.array(df[current_col], dtype=float) * 1e-6
    
        # File has no cycle-number column, so treat as one sweep/cycle
        sweeps = np.ones(len(v), dtype=int)
        print(t,v,i,sweeps)
    
        return t, v, i, sweeps
    
if __name__ == '__main__':
    class DummyGUI:
        """Minimal replacement for the real GUI object."""
        def console_input(self, prompt):
            print(prompt)
            return input()  # or return a default value for testing
    
    folder = r'Z:\Projects\Miguel\Raw data\2025\test\Biologic EIS test'
    folder = r'Z:\Projects\Ishaan\Raw Data\2026\7-9-26\DPV'
    Multi_files = True

    extractor = extract_data()
    dummy_gui = DummyGUI()

    out = extractor.read_file(folder, Multi_files, dummy_gui)
    print("\n--- Extracted Data ---")
    print(out)                        