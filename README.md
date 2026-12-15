# Plot-echem2
Python GUI 2.0 for plotting electrochemistry files for the Sepunaru lab.

# Installation

Clone the repo from GitHub using Git or download the ZIP file.
```
  git clone https://github.com/MiguelO-UCSB/Plot-echem2

```
# Usage/Examples
Open main.py in your favorite Python environment (Example: Spyder) or run it with Anaconda Command Prompt.

Run the program in the environment.
![App Screenshot](https://github.com/MiguelO-UCSB/Plot-echem2/blob/main/assets/GUI_example.png?raw=true)

# Supported files ('.txt', '.csv', '.mat', '.asc', '.xlsx', '.xls')

Hard-coded file support:

Biologic .txt

      Tab separated
      (time/s Ewe/V <I>/mA cycle number) or (time/s Ewe/V <I>/mA cycle number ns) or (time/s Ewe/V <I>/mA)
      (time/s Ewe/V)
      (freq/Hz Re(Z)/Ohm -Im(Z)/Ohm |Z|/Ohm Phase(Z)/deg cycle number) or (freq/Hz Re(Z)/Ohm -Im(Z)/Ohm |Z|/Ohm Phase(Z)/deg)
   
SECCM .csv

      Comma separated
      (t/s, E/V, I/A)
   
Autolab .txt

      Semicolon separated
      (Potential applied (V);Time (s);WE(1).Current (A);WE(1).Potential (V);Scan;Index;Q+;Q-;Current range)
      (Index;Frequency (Hz);Z' (Ω);-Z'' (Ω);Z (Ω);-Phase (°);Time (s))
      (Z' (Ω);-Z'' (Ω);Error Z' (%);Error Z'' (%);Z (Ω);-Phase (°);Frequency (Hz);Convergence;Number of iterations;χ²)
   
HEKA .asc and .mat

      Comma separated
      ("Index", "Time[s]", "Imon-1[A]", "Time[s]", "Vmon-1[V]")

CHI .txt

      Comma separated
      (Potential/V, Current/A)
