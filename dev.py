from matplotlib import pyplot as plt

from src.visualization.load_plot_data import edf_to_numpy, plot_multichannel_scalp, plot_fft, xdf_to_numpy
import numpy as np

# ---- Load data ----
participant_id = "sub01_t1_test"
xdf_file = f"data/raw/scalp/{participant_id}.xdf"

eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers = xdf_to_numpy(xdf_file)

# ---- TEST EEG PLOT ----
plt.imshow(eeg_3.T, aspect='auto', origin='lower')
plt.show()