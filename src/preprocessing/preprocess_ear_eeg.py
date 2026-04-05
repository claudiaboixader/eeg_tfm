import numpy as np
from src.visualization.load_plot_data import edf_to_numpy, plot_eeg_ear


# Path to your files
xdf_file = r"C:\Users\Claudia Boixader\Desktop\eeg\data\raw\scalp\sub01_t1_test.xdf"
edf_file = r"C:\Users\Claudia Boixader\Desktop\eeg\data\raw\ear\sub01_t1_test.edf"


def crop_window(eeg, fs, start_time, window_size):
    start_sample = int(start_time * fs)
    end_sample = int((start_time + window_size) * fs)

    # Safety check
    if end_sample > int(eeg.shape[0] * fs):
        raise ValueError("Window exceeds signal length.")

    cropped = eeg[start_sample:end_sample, :]

    time = np.arange(cropped.shape[0]) / fs

    return cropped, time



if __name__ == '__main__':
    # read data from edf file
    eeg, acc = edf_to_numpy(edf_file=edf_file)
    fs = 250
    # crop a window to discard initial and ending noise and plot
    cropped, time = crop_window(eeg=eeg, fs=250, start_time=6, window_size=300)
    plot_eeg_ear(eeg=cropped, fs=250, channel_index=0)
