import numpy as np
from visualization.load_plot_data import xdf_to_numpy, plot_eeg_with_markers_xdf

def crop_window_scalp(eeg, ts, markers, start_time=0, window_size=None):
    fs = 1 / np.mean(np.diff(ts))

    start_sample = int(start_time * fs)
    end_sample = int((start_time + window_size) * fs)

    if end_sample > int(eeg.shape[0] * fs):
        raise ValueError("Window exceeds signal length.")

    cropped = eeg[start_sample:end_sample, :]
    cropped_ts = ts[start_sample:end_sample]

    # Shift everything to start at 0
    t0 = cropped_ts[0]
    ts_end = cropped_ts[-1]
    time = cropped_ts - t0

    # Filter markers inside window and shift them
    markers_cropped = [
        m for m in markers
        if t0 <= m['time'] <= ts_end # use ts_start and ts_end because time in markers is ts
    ]

    markers_shifted = [
        {'time': m['time'] - t0, 'label': m['label']}
        for m in markers_cropped
    ]

    return cropped, time, markers_shifted

def crop_window_ear(eeg, fs, start_time, window_size):
    """
    eeg: numpy array (channels, samples)
    fs: sampling frequency (Hz)
    start_time: start time in seconds
    window_size: window length in seconds
    
    Returns:
        cropped_eeg (channels, window_samples)
        time_vector (window_samples,)
    """

    start_sample = int(start_time * fs)
    end_sample = int((start_time + window_size) * fs)

    # Safety check
    if end_sample > int(eeg.shape[1] * fs):
        raise ValueError("Window exceeds signal length.")

    cropped = eeg[:, start_sample:end_sample]

    time = np.arange(cropped.shape[1]) / fs

    return cropped, time