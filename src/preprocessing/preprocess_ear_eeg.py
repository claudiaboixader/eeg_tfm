import numpy as np
from visualization.load_plot_data import edf_to_numpy, plot_eeg_edf


# Path to your files
xdf_file = r"C:\Users\Claudia Boixader\Desktop\eeg\data\sub-P001_ses-S001_task-Default_run-001_eeg.xdf"
edf_file = r"C:\Users\Claudia Boixader\Desktop\eeg\data\0206.edf"


def crop_window(eeg, fs, start_time, window_size):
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



if __name__ == '__main__':
    # read data from edf file
    eeg_1 = edf_to_numpy(edf_file=edf_file)

    # separate channels and accelerometer data and convert to numpy array
    channels = np.array(eeg_1[:4])
    accelerometer = np.array(eeg_1[4:])

    # crop a window to discard initial and ending noise and plot
    cropped, time = crop_window(eeg=channels, fs=250, start_time=60, window_size=300)
    plot_eeg_edf(eeg=cropped, fs=250, channel_index=0)