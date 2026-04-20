import numpy as np
import pandas as pd
from src.visualization.load_plot_data import plot_eeg_ear, plot_eeg_scalp
from scipy.signal import butter, sosfiltfilt, lfilter

def crop_window_scalp(eeg, ts, markers, start_time=0, window_size=None):
    start_idx = np.searchsorted(ts, start_time)
    end_idx = np.searchsorted(ts, start_time + window_size)
    
    if start_idx > end_idx:
        raise ValueError("Start time is after end time.")
    
    cropped = eeg[start_idx:end_idx, :]
    cropped_ts = ts[start_idx:end_idx]

    # Shift everything to start at 0
    t0 = cropped_ts[0]
    ts_end = cropped_ts[-1]
    time = cropped_ts - t0

    # Filter markers inside window and shift them
    # add tolerance to avoid discarding init and alst marker
    tol = 1
    markers_cropped = [
        m for m in markers
        if (t0 - tol) <= m['time'] <= (ts_end + tol) # use ts_start and ts_end because time in markers is ts
    ]

    markers_shifted = [
        {'time': m['time'] - t0, 'label': m['label']}
        for m in markers_cropped
    ]

    return cropped, time, markers_shifted

def crop_window_ear(eeg, fs, start_time, window_size):
    start_sample = int(start_time * fs)
    end_sample = int((start_time + window_size) * fs)

    # Safety check
    if end_sample > int(eeg.shape[0] * fs):
        raise ValueError("Window exceeds signal length.")

    cropped = eeg[start_sample:end_sample, :]
    time = np.arange(cropped.shape[0]) / fs

    return cropped, time

def load_labels(file_path):
    df = pd.read_csv(file_path)
    return df["marker"].tolist()

def align_ear_scalp(ear_eeg, eeg_1, eeg_1_ts, markers, ear_init_ts):
    """ To align data we will crop the eeg data"""
    print("Aligning ear and scalp data...")
    scalp_cropped, scalp_time, ear_cropped, ear_time, markers_shifted = None, None, None, None, None
    # scalp: keep window starting at marker 1 to last marker (= with duration = tend-t1)
    # scalp markers data --> 1. start exp 2. open eyes 3..... tend. last marker (more bad data might come after)
    m1 = markers[1]
    mend = markers[-1]
    t1 = float(m1["time"])
    tend = float(mend["time"])
    print(f"window time: {t1:.2f}s to {tend:.2f}s, total duration: {tend-t1:.2f}s")
    if eeg_1 is not None:
        scalp_cropped, scalp_time, markers_shifted = crop_window_scalp(eeg=eeg_1, ts=eeg_1_ts, markers=markers, start_time=t1, window_size=tend-t1)
        #plot_eeg_scalp(eeg=scalp_cropped, timestamps=scalp_time, markers=markers_shifted, channel_index=0, save_path=f"output/plots/test_scalp_init_crop.png")
    
    # ear: keep window from experiment start (manual annotated time) and duration = (duration of experiment = same as scalp)
    #plot_eeg_ear(ear_eeg, 250, markers= None, channel_index=0, save_path=f"output/plots/test_ear_init_raw.png")
    if ear_eeg is not None:
        ear_cropped, ear_time = crop_window_ear(ear_eeg, fs=250, start_time=ear_init_ts, window_size=tend-t1)
        #plot_eeg_ear(ear_cropped, 250, markers= markers_shifted, channel_index=0, save_path=f"output/plots/test_ear_init_crop.png")
    
    return scalp_cropped, scalp_time, ear_cropped, ear_time, markers_shifted

def create_dataset(ear_eeg, scalp, scalp_ts, markers, type_series, participant_id):
    print("Creating dataset...")
    X_scalp, y_scalp = [], []
    X_ear, y_ear = [], []

    # Loop over markers
    for i in range(len(markers) - 1):
        m0 = markers[i]
        m1 = markers[i + 1]

        t0 = float(m0["time"])
        t1 = float(m1["time"])
        label = int(m0["label"])
        # skip invalid segments
        if t1 <= t0:
            print(f"Skipping segment {i+1} due to non-positive duration.")  
            continue
        

        # SCALP SEGMENT
        if scalp is not None:
            scalp_seg, _, markers_sh = crop_window_scalp(
                eeg=scalp,
                ts=scalp_ts,
                markers=markers,
                start_time=t0,
                window_size=t1-t0
            )
            X_scalp.append(scalp_seg)
            y_scalp.append(label)
            #plot_eeg_scalp(scalp_seg, scalp_ts, markers=markers_sh, channel_index=0, save_path=f"output/plots/scalp/{participant_id}_{type_series}_segment_{i+1}.png")

        # EAR SEGMENT
        if ear_eeg is not None:
            ear_seg, _ = crop_window_ear(
                eeg=ear_eeg,
                fs=250,
                start_time=t0,
                window_size=t1-t0
            )
            X_ear.append(ear_seg)
            y_ear.append(label)
            #plot_eeg_ear(ear_seg, 250, markers=markers_sh, channel_index=0, save_path=f"output/plots/ear/{participant_id}_segment_{i+1}.png")


    print("Final dataset:")
    print("X_scalp samples:", len(X_scalp))
    print("y shape:", len(y_scalp))
    print("X_ear samples:", len(X_ear))
    print("y_ear shape:", len(y_ear))

    # Save to disk. use dtype=oject because samples have different sizes
    if scalp is not None:
        X_scalp = np.array(X_scalp, dtype=object)
        y_scalp = np.array(y_scalp)
        np.savez(f"data/dataset/{participant_id}_{type_series}.npz", X_scalp=X_scalp, y_scalp=y_scalp)
    
    if ear_eeg is not None:
        X_ear = np.array(X_ear, dtype=object)
        y_ear = np.array(y_ear)     
        np.savez(f"data/dataset/{participant_id}_ear.npz", X_ear=X_ear, y_ear=y_ear)

def butter_bandpass_filter(data, fs=250, lowcut=1, highcut=50, order=6):
    nyquist = fs / 2

    low = lowcut / nyquist
    high = highcut / nyquist

    sos = butter(order, [low, high], btype='band', output='sos')

    return sosfiltfilt(sos, data, axis=0)