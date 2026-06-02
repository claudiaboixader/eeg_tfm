import os

import numpy as np
import pandas as pd
from scipy import signal
from src.experiment.config_exp import CONFIG
from config import CONFIG_PATHS
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, stft
from skimage.transform import resize
from collections import Counter
import matplotlib.pyplot as plt

class EEGDataset:
    def __init__(self, X, y, channel_names=None, fs=250, type="scalp"):
        self.X = X
        self.y = y
        self.channel_names = channel_names
        self.fs = fs
        self.type = type

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            "signal": self.X[idx],
            "label": self.y[idx]
        }
    
def filter_labels(X, y, labels_to_keep):
    labels_to_keep = np.array(labels_to_keep)
    mask = np.isin(y, labels_to_keep)

    X_filtered = X[mask]
    y_filtered = y[mask]

    return X_filtered, y_filtered
    

def filter_rest_by_duration(X, y, config_prep, sfreq):
    """
    Filters out 'rest' trials based on their duration (short vs long).
    Assumes X is a 3D array (trials, channels, timestamps) or a list of trials.
    """
    rest_id = CONFIG['markers']['rest']

    trial_lengths_sec = np.array([trial.shape[0] / sfreq for trial in X])
    # 2. Identify which trials are 'rest'
    is_rest = (y == rest_id)
    total_rest_trials = np.sum(is_rest)
    
    # 3. Create boolean masks for short (~2s) and long (~25s) rest trials
    # Using np.isclose handles potential floating-point precision issues
    is_short_rest = is_rest & np.isclose(trial_lengths_sec, 2.0, atol=0.5)
    is_long_rest = is_rest & np.isclose(trial_lengths_sec, 25.0, atol=1.0)
    
    num_short = np.sum(is_short_rest)
    num_long = np.sum(is_long_rest)
    
    # --- PRINT SUMMARY ---
    print("="*40)
    print(f"REST LABELS FILTERING SUMMARY:")
    print(f"Total 'rest' trials found: {total_rest_trials}")
    print(f"  -> Short (~2s) rest trials: {num_short}")
    print(f"  -> Long (~25s) rest trials: {num_long}")
    print("-"*40)

    # 4. Build a mask of what to REMOVE
    to_remove = np.zeros(len(y), dtype=bool)
    
    if not config_prep['rest_short']:
        to_remove = to_remove | is_short_rest  # Mark short rests for removal
        
    if not config_prep['rest_long']:
        to_remove = to_remove | is_long_rest   # Mark long rests for removal
        
    # 5. Invert the removal mask to get the KEEP mask
    keep_mask = ~to_remove
    
    X_filtered = X[keep_mask]   
    y_filtered = y[keep_mask]

    return X_filtered, y_filtered

def trim_signals(X, y, config_prep, sfreq):
    id_to_label_name = {v: k for k, v in CONFIG['markers'].items()}
    
    X_trimmed_list = []

    printed_labels = set()
    for i, (trial, label_id) in enumerate(zip(X, y)):
        label_name = id_to_label_name[label_id]
        
        # Pull configurations for this specific trial type
        discard_sec = config_prep['discarded_time'].get(label_name, 0)
        target_sec = config_prep['total_stim_time'].get(label_name, 0)
        
        # Calculate target duration after discarding the initial chunk
        #target_sec = total_sec - discard_sec
        
        # Convert seconds to sample indices
        start_sample = int(discard_sec * sfreq)
        total_samples_needed = int(target_sec * sfreq)
        
        samples_to_discard = int(trial.shape[0] - total_samples_needed)
        if trial.shape[0] > total_samples_needed:
            trimmed_trial = trial[samples_to_discard:]
            X_trimmed_list.append(trimmed_trial)
        else:
            print("Warning: Signal is too short to trim and target duration. Keeping original signal.")
            X_trimmed_list.append(trial)

        # Print a detailed rule breakdown for the first time we see each label
        if label_name not in printed_labels:
            print(f"Rule for '{label_name}': Discard {discard_sec}s ({start_sample} samples) | Keep next {target_sec}s ({total_samples_needed} samples)")
            print(f"  -> Example Trial {i} original shape: {trial.shape}")
            print(f"  -> Example Trial {i} trimmed shape:  {trimmed_trial.shape}")
            print(f"  -> Samples to discard: {samples_to_discard}")
            print("-" * 40)
            printed_labels.add(label_name)
            
    X_trimmed_arr = np.empty(len(X), dtype=object)   
    for idx, trimmed_trial in enumerate(X_trimmed_list):
        X_trimmed_arr[idx] = trimmed_trial
        
    # Convert back to a numpy object array to match your original structure
    return X_trimmed_arr

def print_label_distribution(y, name="Dataset"):
    counts = Counter(y)
    print(f"\n{name} label distribution:")
    for label, count in sorted(counts.items()):
        print(f"Label {label}: {count} samples")

def plot_label_distribution(y, title="Label distribution"):
    counts = Counter(y)
    
    labels = list(counts.keys())
    values = list(counts.values())

    plt.figure()
    plt.bar(labels, values)
    plt.title(title)
    plt.xlabel("Label")
    plt.ylabel("Number of samples")
    plt.xticks(labels)
    plt.show()

def butter_bandpass_filter(data, fs=250, lowcut=1, highcut=50, order=4, notch_freq=50.0, Q=30.0):
    """
    Aplica un filtre Butterworth de banda (zero-phase) i un filtre Notch 
    per eliminar la freqüència de la xarxa elèctrica.
    
    Ajusta 'axis=0' si les teves dades tenen la forma (samples, channels).
    """
    nyquist = fs / 2

    # 1. Configurar i aplicar el filtre Bandpass (SOS per estabilitat numèrica)
    print(f"Applying butterworth filter with lowcut={lowcut}Hz, highcut={highcut}Hz, order={order}")
    low = lowcut / nyquist
    high = highcut / nyquist
    sos = butter(order, [low, high], btype='band', output='sos')
    filtered_data = sosfiltfilt(sos, data, axis=0)

    # 2. Configurar i aplicar el filtre Notch (Xarxa elèctrica)
    # Nota: Si highcut és 50Hz, el notch a 50Hz netejarà la caiguda brusca a la vora
    if notch_freq < nyquist:
        print(f"Applying notch filter at {notch_freq}Hz with Q={Q}")
        b_notch, a_notch = iirnotch(notch_freq, Q, fs)
        filtered_data = filtfilt(b_notch, a_notch, filtered_data, axis=0)

    return filtered_data


def extract_channels(data, channel_names, selected_channels):
    cleaned = [ch.lower().replace('eeg:', '').replace('eeg-', '').strip() for ch in channel_names]
    selected = [ch.lower() for ch in selected_channels]

    idx = []
    for ch in selected:
        if ch in cleaned:
            idx.append(cleaned.index(ch))
        else:
            print(f"Warning: Channel '{ch}' not found!")

    if len(idx) == 0:
        raise ValueError("None of the selected channels were found!")
    
    return data[idx, :]

def sliding_window_segments(data, window_size, step):
    return np.array([
        data[start:start+window_size, :]
        for start in range(0, data.shape[0] - window_size + 1, step)
    ])

def stft_spectrogram(segment, fs=250, window_size=64, overlap=50):
    f, t, Zxx = stft(segment, fs=fs, window='hann', nperseg=window_size, noverlap=overlap)
    return f, t, np.abs(Zxx)

def extract_band_spectrogram(Sxx, f, band_low, band_high):
    idx = np.where((f >= band_low) & (f <= band_high))[0]
    return Sxx[:, idx] # or Sxx[idx, :] depending on how you want to slice it

def resize_spectrogram(spec, target_shape):
    return resize(spec, target_shape, mode='reflect', anti_aliasing=True)


def crop_window_scalp(eeg, ts, markers, start_time=0, window_size=None):
    start_idx = np.searchsorted(ts, start_time)
    end_idx = np.searchsorted(ts, start_time + window_size)
    if start_idx > end_idx:
        raise ValueError("Start time is after end time.")
    
    cropped = eeg[start_idx:end_idx, :]
    cropped_ts = ts[start_idx:end_idx]

    # check if tehre is missing timestamps/data in eeg (due to bad recording)
    if len(cropped) == 0 or len(cropped_ts) == 0:
        return np.array([]), np.array([]), np.array([])
   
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
    m1 = markers[0]
    mend = markers[-1]
    t1 = float(m1["time"])
    tend = float(mend["time"])
    print(f"window time: {t1:.2f}s to {tend:.2f}s, total duration: {tend-t1:.2f}s")
    if eeg_1 is not None:
        scalp_cropped, scalp_time, markers_shifted = crop_window_scalp(eeg=eeg_1, ts=eeg_1_ts, markers=markers, start_time=t1, window_size=tend-t1)
        if not scalp_cropped.any():
            print(scalp_cropped)
            raise ValueError("No enough data")
        #plot_eeg_scalp(eeg=scalp_cropped, timestamps=scalp_time, markers=markers_shifted, channel_index=0, save_path=f"output/plots/test_scalp_init_crop.png")
    
    # ear: keep window from experiment start (manual annotated time) and duration = (duration of experiment = same as scalp)
    #plot_eeg_ear(ear_eeg, 250, markers= None, channel_index=0, save_path=f"output/plots/test_ear_init_raw.png")
    if ear_eeg is not None:
        ear_cropped, ear_time = crop_window_ear(ear_eeg, fs=250, start_time=ear_init_ts, window_size=tend-t1)
        #plot_eeg_ear(ear_cropped, 250, markers= markers_shifted, channel_index=0, save_path=f"output/plots/test_ear_init_crop.png")
    
    return scalp_cropped, scalp_time, ear_cropped, ear_time, markers_shifted

def build_spectrogram(segment, fs, selected_channels):
    channel_imgs = []

    for ch in selected_channels:
        sig = segment[:, ch]

        f, t, Sxx = stft_spectrogram(sig, fs=fs, window_size=62, overlap=50)

        mu = extract_band_spectrogram(Sxx, f, 8, 14)
        mu = resize_spectrogram(mu, (20, 32))

        beta = extract_band_spectrogram(Sxx, f, 16, 30)
        beta = resize_spectrogram(beta, (20, 32))

        combined = np.vstack([mu, beta])
        channel_imgs.append(combined)

    img = np.vstack(channel_imgs)
    img = np.repeat(img[:, :, np.newaxis], 3, axis=-1)
    img = (img - np.mean(img)) / (np.std(img) + 1e-6)

    return img

def create_spectogram_dataset(
    ear_eeg=None,
    scalp=None,
    scalp_ts=None,
    markers=None,
    presegmented_scalp=None,
    presegmented_ear=None,
    fs=250,
    participant_id=None,
    channel_names_scalp=None,
    channel_names_ear=None,
    type_series=None,
    filtered=False
):

    print("Creating spectrogram dataset...")

    X_scalp, y_scalp = [], []
    X_ear, y_ear = [], []

    # =========================
    # MODE 1: raw signals
    # =========================
    if presegmented_scalp is None and scalp is not None:
        print("Mode: raw scalp signal")

        for i in range(len(markers) - 1):
            m0, m1 = markers[i], markers[i + 1]

            t0, t1 = float(m0["time"]), float(m1["time"])
            label = int(m0["label"])

            if t1 <= t0:
                continue

            scalp_seg, _, markers_sh = crop_window_scalp(
                eeg=scalp,
                ts=scalp_ts,
                markers=markers,
                start_time=t0,
                window_size=t1 - t0
            )
            if not scalp_seg.any():
                print(f"Skipping segment {i+1}, no enough data in segment")  
                continue

            if label != CONFIG['markers']['start_finish']:
                segments = sliding_window_segments(
                    scalp_seg, int(2 * fs), int(0.1 * fs)
                )

                for segment in segments:
                    img = build_spectrogram(segment, fs, [0,1,2,3,4,5,6,7])
                    X_scalp.append(img)
                    y_scalp.append(label)

    # =========================
    # MODE 2: presegmented scalp
    # =========================
    elif presegmented_scalp is not None:
        print("Mode: presegmented scalp dataset")
        X = presegmented_scalp[0]
        y = presegmented_scalp[1]
        for i, label in enumerate(y):
            segment = X[i]
            if label == CONFIG['markers']['start_finish']:
                continue

            img = build_spectrogram(segment, fs, [0,1,2,3,4,5,6,7])
            X_scalp.append(img)
            y_scalp.append(label)

    # =========================
    # EAR (same logic)
    # =========================
    if presegmented_ear is None and ear_eeg is not None:
        print("Mode: raw ear signal")

        for i in range(len(markers) - 1):
            m0, m1 = markers[i], markers[i + 1]

            t0, t1 = float(m0["time"]), float(m1["time"])
            label = int(m0["label"])

            if t1 <= t0:
                continue

            ear_seg, _ = crop_window_ear(
                eeg=ear_eeg,
                fs=fs,
                start_time=t0,
                window_size=t1 - t0
            )

            if label != CONFIG['markers']['start_finish']:
                segments = sliding_window_segments(
                    ear_seg, int(2 * fs), int(0.1 * fs)
                )

                for segment in segments:
                    img = build_spectrogram(segment, fs, [0,1,2,3])
                    X_ear.append(img)
                    y_ear.append(label)

    elif presegmented_ear is not None:
        print("Mode: presegmented ear dataset")
        X = presegmented_ear[0]
        y = presegmented_ear[1]
        for i, label in enumerate(y):
            segment = X[i]
            if label == CONFIG['markers']['start_finish']:
                continue

            img = build_spectrogram(segment, fs, [0,1,2,3])
            X_ear.append(img)
            y_ear.append(label)

    # =========================
    # SAVE
    # =========================

    if participant_id is None:
        return X_scalp, y_scalp, X_ear, y_ear
    
    folder_subject = participant_id.split("_")[0]
    save_dir = CONFIG_PATHS['preprocessing'] + folder_subject
    os.makedirs(save_dir, exist_ok=True)

    # save scalp
    if len(X_scalp) > 0:
        scalp_dataset = EEGDataset(
            X_scalp,
            y_scalp,
            channel_names=channel_names_scalp[:8],
            fs=fs,
            type="scalp"
        )

        filename = (
            f"{save_dir}/filt_spectogram_{participant_id}_{type_series}.npz"
            if filtered
            else f"{save_dir}/spectogram_{participant_id}_{type_series}.npz"
        )

        np.savez(
            filename,
            X=np.array(scalp_dataset.X, dtype=object),
            y=np.array(scalp_dataset.y),
            channel_names=np.array(scalp_dataset.channel_names, dtype=object),
            fs=scalp_dataset.fs,
            type=scalp_dataset.type
        )
        print(f"Scalp spectrogram dataset saved at: {filename}")

    # save ear
    if len(X_ear) > 0:
        ear_dataset = EEGDataset(
            X_ear,
            y_ear,
            channel_names=channel_names_ear[:4],
            fs=fs,
            type="ear"
        )

        filename = (
            f"{save_dir}/filt_spectogram_{participant_id}_ear.npz"
            if filtered
            else f"{save_dir}/spectogram_{participant_id}_ear.npz"
        )

        np.savez(
            filename,
            X=np.array(ear_dataset.X, dtype=object),
            y=np.array(ear_dataset.y),
            channel_names=np.array(ear_dataset.channel_names, dtype=object),
            fs=ear_dataset.fs,
            type=ear_dataset.type
        )
        print(f"Ear spectrogram dataset saved at: {filename}")

def create_spectogram_dataset_1(ear_eeg, scalp, scalp_ts, markers, type_series, participant_id, channel_names_scalp, channel_names_ear, filtered=False):
    print("Creating dataset...")
    X_scalp, y_scalp = [], []
    X_ear, y_ear = [], []
    fs = 250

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
        
        trial_window_sec = 4
        sliding_window_sec = 2
        sliding_step_sec = 0.1
        trial_window_samples = int(trial_window_sec * fs)
        sliding_window_samples = int(sliding_window_sec * fs)
        sliding_step_samples = int(sliding_step_sec * fs)
        stft_window = 62
        stft_overlap = 50
        # SCALP SEGMENT
        if scalp is not None:
            print(f"Processing segment {i+1} with label {label}")
            scalp_seg, _, markers_sh = crop_window_scalp(
                eeg=scalp,
                ts=scalp_ts,
                markers=markers,
                start_time=t0,
                window_size=t1-t0
            )
            if not scalp_seg.any():
                print(f"Skipping segment {i+1}, no enough data in segment")  
                continue
            if label != CONFIG['markers']['start_finish']: # skip start condition
                segments = sliding_window_segments(scalp_seg, sliding_window_samples, sliding_step_samples)
                selected_channels=[0, 1, 2, 3, 4, 5, 6, 7]
                for segment in segments:
                    channel_imgs = []

                    for ch in range(len(selected_channels)):
                        sig = segment[:, ch]
                        f, t, Sxx = stft_spectrogram(sig, fs=fs, window_size=stft_window, overlap=stft_overlap)

                        mu_spec = extract_band_spectrogram(Sxx, f, 8, 14)
                        mu_resized = resize_spectrogram(mu_spec, (20, 32))

                        beta_spec = extract_band_spectrogram(Sxx, f, 16, 30)
                        beta_resized = resize_spectrogram(beta_spec, (20, 32))

                        combined_spec = np.vstack([mu_resized, beta_resized])  # (40, 32)
                        channel_imgs.append(combined_spec)

                    img = np.vstack(channel_imgs)             # (120, 32)
                    img = np.repeat(img[:, :, np.newaxis], 3, axis=-1)  # (120, 32, 3)

                    img = (img - np.mean(img)) / (np.std(img) + 1e-6)  # Normalize

                    X_scalp.append(img)
                    y_scalp.append(label)
                #plot_eeg_scalp(scalp_seg, scalp_ts, markers=markers_sh, channel_index=0, save_path=f"output/plots/scalp/{participant_id}_{type_series}_segment_{i+1}.png")

        # EAR SEGMENT
        if ear_eeg is not None:
            print(f"Processing segment {i+1} with label {label} from {t0:.2f}s to {t1:.2f}s")
            ear_seg, _ = crop_window_ear(
                eeg=ear_eeg,
                fs=fs,
                start_time=t0,
                window_size=t1-t0
            )
            if label != CONFIG['markers']['start_finish']: # skip start condition
                segments = sliding_window_segments(ear_seg, sliding_window_samples, sliding_step_samples)
                selected_channels=[0, 1, 2, 3]
                for segment in segments:
                    channel_imgs = []

                    for ch in range(len(selected_channels)):
                        sig = segment[:, ch]
                        f, t, Sxx = stft_spectrogram(sig, fs=fs, window_size=stft_window, overlap=stft_overlap)

                        mu_spec = extract_band_spectrogram(Sxx, f, 8, 14)
                        mu_resized = resize_spectrogram(mu_spec, (20, 32))

                        beta_spec = extract_band_spectrogram(Sxx, f, 16, 30)
                        beta_resized = resize_spectrogram(beta_spec, (20, 32))

                        combined_spec = np.vstack([mu_resized, beta_resized])  # (40, 32)
                        channel_imgs.append(combined_spec)

                    img = np.vstack(channel_imgs)             # (120, 32)
                    img = np.repeat(img[:, :, np.newaxis], 3, axis=-1)  # (120, 32, 3)

                    img = (img - np.mean(img)) / (np.std(img) + 1e-6)  # Normalize

                    X_ear.append(img)
                    y_ear.append(label)
                #plot_eeg_ear(ear_seg, 250, markers=markers_sh, channel_index=0, save_path=f"output/plots/ear/{participant_id}_segment_{i+1}.png")


    print("Final dataset:")
    print("X_scalp samples:", len(X_scalp))
    print("y shape:", len(y_scalp))
    print("X_ear samples:", len(X_ear))
    print("y_ear shape:", len(y_ear))
        
    print_label_distribution(y_scalp, "Scalp dataset")
    print_label_distribution(y_ear, "Ear dataset")

    #plot_label_distribution(y_scalp, "Scalp label distribution")
    #plot_label_distribution(y_ear, "Ear label distribution")

    # Save to disk. use dtype=oject because samples have different sizes
    ear_dataset = None
    scalp_dataset = None

    folder_subject = participant_id.split("_")[0]
    save_dir = CONFIG_PATHS['preprocessing'] + folder_subject
    os.makedirs(save_dir, exist_ok=True)

    if scalp is not None:
        scalp_dataset = EEGDataset(
            X_scalp,
            y_scalp,
            channel_names=channel_names_scalp[:8],
            fs=fs,
            type="scalp"
        )
        if filtered:
            save_file_name = f"{save_dir}/filt_spectogram_{participant_id}_{type_series}.npz"
        else:
            save_file_name = f"{save_dir}/spectogram_{participant_id}_{type_series}.npz"
        np.savez(
            save_file_name,
            X=np.array(scalp_dataset.X, dtype=object),
            y=np.array(scalp_dataset.y),
            channel_names=np.array(scalp_dataset.channel_names, dtype=object),
            fs=scalp_dataset.fs
        )

    if ear_eeg is not None:
        ear_dataset = EEGDataset(
            X_ear,
            y_ear,
            channel_names=channel_names_ear[:4],
            fs=fs,
            type="ear"
        )
        if filtered:
            save_file_name = f"{save_dir}/filt_spectogram_{participant_id}_ear.npz"
        else:
            save_file_name = f"{save_dir}/spectogram_{participant_id}_ear.npz"
        np.savez(
            save_file_name,
            X=np.array(ear_dataset.X, dtype=object),
            y=np.array(ear_dataset.y),
            channel_names=np.array(ear_dataset.channel_names, dtype=object),
            fs=ear_dataset.fs
        )

def create_dataset(ear_eeg, scalp, scalp_ts, markers, type_series, participant_id, channel_names_scalp, channel_names_ear, filtered=False, fs_ear=250, fs_scalp=250):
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
            if not scalp_seg.any():
                print(f"Skipping segment {i+1}, label {label}, no enough data in segment")  
                continue
            X_scalp.append(scalp_seg)
            y_scalp.append(label)
            #plot_eeg_scalp(scalp_seg, scalp_ts, markers=markers_sh, channel_index=0, save_path=f"output/plots/scalp/{participant_id}_{type_series}_segment_{i+1}.png")

        # EAR SEGMENT
        if ear_eeg is not None:
            ear_seg, _ = crop_window_ear(
                eeg=ear_eeg,
                fs=fs_ear,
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

    print_label_distribution(y_scalp, "Scalp dataset")
    print_label_distribution(y_ear, "Ear dataset")

    ear_dataset = None
    scalp_dataset = None

    folder_subject = participant_id.split("_")[0]
    save_dir = CONFIG_PATHS['preprocessing'] + folder_subject
    os.makedirs(save_dir, exist_ok=True)

    if scalp is not None:
        scalp_dataset = EEGDataset(
            X_scalp,
            y_scalp,
            channel_names=channel_names_scalp[:8],
            fs=fs_scalp,
            type="scalp"
        )
        if filtered:
            save_file_name = f"{save_dir}/filt_{participant_id}_{type_series}.npz"
        else:
            save_file_name = f"{save_dir}/{participant_id}_{type_series}.npz"
        np.savez(
            save_file_name,
            X=np.array(scalp_dataset.X, dtype=object),
            y=np.array(scalp_dataset.y),
            channel_names=np.array(scalp_dataset.channel_names, dtype=object),
            fs=scalp_dataset.fs,
            type=scalp_dataset.type
        )
        print(f"Scalp spectrogram dataset saved at: {save_file_name}")

    if ear_eeg is not None:
        ear_dataset = EEGDataset(
            X_ear,
            y_ear,
            channel_names=channel_names_ear[:4],
            fs=fs_ear,
            type="ear"
        )
        if filtered:
            save_file_name = f"{save_dir}/filt_{participant_id}_ear.npz"
        else:
            save_file_name = f"{save_dir}/{participant_id}_ear.npz"
        np.savez(
            save_file_name,
            X=np.array(ear_dataset.X, dtype=object),
            y=np.array(ear_dataset.y),
            channel_names=np.array(ear_dataset.channel_names, dtype=object),
            fs=ear_dataset.fs,
            type=ear_dataset.type
        )
        print(f"Ear spectrogram dataset saved at: {save_file_name}")

def convert_markers(csv_path, start_value=0.0):
    df = pd.read_csv(csv_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    t0 = df["timestamp"].iloc[0]
    df["time"] = (df["timestamp"] - t0).dt.total_seconds()

    df["time"] += start_value
    # Shift time

    markers = [
        {
            "time": float(t),
            "label": int(m)
        }
        for t, m in zip(df["time"], df["marker"])
    ]

    return markers