import os

import numpy as np
import pandas as pd
from scipy import signal
from src.experiment.config_exp import CONFIG
from config import CONFIG_PATHS
from scipy.signal import butter, sosfiltfilt, iirnotch, lfilter, filtfilt, stft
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
    
import numpy as np

def summarize_labels(y):
    """
    Prints a summary of the total counts for each label type in the dataset.
    
    Parameters:
    -----------
    y : np.ndarray
        The array of labels/markers for each trial.
    stage_name : str
        A descriptive string to show in the header (e.g., "BEFORE FILTERING").
    """
    # Create an inverse mapping from ID to label name
    id_to_label_name = {v: k for k, v in CONFIG['markers'].items()}
    
    # Count unique values in y
    unique_labels, counts = np.unique(y, return_counts=True)
    total_trials = len(y)
    
    print("=" * 50)
    print(f"LABEL SUMMARY:")
    print("-" * 50)
    print(f"{'Label Name (ID)':<30} | {'Count':<10} | {'Percentage':<10}")
    print("-" * 50)
    
    for label_id, count in zip(unique_labels, counts):
        # Fallback to 'Unknown' if a marker ID in the data isn't in CONFIG
        label_name = id_to_label_name.get(label_id, f"Unknown ID")
        label_str = f"{label_name} ({label_id})"
        
        percentage = (count / total_trials) * 100
        print(f"{label_str:<30} | {count:<10} | {percentage:>6.1f}%")
        
    print("-" * 50)
    print(f"{'TOTAL TRIALS':<30} | {total_trials:<10} | 100.0%")
    print("=" * 50)

def filter_by_block(X, y, block_to_exclude=None):
    if block_to_exclude not in [1, 2, 3, 4]:
        print(f"No valid block excluded (block_to_exclude={block_to_exclude}). Returning full dataset.")
        return X, y

    eo_id = CONFIG['markers']['eyes_open']
    ec_id = CONFIG['markers']['eyes_close']

    target_pattern = [eo_id, ec_id, eo_id, ec_id, eo_id]
    pattern_length = len(target_pattern)

    block_ids = np.zeros(len(y), dtype=int)
    current_block = 0  # Starts at 0, bumps to 1 when the first sequence is spotted
    
    i = 0
    while i < len(y):
        # Check if there are enough trials left to match the pattern length
        if i <= len(y) - pattern_length:
            # Extract the next 5 markers to compare
            current_slice = list(y[i:i+pattern_length])
            
            if current_slice == target_pattern:
                current_block += 1
                print(f"Detected start of Block {current_block} at trial index {i}")
                
                # Label all 5 baseline trials as part of this new block
                block_ids[i:i+pattern_length] = current_block
                
                # Skip the iterator past this entire baseline sequence
                i += pattern_length
                continue
        
        # Assign subsequent trials (MI, short rests, etc.) to the active block
        if current_block > 0:
            block_ids[i] = current_block
        else:
            # In case there are any artifacts or setup trials before Block 1
            block_ids[i] = 0 
            
        i += 1

    total_blocks_found = np.max(block_ids)
    
    # --- PRINT SUMMARY ---
    print("="*40)
    print(f"SEQUENCE-BASED BLOCK FILTERING SUMMARY:")
    print(f"Total blocks detected: {total_blocks_found}")
    
    # 3. Create the keep mask
    keep_mask = (block_ids != block_to_exclude)
    
    num_excluded = np.sum(~keep_mask)
    print(f"Excluding Block {block_to_exclude}: Dropping {num_excluded} trials.")
    print(f"Remaining trials: {np.sum(keep_mask)} out of {len(y)}")
    print("-"*40)
    
    # 4. Filter data structures safely
    if isinstance(X, np.ndarray):
        X_filtered = X[keep_mask]
    else:
        X_filtered = [X[idx] for idx in range(len(X)) if keep_mask[idx]]
        
    y_filtered = y[keep_mask]
    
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
    # max freq component
    nyquist = fs / 2

    # 1. Configurar i aplicar el filtre Bandpass (SOS per estabilitat numèrica)
    print(f"Applying butterworth filter with lowcut={lowcut}Hz, highcut={highcut}Hz, order={order}")
    low = lowcut / nyquist
    high = highcut / nyquist

    # 2. Configurar i aplicar el filtre Notch (Xarxa elèctrica)
    # Nota: Si highcut és 50Hz, el notch a 50Hz netejarà la caiguda brusca a la vora
    if notch_freq < nyquist:
        print(f"Applying notch filter at {notch_freq}Hz with Q={Q}")
        b_notch, a_notch = iirnotch(notch_freq, Q, fs)
        filtered_data = filtfilt(b_notch, a_notch, data, axis=0)
        print(f"Applying notch filter at {notch_freq*2}Hz with Q={Q/2}")
        b_notch, a_notch = iirnotch(notch_freq*2, Q*2, fs)
        filtered_data = filtfilt(b_notch, a_notch, filtered_data, axis=0)
    
    sos = butter(order, [low, high], btype='band', output='sos')
    filtered_data = sosfiltfilt(sos, filtered_data, axis=0)
    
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

def check_amplitude(X, y, threshold_uv, channels_to_check):
    """ Discard samples that exceed +-100uV"""
    to_remove = []
    
    print("=" * 40)
    print("DETAILED REJECTION LOG:")
    print("-" * 40)
    
    # Loop through each individual trial (epoch)
    for trial_idx, trial in enumerate(X):
        # Slice the trial matrix to ONLY look at the channels we care about
        # trial[:, channels_to_check] keeps all samples but only the listed channels
        monitored_data = trial[:, channels_to_check]
        
        if np.any(np.abs(monitored_data) > threshold_uv):
            to_remove.append(True)
            
            # Find where it happened INSIDE the monitored subset
            sub_sample_indices, sub_ch_indices = np.where(np.abs(monitored_data) > threshold_uv)
            
            # Map the subset channel index back to the true original channel index
            first_sample = sub_sample_indices[0]
            true_channel_idx = channels_to_check[sub_ch_indices[0]]
            actual_val = trial[first_sample, true_channel_idx]
            
            print(f"❌ Trial {trial_idx} (Label {y[trial_idx]}) rejected! "
                  f"Channel {true_channel_idx}, Sample {first_sample} reached {actual_val:.2f} uV")
        else:
            to_remove.append(False)
            
    to_remove = np.array(to_remove)
    keep_mask = ~to_remove
    total_trials = len(y)
    num_removed = np.sum(to_remove)
    num_kept = total_trials - num_removed

    print("\n" + "=" * 40)
    print(f"AMPLITUDE THRESHOLD FILTERING SUMMARY:")
    print(f"Threshold set to: ±{threshold_uv} uV")
    print(f"Channels monitored: {channels_to_check}")
    print(f"Total trials processed: {total_trials}")
    print(f"  -> Trials rejected (artifact): {num_removed} ({num_removed/total_trials:.1%})")
    print(f"  -> Trials kept: {num_kept}")
    print("-" * 40)

    unique_labels = np.unique(y)
    for label in unique_labels:
        label_mask = (y == label)
        total_for_label = np.sum(label_mask)
        kept_for_label = np.sum(label_mask & keep_mask)
        removed_for_label = total_for_label - kept_for_label
        
        print(f"  -> Label {label}: {kept_for_label}/{total_for_label} kept "
              f"({removed_for_label} removed)")
              
    print("=" * 40)

    X_filtered = X[keep_mask]
    y_filtered = y[keep_mask]

    return X_filtered, y_filtered


def standardize_per_recording(X):
    X = np.stack(X)  # Shape: (recordings, points/time, channels)
    
    # Change axis=(0, 1) to axis=1 to compute mean/std for each recording independently
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)

    # Prevent division by zero
    std[std == 0] = 1

    X_scaled = (X - mean) / std
    return X_scaled

import numpy as np

def apply_car(X, channels_to_use=None):
    X = np.stack(X)
    X_car = np.asarray(X, dtype=np.float64).copy()
    # 2. Determine which channels contribute to the average
    if channels_to_use is None:
        channels_to_use = list(range(X_car.shape[2]))
        
    # 3. Calculate the average signal across the selected channels.
    common_average = np.mean(X_car[:, :, channels_to_use], axis=2, keepdims=True)
    
    # 4. Subtract the common average from the entire dataset
    X_car = X_car - common_average
    
    return X_car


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

def clean_gaps_before_dataset_dual(scalp_signal, scalp_ts, ear_signal, markers, max_gap=10.0):
    """
    Removes time intervals between consecutive markers that are longer than max_gap
    simultaneously for aligned Scalp and Ear EEG signals.
    
    """
    print(f"Initial timeline length: {scalp_ts[-1] - scalp_ts[0]:.2f}s with {len(markers)} markers.")
    
    # Sort markers by time just to be safe
    sorted_markers = sorted(markers, key=lambda m: float(m["time"]))
    
    # Trackers for our data chunks
    scalp_chunks = []
    ear_chunks = [] if ear_signal is not None else None
    updated_markers = []
    
    total_time_dropped = 0.0
    
    # Step 1: Process the baseline gap before the first marker
    first_marker_time = float(sorted_markers[0]["time"])
    if first_marker_time > max_gap:
        drop_duration = first_marker_time - 0.0
        total_time_dropped += drop_duration
        print(f"Dropping a baseline gap of {drop_duration:.2f}s before the first marker.")
        start_idx = np.searchsorted(scalp_ts, first_marker_time)
    else:
        start_idx = 0

    # Step 2: Iterate through pairs of markers to parse gaps
    for i in range(len(sorted_markers)):
        m0 = sorted_markers[i]
        t0 = float(m0["time"])
                
        # Adjust the time for the current marker
        adjusted_time = t0 - total_time_dropped
        
        new_marker = m0.copy()
        new_marker["time"] = adjusted_time
        updated_markers.append(new_marker)
        
        # Check the gap ahead
        if i < len(sorted_markers) - 1:
            m1 = sorted_markers[i + 1]
            t1 = float(m1["time"])
            gap_duration = t1 - t0
            
            if gap_duration > max_gap:
                # 1. Cut the data cleanly right at the current marker (t0)
                end_idx = np.searchsorted(scalp_ts, t0)
                
                # 2. Append the data up to t0, then stop
                scalp_chunks.append(scalp_signal[start_idx:end_idx])
                if ear_signal is not None:
                    ear_chunks.append(ear_signal[start_idx:end_idx])
                
                # 3. The entire gap duration is added to our time-dropped counter
                total_time_dropped += gap_duration
                
                # 4. Teleport the next start pointer directly to the next marker (t1)
                start_idx = np.searchsorted(scalp_ts, t1)
                print(f"Dropping a gap of {gap_duration:.2f}s between marker {i} and {i+1}.")
            else:
                # --- CASE B: GOOD SEGMENT (<= 10s) ---
                # 1. Grab data up to the next marker (t1) because we want to keep this entire block!
                end_idx = np.searchsorted(scalp_ts, t1)
                scalp_chunks.append(scalp_signal[start_idx:end_idx])
                if ear_signal is not None:
                    ear_chunks.append(ear_signal[start_idx:end_idx])
                
                # 2. Move our start pointer to t1 so the next iteration continues cleanly
                start_idx = end_idx
    
    scalp_chunks.append(scalp_signal[start_idx:])
    if ear_signal is not None:
        ear_chunks.append(ear_signal[start_idx:])

    # Step 3: Reconstruct continuous matrices
    clean_scalp = np.concatenate(scalp_chunks, axis=0)
    clean_ear = np.concatenate(ear_chunks, axis=0) if ear_signal is not None else None
    
    # Rebuild a smooth continuous timestamp vector based on new length
    total_samples = len(clean_scalp)
    fs = 1.0 / np.median(np.diff(scalp_ts))
    clean_scalp_ts = np.array([i / fs for i in range(total_samples)])
    
    print(f"Compressed timeline length: {clean_scalp_ts[-1] - clean_scalp_ts[0]:.2f}s.")
    print(f"Total dead noise time completely skipped: {total_time_dropped:.2f}s.")
    
    return clean_scalp, clean_scalp_ts, clean_ear, updated_markers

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
            print(f"Skipping segment {i+1} due to non-positive duration with label {label}.")  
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
        print(f"Scalp dataset saved at: {save_file_name}")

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
        print(f"Ear dataset saved at: {save_file_name}")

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