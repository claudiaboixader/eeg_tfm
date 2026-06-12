import pyxdf
import pyedflib
import numpy as np
import matplotlib.pyplot as plt
from mne.time_frequency import psd_array_multitaper

from src.preprocessing.utils_preprocessing import convert_markers

MARKER_COLORS = {
    100: 'black',   # START
    1: 'blue',      # LEFT
    2: 'yellow',       # RIGHT
    200: 'gray',    # REST
    50: 'green',     # EYES OPEN
    51: 'red'    # EYES CLOSE
}

def edf_to_numpy(edf_file):
    # Open EDF
    f = pyedflib.EdfReader(edf_file)

    # Get number of signals (channels)
    n_signals = f.signals_in_file
    channel_names = f.getSignalLabels()

    print("\n--- EDF file metadata ---")
    for i in range(min(4, n_signals)): 
        unitat = f.getPhysicalDimension(i)
        max_fisic = f.getPhysicalMaximum(i)
        min_fisic = f.getPhysicalMinimum(i)
        print(f"Channel {i} ({channel_names[i]}): Units= '{unitat}' | Maxx & min values = {min_fisic} a {max_fisic}")
    print("-----------------------------------\n")

    # Read all signals into a numpy array
    signals = []
    for i in range(n_signals):
        sig = f.readSignal(i)
        signals.append(sig)

    # Close file
    f.close()

    eeg = np.vstack(signals[0:4]).T
    acc = np.vstack(signals[4:7]).T

    print("EEG shape:", eeg.shape)
    print("ACC shape:", acc.shape)

    return eeg, acc, np.array(channel_names)


def xdf_to_numpy(xdf_file):
    # Load all streams
    streams, header = pyxdf.load_xdf(xdf_file)

    # Extract channel names from EEG stream
    channel_names = np.array(['Cz', 'C4', 'C3', 'Fz', 'F4', 'F3', 'T6', 'T5'])
         
    # Initialize variables
    eeg_1, eeg_1_ts = None, None
    eeg_2, eeg_2_ts = None, None
    eeg_3, eeg_3_ts = None, None
    markers = []

    # Loop through streams and separate them
    for stream in streams:
        stream_name = stream['info']['name'][0].lower()  
        stream_type = stream['info']['type'][0].lower()  

        if stream_type == 'eeg':
            if 'obci_eeg1' in stream_name:
                eeg_1= stream['time_series']
                eeg_1_ts = stream['time_stamps']
                print(f"EEG 1 shape: {eeg_1.shape}")
            elif 'obci_eeg2' in stream_name:
                eeg_2 = stream['time_series']
                eeg_2_ts = stream['time_stamps']
                print(f"EEG 2 shape: {eeg_2.shape}")
            elif 'obci_eeg3' in stream_name:
                eeg_3 = stream['time_series']
                eeg_3_ts = stream['time_stamps']
                print(f"EEG 3 shape: {eeg_3.shape}")

        elif stream_type == 'markers':
            # Markers: list of dictionaries with 'time' and 'label'
            for idx, t in enumerate(stream['time_stamps']):
                label = stream['time_series'][idx][0]  # marker label is a string
                markers.append({'time': t, 'label': label})
            print(f"Loaded {len(markers)} markers")

    # --- ADD SCALE FACTOR CORRECTION HERE ---
    # Official OpenBCI scale factor for Cyton board (Volts) multiplied by 1,000,000 to get microvolts (uV)
    amplifier_gain = 24
    openbci_scale_uV = (4.5 / (amplifier_gain * (2**23 - 1))) * 1e6
    
    # Scale your arrays if they aren't already scaled inside xdf_to_numpy/edf_to_numpy
    print("Scaling scalp raw integers to microvolts (uV)...")
    eeg_1 = eeg_1*openbci_scale_uV

    return eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers, channel_names


def plot_eeg_scalp(eeg, timestamps, markers,
                          channel_index,
                          channel_name,
                          duration=None,
                          title="EEG with Markers",
                          save_path=None,
                          alpha=1.0,
                          ax=None):
    """
    eeg: numpy array (samples, channels)
    timestamps: numpy array (samples,)
    markers: list of {'time': float, 'label': str}
    channel_index: which EEG channel to plot
    duration: seconds to plot (None = full recording)
    """
    # Shift time to start at 0
    print("Plotting channel:", channel_index)
    if timestamps is not None:
        time = timestamps - timestamps[0]
        signal = eeg[:, channel_index]

    # If duration is specified, mask data
    if duration is not None:
        mask = time <= duration
        time = time[mask]
        signal = signal[mask]

    if ax is None:
        fig, ax = plt.subplots()

    ax.plot(time, signal, alpha=alpha, label=channel_name)

    # Unique marker labels
    label_color_map = MARKER_COLORS

    # Plot markers
    if markers is not None:
        for m in markers:
            marker_time = m['time'] - timestamps[0] # shift markers

            # Only show markers inside the selected window
            if duration is None or marker_time <= duration:
                label = m['label']
                color = label_color_map[label]

                ax.axvline(marker_time, color=color)
                ax.text(marker_time,
                        signal.max(),
                        label,
                        rotation=90,
                        verticalalignment='bottom',
                        color=color)

    # Legend
    for label, color in label_color_map.items():
        ax.plot([], [], color=color, label=label)
    if ax is not None and channel_index == 0:
        ax.legend()

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"{title} - Channel: {channel_index}")
    if ax is None:
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def plot_multichannel_scalp(eeg, timestamps, markers,
                           channels_to_plot=None,
                           all_channels=None,
                           duration=None,
                           title="Multichannel EEG",
                           mode="stacked",
                           save_path=None):
    
    if channels_to_plot is not None and all_channels is not None:
        channel_indices = [np.where(all_channels == ch)[0][0] for ch in channels_to_plot]
        channel_names = channels_to_plot
    else:
        channel_indices = list(range(eeg.shape[1]))
        channel_names = all_channels   
    
    n_channels = len(channels_to_plot)

    if mode == "stacked":
        fig, axes = plt.subplots(n_channels, 1,
                                 figsize=(12, 2*n_channels),
                                 sharex=True)

        if n_channels == 1:
            axes = [axes]
        for i, ch in enumerate(channel_indices):
            plot_eeg_scalp(
                eeg=eeg,
                timestamps=timestamps,
                markers=markers,
                channel_index=ch,
                channel_name=channel_names[i],
                duration=duration,
                ax=axes[i]
            )

            axes[i].set_ylabel(f"{channel_names[i]}")

        axes[-1].set_xlabel("Time (s)")

    elif mode == "overlay":
        fig, ax = plt.subplots(figsize=(12, 6))

        for i, ch in enumerate(channel_indices):
            plot_eeg_scalp(
                eeg=eeg,
                timestamps=timestamps,
                markers=markers if ch == 0 else None, # plot markers only once
                channel_index=ch,
                channel_name=channel_names[i],
                duration=duration,
                alpha=0.7,
                ax=ax
            )

        ax.set_ylabel("Amplitude")
        ax.set_xlabel("Time (s)")
        ax.legend([f"{ch}" for ch in channel_names])

    else:
        raise ValueError("mode must be 'stacked' or 'overlay'")
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_fft(fft, freqs, title="FFT"):
    """
    fft: array (channels, freq_bins)
    freqs: array (freq_bins,)
    channel_indices: int or list of ints
    """

    plt.figure(figsize=(10, 5))

    plt.plot(freqs, fft, alpha=0.6)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.title(title)

    plt.grid()
    plt.show()
    
def plot_eeg_ear(eeg,
                 fs,
                 markers=None,
                 channels_to_plot=None,
                 all_channels=None,
                 duration=None,
                 title="EEG Signal",
                 save_path=None,
                 mode="stacked"):
  
    if channels_to_plot is not None and all_channels is not None:
        channel_indices = [np.where(all_channels == ch)[0][0] for ch in channels_to_plot]
        channel_names = channels_to_plot
    else:
        channel_indices = list(range(eeg.shape[1]))
        channel_names = all_channels

    signal = eeg[:, channel_indices]
    n_samples = signal.shape[0]
    time = np.arange(n_samples) / fs

    if duration is not None:
        mask = time <= duration
        time = time[mask]
        signal = signal[mask, :]

    plt.figure(figsize=(12, 6))

    if mode == "overlay":
        for i, ch_name in enumerate(channel_names):
            plt.plot(time, signal[:, i], label=ch_name)
        plt.legend(loc="upper right", fontsize=8)

    elif mode == "stacked":
        offset = 0
        spacing = np.max(np.abs(signal)) * 1.5
        for i, ch_name in enumerate(channel_names):
            plt.plot(time, signal[:, i] + offset, label=ch_name)
            offset += spacing

        plt.yticks(
            [i * spacing for i in range(len(channel_names))],
            channel_names
        )
    else:
        raise ValueError("mode must be 'stacked' or 'overlay'")

    if markers is not None:
        label_color_map = MARKER_COLORS

        for m in markers:
            marker_time = m['time']

            if duration is None or marker_time <= duration:
                label = int(m['label'])
                color = label_color_map.get(label, "black")

                plt.axvline(marker_time, color=color)

                plt.text(marker_time,
                         np.max(signal),
                         str(label),
                         rotation=90,
                         verticalalignment='bottom',
                         color=color)

        for label, color in label_color_map.items():
            plt.plot([], [], color=color, label=str(label))

        plt.legend()

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (µV)")
    plt.title(f"{title} ({mode})")

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_segment_data(data, segment_number, dataset_name, type_dataset="scalp", plot_type="eeg"):
    X = data["X"] # shape (n_samples, n_channels, n_timepoints)
    y = data["y"] # shape (n_samples,)
    channel_names = np.array(data["channel_names"])
    print("Dataset loaded:")
    print("channels", channel_names)
    label_indices = np.where(y == int(segment_number))[0]

    if len(label_indices) == 0:
        print(f"No segments found with label {segment_number}")
        return
    print("Plotting segment number 7:")
    segment_idx = label_indices[6]
    if segment_idx < 0 or segment_idx >= X.shape[0]:
        print(f"Invalid segment number: {segment_number}. Must be between 0 and {X.shape[0]-1}")
        return
    print(f"Plotting segment type{segment_number} from dataset {dataset_name}...")
    
    # Time axis (assuming 250 Hz sampling rate)
    fs = data["fs"]
    timestamps = np.arange(X[segment_idx].shape[0]) / fs
    if plot_type == "eeg":
        if type_dataset == "scalp":
            plot_multichannel_scalp(
                X[segment_idx],
                timestamps=timestamps,
                markers=None,
                channels_to_plot=channel_names,
                all_channels=channel_names,
                title=f"{dataset_name} - Segment {segment_number}",
                mode="stacked",
                save_path=f"output/plots/{type_dataset}/segment/{dataset_name.split('/')[-1]}_segment_{segment_number}.png"
            )
        elif type_dataset == "ear":
            plot_eeg_ear(
                X[segment_idx],
                fs=fs,
                markers=None,
                channels_to_plot=channel_names,
                all_channels=channel_names,
                title=f"{dataset_name} - Segment {segment_number}",
                mode="stacked",
                save_path=f"output/plots/{type_dataset}/segment/{dataset_name.split('/')[-1]}_segment_{segment_number}.png"
            )
        else:
            print(f"Unknown dataset type: {type_dataset}. Cannot plot.")
    elif plot_type == "fft":
        print("Plotting FFT...")
        print(X[segment_idx].shape)
        # multitaper expects (..., n_times)
        psd, freqs = psd_array_multitaper(
            X[segment_idx].T,
            sfreq=fs,
            fmin=1,
            fmax=40,
            adaptive=False,
            low_bias=True,
            normalization='length',
            remove_dc=True,
            verbose=False
        )
        mean_psd_linear = psd.mean(axis=0) 
        mean_psd_db = 10 * np.log10(np.maximum(mean_psd_linear, 1e-20))
        print("Mean PSD shape:", mean_psd_db.shape)
        print("Freqs shape:", freqs.shape)
        plot_fft(
            fft=mean_psd_db,
            freqs=freqs,
            title=f"{dataset_name} - Segment {segment_number} FFT"
        )
    else:
        print(f"Unknown plot type: {plot_type}. Cannot plot.")

def load_s3_markers(init_time):
    error = 37
    t_1 = 287.9155 + error # fals exp + init time + "error time"
    t_2 = t_1 + 887.907310  # t_1 + (start exp2 - start exp1)
    t_3 = t_2 + 846.995398 # t_2 + (start exp3 - start exp2)
    t_4 = t_3 + 832.261256 # t_3 + (start exp4 - start exp3)
    markers_1 = convert_markers(csv_path=f"output/experiment_labels/sub03_t1_d1.csv", start_value=t_1+init_time)
    markers_2 = convert_markers(csv_path=f"output/experiment_labels/sub03_t2_d1.csv", start_value=t_2+init_time)
    markers_3 = convert_markers(csv_path=f"output/experiment_labels/sub03_t3_d1.csv", start_value=t_3+init_time)
    markers_4 = convert_markers(csv_path=f"output/experiment_labels/sub03_t4_d1.csv", start_value=t_4+init_time)
    markers = markers_1 + markers_2 + markers_3 + markers_4
    return markers