import pyxdf
import pyedflib
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Path to your files
participant_id = "sub01_t1_test"
xdf_file = f"C:/Users/Claudia Boixader/Desktop/eeg/data/raw/{participant_id}.xdf"
edf_file = r"C:\Users\Claudia Boixader\Desktop\eeg\data\0206.edf"

# Variable to define which data to load and plot
scalp = True
ear = False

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
    # Get signal labels
    signal_labels = f.getSignalLabels()

    # Read all signals into a numpy array
    signals = []
    for i in range(n_signals):
        sig = f.readSignal(i)
        signals.append(sig)

    # Close file
    f.close()

    print("Shape of data:", len(signals), "channels")
    print("Channels samples: ", [len(signals[i]) for i in range(len(signals))])
    return signals


def xdf_to_numpy(xdf_file):
    # Load all streams
    streams, header = pyxdf.load_xdf(xdf_file)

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
            # Decide which EEG stream it is by name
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
    return eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers


def plot_eeg_scalp(eeg, timestamps, markers,
                          channel_index=0,
                          duration=None,
                          title="EEG with Markers",
                          save_path=None,
                          ax=None):
    """
    eeg: numpy array (samples, channels)
    timestamps: numpy array (samples,)
    markers: list of {'time': float, 'label': str}
    channel_index: which EEG channel to plot
    duration: seconds to plot (None = full recording)
    """

    # Shift time to start at 0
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

    ax.plot(time, signal)

    # Unique marker labels
    label_color_map = MARKER_COLORS

    # Plot markers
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
                                              channel_indices,
                                              duration=None,
                                              title="Multichannel EEG"):

    n_channels = len(channel_indices)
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
            duration=duration,
            ax=axes[i]   # 👈 KEY POINT
        )

        axes[i].set_ylabel(f"Ch {ch}")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)

    plt.tight_layout()
    plt.show()


def plot_eeg_ear(eeg,
                 fs,
                 markers=None,
                 channel_index=0,
                 duration=None,
                 title="EEG Signal",
                 save_path=None):
    """
    eeg: numpy array (channels, samples)
    fs: sampling frequency (Hz)
    markers: list of {'time': float, 'label': str} (optional)
    channel_index: which channel to plot
    duration: seconds to plot (None = full recording)
    """

    signal = eeg[channel_index]
    n_samples = signal.shape[0]

    # Create time vector from sampling rate
    time = np.arange(n_samples) / fs

    # Limit duration if requested
    if duration is not None:
        mask = time <= duration
        time = time[mask]
        signal = signal[mask]

    plt.figure()
    plt.plot(time, signal)

    # Plot markers if provided
    if markers is not None:
        label_color_map = MARKER_COLORS

        for m in markers:
            marker_time = m['time']

            if duration is None or marker_time <= duration:
                label = m['label']
                color = label_color_map[label]

                plt.axvline(marker_time, color=color)
                plt.text(marker_time,
                         signal.max(),
                         label,
                         rotation=90,
                         verticalalignment='bottom',
                         color=color)

        # Legend
        for label, color in label_color_map.items():
            plt.plot([], [], color=color, label=label)

        plt.legend()

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (µV)")
    plt.title(f"{title} - Channel: {channel_index}")

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    # convert data from xdf to numpy and plot
    # xdf data has timestamps

    channel_idx = 0
    if scalp:
        eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers = xdf_to_numpy(xdf_file=xdf_file)
        plot_eeg_scalp(eeg=eeg_1, 
                                timestamps=eeg_1_ts, 
                                markers=markers, 
                                channel_index=channel_idx, 
                                duration=None,
                                title="Scalp EEG with Markers",
                                save_path=f"output/plots/scalp_eeg_{participant_id}.png")
    if ear:
        # whilst edf data assumes fixed sampling rate, so time can be reconstructed
        eeg_1 = edf_to_numpy(edf_file=edf_file)
        plot_eeg_ear(eeg=eeg_1, 
                    fs=250, 
                    channel_index=channel_idx, 
                    title="Ear EEG",
                    save_path=f"output/plots/ear_eeg_{participant_id}.png")
    