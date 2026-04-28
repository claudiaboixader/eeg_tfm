import mne
import numpy as np
from scipy.signal import welch


def _band_power_from_psd(freqs, psd, band):
    """Return mean PSD inside a frequency band."""
    idx = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(idx):
        return 0.0
    return float(np.mean(psd[idx]))


def _compute_channel_r2_ratios(data, sfreq):
    """Compute per-channel r2 = (theta + alpha) / (beta + gamma)."""

    bands = {
        'theta': (4.0, 7.0),
        'alpha': (8.0, 13.0),
        'beta': (13.0, 30.0),
        'gamma': (30.0, 45.0),
    }

    r2_values = []

    for ch_signal in data:
        nperseg = min(256, len(ch_signal))

        if nperseg < 2:
            r2_values.append(float('nan'))
            continue

        freqs, psd = welch(ch_signal, fs=sfreq, nperseg=nperseg)

        theta = _band_power_from_psd(freqs, psd, bands['theta'])
        alpha = _band_power_from_psd(freqs, psd, bands['alpha'])
        beta  = _band_power_from_psd(freqs, psd, bands['beta'])
        gamma = _band_power_from_psd(freqs, psd, bands['gamma'])

        r2 = (theta + alpha) / (beta + gamma + 1e-12)
        r2_values.append(float(r2))

    return r2_values

def load_edf(file_path, preload=True, show_r2=True):
    """
    Load EDF EEG file.

    Parameters
    ----------
    file_path : str
    Path to EDF file
    preload : bool
    Whether to preload data into memory
    show_r2 : bool
    Whether to print per-channel r2 ratio for quick signal quality check

    Returns
    -------
    data : np.ndarray
    EEG data of shape (n_channels, n_samples)
    sfreq : float
    Sampling frequency
    ch_names : list
    Channel names
    raw : mne.io.Raw
    Raw MNE object (optional use)
    """

    raw = mne.io.read_raw_edf(
    file_path,
    preload=preload,
    stim_channel=None,
    verbose=False
    )

    # Pick EEG channels only
    raw.pick(picks=['e0-e2', 'e1-e3', 'e0-e1', 'e2-e3'])

    data = raw.get_data() # shape: (channels, samples)
    sfreq = raw.info['sfreq']
    ch_names = raw.info['ch_names']

    if show_r2:
        r2_values = _compute_channel_r2_ratios(data, sfreq)
        print("[load_edf] Channel-wise r2 ratio ((theta+alpha)/(beta+gamma)):")
        for ch_name, r2 in zip(ch_names, r2_values):
            if np.isnan(r2):
                print(f" - {ch_name}: NaN")
            else:
                print(f" - {ch_name}: {r2:.4f}")

    return data, sfreq, ch_names, raw