"""
import numpy as np

def filter_labels(X, y, labels_to_keep):
    labels_to_keep = np.array(labels_to_keep)
    mask = np.isin(y, labels_to_keep)

    X_filtered = X[mask]
    y_filtered = y[mask]

    return X_filtered, y_filtered
    

def trim_signals(X, target_duration=4, sampling_rate=250):
    target_samples = int(target_duration * sampling_rate)

    X_trimmed = []
    for signal in X:
        samples_to_discard = int(signal.shape[0] - target_samples)
        if signal.shape[0] > target_samples:
            trimmed_signal = signal[samples_to_discard:]
            X_trimmed.append(trimmed_signal)
        else:
            print("Warning: Signal is too short to trim and target duration. Keeping original signal.")
            X_trimmed.append(signal)

    return np.array(X_trimmed)

"""