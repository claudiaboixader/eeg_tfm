import numpy as np
import os
from src.preprocessing.config_preprocessing import CONFIG_PREPROCESSING
from src.experiment.config_exp import CONFIG
from src.preprocessing.utils_preprocessing import EEGDataset, check_amplitude, create_spectogram_dataset, filter_by_block, filter_labels, filter_rest_by_duration, standardize_per_recording, apply_car, summarize_labels, trim_signals

def preprocessing_menu():
    print("Preprocessing data...")
    
    # define path
    dataset_path = CONFIG_PREPROCESSING['dataset_path']

    if not os.path.exists(dataset_path):
        print("File not found. Please check the dataset path")
        return

    # READ dataset
    data = np.load(dataset_path, allow_pickle=True)

    print(data)
    X = data['X']
    y = data['y']
    sfreq = data['fs']
    channel_names = data['channel_names']
    data_type = data['type']

    if CONFIG_PREPROCESSING['exclude_block'] is not None:
        X, y = filter_by_block(X, y, int(CONFIG_PREPROCESSING['exclude_block']))

    # KEEP LABELS: keep only right/left hand
    if CONFIG_PREPROCESSING['labels_to_keep'] is not None:
        labels_to_keep = [CONFIG['markers'][label] for label in CONFIG_PREPROCESSING['labels_to_keep']] 
        X, y, = filter_labels(X, y, labels_to_keep)

    if 'rest' in CONFIG_PREPROCESSING['labels_to_keep'] and (not CONFIG_PREPROCESSING['rest_short'] or not CONFIG_PREPROCESSING['rest_long']):
        X, y = filter_rest_by_duration(X, y, CONFIG_PREPROCESSING, sfreq)
    
    if CONFIG_PREPROCESSING['remove_short_trials']:
        # Create a reverse lookup: {1: 'left', 2: 'right', 3: 'rest'}
        id_to_label_name = {v: k for k, v in CONFIG['markers'].items()}
        keep_mask = np.ones(len(y), dtype=bool)

        for i, (trial, label_id) in enumerate(zip(X, y)):
            label_name = id_to_label_name[label_id]
            
            # Get the expected time for THIS specific label
            expected_time = CONFIG_PREPROCESSING['total_stim_time'][label_name] + CONFIG_PREPROCESSING['discarded_time'][label_name]
            expected_samples = int(expected_time * sfreq)
            
            # Assumes time is the last axis of the trial
            if trial.shape[0] < expected_samples:        
                print(f"[REMOVING] Sample {i} ({label_name}): length {trial.shape[-1]} < expected {expected_samples}")
                keep_mask[i] = False
        # Apply the mask simultaneously to X and y without index shifting bugs
        X = X[keep_mask]
        y = y[keep_mask]

    # TRIM SIGNALS discard first second of each and standarize duration
    # standarization is done by discrding init miliseconds
    if CONFIG_PREPROCESSING['discard_init_time'] is not None:
        X = trim_signals(X, y, CONFIG_PREPROCESSING, sfreq)

    if data_type.item() == "ear" and CONFIG_PREPROCESSING['spectogram']:
        _, _, X, y = create_spectogram_dataset(presegmented_ear=(X,y),
                                  fs=sfreq,
                                  participant_id=None)

    if data_type.item() == "scalp" and CONFIG_PREPROCESSING['spectogram']:
        X, y, _, _ = create_spectogram_dataset(presegmented_scalp=(X,y),
                                  fs=sfreq,
                                  participant_id=None)
        
    if CONFIG_PREPROCESSING["check_amplitude"]:
        X, y = check_amplitude(X, y, threshold_uv=100, channels_to_check=CONFIG_PREPROCESSING["channels_to_check"][data_type.item()])

    if CONFIG_PREPROCESSING['average_reference']:
        X = apply_car(X)
        
    if CONFIG_PREPROCESSING["standarize"]:
        print("Standarizing samples")
        X = standardize_per_recording(X)

    summarize_labels(y)
        
    # preprocessed dataset
    if CONFIG_PREPROCESSING['save_path'] is not None:
        preprocessed_path = CONFIG_PREPROCESSING['save_path']
        os.makedirs(os.path.dirname(preprocessed_path), exist_ok=True)
        # save
        if len(X) > 0:
            dataset = EEGDataset(
                X,
                y,
                channel_names=channel_names[:4] if data_type=="ear" else channel_names[:8],
                fs=sfreq,
                type=data_type
            )
            np.savez(
                preprocessed_path,
                X=np.array(dataset.X, dtype=object),
                y=np.array(dataset.y),
                channel_names=np.array(dataset.channel_names, dtype=object),
                fs=dataset.fs,
                type=dataset.type
            )

        print(f"Preprocessed dataset saved at: {preprocessed_path}")

