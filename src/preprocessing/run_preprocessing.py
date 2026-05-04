import numpy as np
import os
from src.preprocessing.config_preprocessing import CONFIG_PREPROCESSING
from src.experiment.config_exp import CONFIG
from src.preprocessing.utils_preprocessing import EEGDataset, create_spectogram_dataset, filter_labels, trim_signals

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
    channel_names = data['channel_names']
    data_type = data['type']

    # KEEP LABELS: keep only right/left hand
    if CONFIG_PREPROCESSING['labels_to_keep'] is not None:
        labels_to_keep = [CONFIG['markers'][label] for label in CONFIG_PREPROCESSING['labels_to_keep']] 
        X, y, = filter_labels(X, y, labels_to_keep)

    # TRIM SIGNALS discard first second of each and standarize duration
    # standarization is done by discrding init miliseconds
    if CONFIG_PREPROCESSING['discarded_time'] is not None:
        discarded_time = CONFIG_PREPROCESSING['discarded_time']
        X = trim_signals(X,
                        target_duration=int(CONFIG_PREPROCESSING['total_stim_time']) - discarded_time,
                        sampling_rate=250)

    if data_type == "ear" and CONFIG_PREPROCESSING['spectogram']:
        _, _, X, y = create_spectogram_dataset(presegmented_ear=(X,y),
                                  fs=250,
                                  participant_id=None)

    if data_type == "scalp" and CONFIG_PREPROCESSING['spectogram']:
        X, y, _, _ = create_spectogram_dataset(presegmented_scalp=(X,y),
                                  fs=250,
                                  participant_id=None)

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
                fs=250,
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

