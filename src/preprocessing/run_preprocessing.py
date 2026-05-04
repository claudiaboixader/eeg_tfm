import numpy as np
import os
from src.preprocessing.config_preprocessing import CONFIG_PREPROCESSING
from src.experiment.config_exp import CONFIG
from src.preprocessing.utils_preprocessing import filter_labels, trim_signals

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
    X = data[data.files[0]]
    y = data[data.files[1]]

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


    # preprocessed dataset
    if CONFIG_PREPROCESSING['save_path'] is not None:
        preprocessed_path = CONFIG_PREPROCESSING['save_path']
        os.makedirs(preprocessed_path.split('/')[:-1], exist_ok=True)
        np.savez(preprocessed_path, 
                 X=X, y=y)
        print(f"Preprocessed dataset saved at: {preprocessed_path}")