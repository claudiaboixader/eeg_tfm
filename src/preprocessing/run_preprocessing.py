import numpy as np
import os
from src.experiment.config_exp import CONFIG
from src.preprocessing.utils_preprocessing import filter_labels, trim_signals

def preprocessing_menu():
    print("Preprocessing data...")
    existing_dataset = False
    while not existing_dataset: 
        dataset_id = input("Type the dataset you want to use: ")
        
        if not isinstance(dataset_id, str):
            print("Invalid format. Use a string value.")
            continue

        # define paths
        dataset_path = f"data/dataset/dataset_{dataset_id}.npz"

        if not os.path.exists(dataset_path):
            print("File not found. Please check the dataset ID and try again.")
            continue
        else:
            existing_dataset = True

    # READ dataset
    data = np.load(dataset_path, allow_pickle=True)

    X = data[data.files[0]]
    y = data[data.files[1]]

    # KEEP LABELS: keep only right/left hand
    labels_to_keep = [
        CONFIG['markers']['right'],
        CONFIG['markers']['left']
    ]    
    X_filtered, y_filtered = filter_labels(X, y, labels_to_keep)

    # TRIM SIGNALS discard first second of each and standarize duration to 4 s
    dicarded_time = 1 # stimulus duration is 5 s
    X_trimmed = trim_signals(X_filtered,
                             target_duration=int(CONFIG['timing']['stim_time'])-dicarded_time, 
                             sampling_rate=250)
    
    # preprocessed dataset
    preprocessed_path = f"data/processed/trimmed_{dataset_id}.npz"
    np.savez(preprocessed_path, X=X_trimmed, y=y_filtered)
    print(f"Preprocessed dataset saved at: {preprocessed_path}")