import os
from matplotlib import pyplot as plt
import numpy as np
from sklearn.decomposition import FastICA
from config import CONFIG_PATHS
from src.experiment.config_exp import CONFIG
from src.preprocessing.utils_preprocessing import align_ear_scalp, butter_bandpass_filter, clean_gaps_before_dataset_dual, create_dataset, load_labels, create_spectogram_dataset
from src.visualization.load_plot_data import edf_to_numpy, load_s3_markers, xdf_to_numpy
from mne.time_frequency import psd_array_multitaper


def dataset_builder_menu():
    print("Creating dataset...")
    existing_participant = False
    existing_ear_init_ts = False
    while not existing_participant:
        participant_id = input("Type the participant ID sub<subject_number>_t<trail_number>_d<day_number> (e.g., sub01_t1_d1): ")
        
        parts = participant_id.split("_")
        if len(parts) != 3:
            print("Invalid format. Use subXX_tX_dX")
            continue

        # define paths
        scalp_path = CONFIG_PATHS['raw_read']['scalp_path'] + participant_id + '.xdf'
        ear_path = CONFIG_PATHS['raw_read']['ear_path'] + participant_id + '.edf'
    
        if not os.path.exists(scalp_path) or not os.path.exists(ear_path):
            print("File not found. Please check the participant ID and try again.")
        else:
            existing_participant = True

    while not existing_ear_init_ts:
        ear_init_ts = np.float64(input("Type the initial timestamp of the ear recording in seconds (e.g., 3.5): "))
        
        if not isinstance(ear_init_ts, (int, float)):
            print("Invalid format. Use a numeric value.")
            continue
        else:
            existing_ear_init_ts = True

    # Load data
    eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers, channel_names_scalp = xdf_to_numpy(xdf_file=scalp_path)
    if participant_id.split("_")[0].lower() == "sub03" and participant_id.split("_")[-1].lower() == "d1":
        markers = load_s3_markers(init_time=eeg_1_ts[0])
    ear_eeg, ear_acc, channel_names_ear = edf_to_numpy(edf_file=ear_path)

    eeg = [eeg_1, eeg_2]
    eeg_ts = [eeg_1_ts, eeg_2_ts]
    #labels = load_labels(labels_path)
    #print("Labels loaded:", labels)

    while True:
        filter_data = input("Do you want to apply butterworth filtering to the data? (y/n): ").lower()
        if filter_data not in ['y', 'n']:
            print("Invalid input. Please enter 'y' for yes or 'n' for no.")
        else:
            break

    while True:
        remove_bad_segments = input("Do you want to remove bad segments based on trial duration? (y/n): ").lower()
        if remove_bad_segments not in ['y', 'n']:
            print("Invalid input. Please enter 'y' for yes or 'n' for no.")
        else:
            break
    
    """
    # this is only to compute spectograms of whole signal
    while True:
        spectogram_data = input("Do you want to create a spectrogram of the data? (y/n): ").lower()
        if spectogram_data not in ['y', 'n']:
            print("Invalid input. Please enter 'y' for yes or 'n' for no.")
        else:
            break
    """

    # align data and create dataset
    for i in list(range(len(eeg))):
        scalp_cropped, scalp_time, ear_cropped, _, markers_shifted = align_ear_scalp(
            ear_eeg if i == 0 else None,
            eeg[i], 
            eeg_ts[i], 
            markers, 
            ear_init_ts)
        
        if remove_bad_segments == 'y':
            print("Bad segments will be removed based on trial duration.")
            scalp_cropped, scalp_time, ear_cropped, markers_shifted = clean_gaps_before_dataset_dual(
                scalp_signal=scalp_cropped, 
                scalp_ts=scalp_time, 
                ear_signal=ear_cropped, 
                markers=markers_shifted, 
                max_gap=10.0
            )

        # filter ear data only once (if i == 0)
        # filter scalp data always (if filter_data = 'y')
        fs_scalp = 250
        fs_ear = 250
        lowcut = 1
        highcut = 50
        order = 4
        filtered_data = False
        if filter_data == 'y' and i == 0:
            # Apply filtering to ear_cropped here
            print("Filtering applied to cropped ear data.")
            ear_cropped = butter_bandpass_filter(ear_cropped, fs_ear, lowcut, highcut, order, notch_freq=50, Q=100)
            filtered_data = True

        if filter_data == 'y':
            print("Filtering applied to cropped scalp data.")
            scalp_cropped = butter_bandpass_filter(scalp_cropped, fs_scalp, lowcut, highcut, order, notch_freq=50, Q=10)
            filtered_data = True

        create_dataset(ear_cropped if i == 0 else None, 
                        scalp_cropped, 
                        scalp_time, 
                        markers_shifted, 
                        CONFIG["type_series"][i],
                        participant_id,
                        channel_names_scalp, 
                        channel_names_ear,
                        filtered=filtered_data,
                        fs_ear=fs_ear,
                        fs_scalp=fs_scalp)