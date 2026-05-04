import os
import numpy as np
from config import CONFIG_PATHS
from src.experiment.config_exp import CONFIG
from src.preprocessing.utils_preprocessing import align_ear_scalp, butter_bandpass_filter, create_dataset, load_labels, create_spectogram_dataset
from src.visualization.load_plot_data import edf_to_numpy, load_s3_markers, xdf_to_numpy
    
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
        
        # filter ear data only once (if i == 0)
        # filter scalp data always (if filter_data = 'y')
        fs = 250
        lowcut = 1
        highcut = 50
        order = 6
        filtered_data = False
        if filter_data == 'y' and i == 0:
            # Apply filtering to ear_cropped here
            print("Filtering applied to cropped ear data.")
            ear_cropped = butter_bandpass_filter(ear_cropped, fs, lowcut, highcut, order)
            filtered_data = True

        elif filter_data == 'y':
            print("Filtering applied to cropped scalp data.")
            scalp_cropped = butter_bandpass_filter(scalp_cropped, fs, lowcut, highcut, order)
            filtered_data = True

        """
        # this is only to compute spectograms of whole signal
        if spectogram_data == 'y':
            create_spectogram_dataset(ear_eeg=ear_cropped if i == 0 else None, 
                           scalp=scalp_cropped, 
                           scalp_ts=scalp_time, 
                           markers=markers_shifted, 
                           presegmented_scalp=None,
                           presegmented_ear=None,
                           fs=250,
                           participant_id=participant_id, 
                           channel_names_scalp=channel_names_scalp, 
                           channel_names_ear=channel_names_ear,
                           type_series=CONFIG["type_series"][i],
                           filtered=filtered_data)
        
        else:
        """
        create_dataset(ear_cropped if i == 0 else None, 
                        scalp_cropped, 
                        scalp_time, 
                        markers_shifted, 
                        CONFIG["type_series"][i],
                        participant_id,
                        channel_names_scalp, 
                        channel_names_ear,
                        filtered=filtered_data)