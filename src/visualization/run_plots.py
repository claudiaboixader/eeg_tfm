
from scipy import fft
import re
import numpy as np
from config import CONFIG_PATHS
from src.visualization.load_plot_data import edf_to_numpy, load_s3_markers, plot_multichannel_scalp, plot_fft, plot_eeg_ear, plot_segment_data, xdf_to_numpy
import os

def visualization_menu():
    print("\n--------------------------------------------------")
    print("\tVisualizations Menu")
    print("--------------------------------------------------\n")
    existing_participant = False
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Raw data: Plot Scalp Data\n\t2) Raw data: Plot Ear Data")
        print("\t3) Labeled data: Plot dataset segments")
        print("\t4) Go Back")
        mode = input("\nChoose a mode: ")

        if mode not in ["1", "2", "3", "4"]:
            print("Invalid input. Please enter a number between 1 and 4.")
            continue

        if mode == "4":
            print("Mode 4: Go Back")
            break
        elif mode == "3":
            print("Mode 3: Labeled data: Plot dataset segments")
            dataset_segments_menu()
            break

        while not existing_participant:
            participant_id = input("Type the participant ID sub<subject_number>_t<trail_number>_d<day_number> (e.g., sub01_t1_d1): ")
            
            parts = participant_id.split("_")
            if len(parts) != 3:
                print("Invalid format. Use subXX_tX_dX")
                continue

            # define paths
            scalp_path = CONFIG_PATHS['raw_read']['scalp_path'] + participant_id + '.xdf'
            ear_path = CONFIG_PATHS['raw_read']['ear_path'] + participant_id + '.edf'
            if not os.path.exists(scalp_path) and not os.path.exists(ear_path):
                print("File not found. Please check the participant ID and try again.")
            else:
                existing_participant = True

        eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers, channel_names_scalp = xdf_to_numpy(xdf_file=scalp_path)
        # exception on sub03_d1 because no markers were recorded from 2n trial
        if participant_id.split("_")[0].lower() == "sub03" and participant_id.split("_")[-1].lower() == "d1":
            markers = load_s3_markers(init_time=eeg_1_ts[0])
        eeg, acc, channel_names_ear = edf_to_numpy(edf_file=ear_path)
        if mode == "1":
            print("Mode 1: Raw data: Plot Scalp Data")
            scalp_menu(eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers, channel_names_scalp, participant_id)
        elif mode == "2":
            print("Mode 2: Raw data: Plot Ear Data")
            ear_menu(eeg, acc, channel_names_ear[:4], participant_id)
        else:
            print("Invalid input. Please enter a number between 1 and 4.")

def scalp_menu(eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers, channel_names_scalp, participant_id):
    print("\n--------------------------------------------------")
    print("\tYou have selected to plot scalp data")
    print("--------------------------------------------------\n")
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Plot Raw")
        print("\t2) Plot Filtered Data")
        print("\t3) FFT Analysis")
        print("\t4) Go Back")

        mode = input("\nChoose a mode: ")
        if mode not in ["1", "2", "3", "4"]:
            print("Invalid input. Please enter a number between 1 and 4.")
            continue

        if mode == "1":
            print("Mode 1: Plot Raw Data")
            raw_filtered_fft_menu(eeg_1, eeg_1_ts, markers, participant_id+"_raw", channel_names=channel_names_scalp)
        elif mode == "2":
            print("Mode 2: Plot Filtered Data")
            raw_filtered_fft_menu(eeg_2, eeg_2_ts, markers, participant_id+"_filtered", channel_names=channel_names_scalp)
        elif mode == "3":
            print("Mode 3: FFT Analysis")
            raw_filtered_fft_menu(eeg_3, eeg_3_ts, markers, participant_id+"_fft", fft_=True, channel_names=channel_names_scalp)
        elif mode == "4":
            print("Mode 4: Go Back")
            break
        else:
            print("Invalid input. Please enter a number between 1 and 4.")

def raw_filtered_fft_menu(eeg, timestamps, markers, file_name, fft_=False, channel_names=None):
    print("\n--------------------------------------------------")
    if not fft_:
        print("\tYou have selected to plot raw or filtered data")
    else:
        print("\tYou have selected to plot FFT analysis")
    print("--------------------------------------------------\n")
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Plot Specific Channel")
        print("\t2) Plot All Channels")
        print("\t3) Plot All Channels Overlayed")
        if fft_:
            print("\t4) Plot Average Spectrum")
            print("\t5) Go Back")
        else:
            print("\t4) Go Back")
        
        mode = input("\nChoose a mode: ")

        if mode not in ["1", "2", "3", "4", "5"] if fft else ["1", "2", "3", "4"]:
            print("Invalid input. Please enter a number between 1 and 5.")
            continue

        if mode == "1":
            print("Mode 1: Plot Specific Channels")
            choice = input("Type the channel names to plot (comma-separated, available option: Fp1, Fp2, C3, C4, T5, T6, O1, O2): ")
            try:
                chs = [ch.strip() for ch in choice.split(",")]
                if any(ch not in channel_names for ch in chs):
                    raise ValueError
            except ValueError:
                print("Invalid input. Please enter valid channel names.")
                continue
            if not fft_:
                print(f"Plotting scalp EEG for channels {chs}")
                output_scalp = CONFIG_PATHS['visualization_output']['scalp_path'] + file_name + '_ch_' + '_'.join(map(str, chs)) + '.png'
                plot_multichannel_scalp(eeg, timestamps, markers, channels_to_plot=chs, all_channels=channel_names, mode="stacked", save_path=output_scalp)
            else:
                print(f"Plotting FFT for channels {chs}")
                #plot_fft(np.fft.fft(eeg[:, channel_idxs], axis=0), freqs=np.fft.fftfreq(eeg.shape[0], d=(timestamps[1]-timestamps[0])), channel_indices=channel_idxs)
                print("fft shape:", eeg.shape)

        elif mode == "2":
            print("Mode 2: Plot All Channels")
            output_scalp = CONFIG_PATHS['visualization_output']['scalp_path'] + file_name + '_all_channels.png'
            plot_multichannel_scalp(eeg, timestamps, markers, channels_to_plot=channel_names, all_channels=channel_names, mode="stacked", save_path=output_scalp)
        
        elif mode == "3":
            print("Mode 3: Plot All Channels Overlayed")
            output_scalp = CONFIG_PATHS['visualization_output']['scalp_path'] + file_name + '_overlay.png'
            plot_multichannel_scalp(eeg, timestamps, markers, channels_to_plot=channel_names, all_channels=channel_names, mode="overlay", save_path=output_scalp)
        
        elif mode == "4" and fft_:
            print("Mode 4: Plot Average Spectrum")
            plot_fft(np.fft.fft(eeg, axis=0).mean(axis=1), freqs=np.fft.fftfreq(eeg.shape[0], d=(timestamps[1]-timestamps[0])), channel_indices="Average")
        
        elif mode == "5" if fft_ else "4":
            print("Go Back")
            break

        else:
            print("Invalid input. Please enter a number between 1 and 4.")

def ear_menu(eeg, acc, channel_names, participant_name):
    print("\n--------------------------------------------------")
    print("\tYou have selected to plot ear data")
    print("--------------------------------------------------\n")
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Plot Specific Channel")
        print("\t2) Plot All Channels")
        print("\t3) Plot All Channels Overlayed")
        print("\t4) Go Back")

        mode = input("\nChoose a mode: ")
        if mode not in ["1", "2", "3", "4"]:
            print("Invalid input. Please enter a number between 1 and 4.")
            continue

        if mode == "1":
            print("Mode 1: Plot Specific Channels")
            while True:
                channels = input("Type the channel names to plot (e0-e2 (T), e1-e3 (B), e0-e1 (L), e2-e3 (R)): ")
                try:
                    channels = [name.strip() for name in channels.split(",")]
                    if any(ch not in channel_names for ch in channels):
                        raise ValueError
                except ValueError:
                    print("Invalid input. Please enter valid channel names.")
                    continue
                print(f"Plotting ear EEG for channels {channels}")
                fs=250
                output_ear = CONFIG_PATHS['visualization_output']['ear_path'] + participant_name + '_ch_' + '_'.join(map(str, channels)) + '.png'
                plot_eeg_ear(eeg=eeg, 
                            fs=fs, 
                            channels_to_plot = channels,
                            all_channels = channel_names,
                            save_path=output_ear, 
                            mode="stacked")
                break       
        elif mode == "2":
            print("Mode 2: Plot All Channels")
            fs=250
            output_ear = CONFIG_PATHS['visualization_output']['ear_path'] + participant_name + '_all_channels.png'
            plot_eeg_ear(eeg=eeg, 
                         fs=fs, 
                         channels_to_plot = channel_names,
                         all_channels = channel_names,
                         save_path=output_ear,
                         mode="stacked")
        elif mode == "3":
            print("Mode 3: Plot All Channels Overlayed")
            fs=250
            output_ear = CONFIG_PATHS['visualization_output']['ear_path'] + participant_name + '_overlay.png'
            plot_eeg_ear(eeg=eeg, 
                         fs=fs, 
                         channels_to_plot = channel_names,
                         all_channels = channel_names,
                         save_path=output_ear, 
                         mode="overlay")
        elif mode == "4":
            print("Mode 4: Go Back")
            break
        else:
            print("Invalid input. Please enter a number between 1 and 4.")
    
def dataset_segments_menu():
    print("\n--------------------------------------------------")
    print("\tYou have selected to plot dataset segments")
    print("--------------------------------------------------\n")
    while True:
        print("\nType the name of the dataset:\n")
        dataset_name = input("Dataset name (e.g., preprocess_sub01_t1_d1_raw): ")
        participant_num = re.search(r"sub(\d+)", dataset_name).group(1)
        dataset_path = CONFIG_PATHS['dataset_segments'] + 'sub' + participant_num + '/' + dataset_name + '.npz'
        if not os.path.exists(dataset_path):
            print(f"File not found. Please check the dataset name and try again.")
            continue

        print("\nType the number of the segment to plot (available options: 50, 51, 1, 2, 200):\n")
        segment_number = input("Segment number: ")
    
        if segment_number not in ["50", "51", "1", "2", "200"]:
            print("Invalid input. Please enter a valid segment number (50, 51, 1, 2, 200).")
            continue

        data = np.load(dataset_path, allow_pickle=True)
        type_dataset = data['type']
        if type_dataset == "ear":
            plot_segment_data(data, segment_number, dataset_name, type_dataset)
        else:
            plot_segment_data(data, segment_number, dataset_name, type_dataset)
        break