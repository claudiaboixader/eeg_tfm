
from src.visualization.load_plot_data import edf_to_numpy, plot_multichannel_scalp, xdf_to_numpy

def visualization_menu():
    print("\n--------------------------------------------------")
    print("\tVisualizations Menu")
    print("--------------------------------------------------\n")
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Plot Scalp Data\n\t2) Plot Ear Data")
        print("\t3) Both \n\t4) Go Back")
        mode = input("\nChoose a mode: ")

        if mode not in ["1", "2", "3", "4"]:
            print("Invalid input. Please enter a number between 1 and 5.")
            continue

        if mode == "4":
            print("Mode 4: Go Back")
            break

        participant_id = input("Type the participant ID sub<subject_number>_t<trail_number>_d<day_number> (e.g., sub01_t1_d1): ")
        
        parts = participant_id.split("_")
        if len(parts) != 3:
            print("Invalid format. Use subXX_tX_dX")
            continue

        # define paths
        scalp_path = f"data/raw/{participant_id}.xdf"
        ear_path = f"data/raw/{participant_id}.edf"
        eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers = xdf_to_numpy(xdf_file=scalp_path)
        # eeg_1 = edf_to_numpy(edf_file=ear_path)

        if mode == "1":
            print("Mode 1: Plot Scalp Data")
            scalp_menu(eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers)
        elif mode == "2":
            print("Mode 2: Plot Ear Data")
            # ear_menu(eeg_1)
        elif mode == "3":
            print("Mode 3: Plot Both")
        else:
            print("Invalid input. Please enter a number between 1 and 4.")

def scalp_menu(eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers):
    print("\n--------------------------------------------------")
    print("\tVisualizations Menu")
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
            raw_filtered_menu(eeg_1, eeg_1_ts, markers)
        elif mode == "2":
            print("Mode 2: Plot Filtered Data")
            raw_filtered_menu(eeg_2, eeg_2_ts, markers)
        elif mode == "3":
            print("Mode 3: FFT Analysis")
        elif mode == "4":
            print("Mode 4: Go Back")
            break
        else:
            print("Invalid input. Please enter a number between 1 and 4.")
    
def raw_filtered_menu(eeg, timestamps, markers):
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Plot Specific Channel")
        print("\t2) Plot All Channels")
        print("\t3) Plot All Channels Overlayed")
        print("\t4) Go Back")
        mode = input("\nChoose a mode: ")

        if mode not in ["1", "2", "3", "4"]:
            print("Invalid input. Please enter a number between 1 and 5.")
            continue

        if mode == "1":
            print("Mode 1: Plot Specific Channels")
            channel_idxs = input("Type the channel indeces to plot (comma-separated, e.g., 0,2,4): ")
            try:
                channel_idxs = [int(idx.strip()) for idx in channel_idxs.split(",")]
                if any(idx < 0 or idx > 7 for idx in channel_idxs):
                    raise ValueError
            except ValueError:
                print("Invalid input. Please enter valid channel indices between 0 and 7.")
                continue
            print(f"Plotting scalp EEG for channels {channel_idxs}")
            plot_multichannel_scalp(eeg, timestamps, markers, channel_idxs)
            
        elif mode == "2":
            print("Mode 2: Plot All Channels")
            plot_multichannel_scalp(eeg, timestamps, markers, [i for i in range(eeg.shape[1])])
        
        elif mode == "3":
            print("Mode 3: Plot All Channels Overlayed")
            print(f"Plotting scalp EEG for all channels overlayed...")

        elif mode == "4":
            print("Mode 4: Go Back")
            break

        else:
            print("Invalid input. Please enter a number between 1 and 4.")


def ear_menu():
    print("placement for ear menu")
