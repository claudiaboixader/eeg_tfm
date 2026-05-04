import warnings
import os
from config import CONFIG_PATHS
import src.preprocessing.run_preprocessing as run_preprocessing
import src.preprocessing.run_dataset_builder as run_dataset_builder
import src.experiment.run_experiment as run_experiment
import src.visualization.run_plots as run_plots
from src.utils.validate_edf import load_edf
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    print("\n--------------------------------------------------")
    print("\tTFM - Clàudia Boixader")
    print("--------------------------------------------------\n")
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Run Experiment")
        print("\t2) Plot Data")
        print("\t3) Create Dataset (from exp raw scalp/ear data, create labeled dataset with samples cropped/aligned)")
        print("\t4) Preprocess Data (create your custom dataset by modifying config_preprocessing.py)")
        print("\t5) Validate Data")
        print("\t6) Exit")
        mode = input("\nChoose a mode: ")

        if mode not in ["1", "2", "3", "4", "5", "6"]:
            print("Invalid input. Please enter a number between 1 and 6.")
            continue

        if mode == "1":
            print("Mode 1: Run Experiment")
            run_experiment.experiment_menu()

        elif mode == "2":
            print("Mode 2: Visualize Data")
            run_plots.visualization_menu()

        elif mode == "3":
            print("Mode 3: Create Dataset")
            #run_dataset_builder.align_ear_scalp()
            run_dataset_builder.dataset_builder_menu()   

        elif mode == "4":
            print("Mode 4: Preprocess Data")
            run_preprocessing.preprocessing_menu()

        elif mode == "5":
            print("Mode 5: Validate data")
            while True:
                file_path = input("Type the file name of the EDF file from data/raw/ear/ to validate (e.g., sub01_t1_d1): ")
                ear_path = os.path.join(CONFIG_PATHS['validate_edf_path'], file_path) + ".edf"
                if not os.path.exists(ear_path):
                    print("File not found. Please check the path and try again.")
                else:
                    break
            load_edf(ear_path, show_r2=True)
            pass
            
        elif mode == "6":
            print("Mode 6: Exit")
            print("Exiting the program. Goodbye!")
            exit()
        else:
            print("Invalid input. Please enter a number between 1 and 6.")