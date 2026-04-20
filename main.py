import warnings
import src.models.run_models as run_models
import src.preprocessing.run_preprocessing as run_preprocessing
import src.segmentation.run_dataset_builder as run_dataset_builder
import src.segmentation.preprocessing as run_all_preprocessing
import src.experiment.run_experiment as run_experiment
import src.visualization.run_plots as run_plots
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
        print("\t5) Train Model")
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
            #run_dataset_builder.dataset_builder_menu()   
            run_all_preprocessing.dataset_builder_menu()

        elif mode == "4":
            print("Mode 4: Preprocess Data")
            run_preprocessing.preprocessing_menu()

        elif mode == "5":
            print("Mode 5: Train Model")
            run_models.models_menu()
            
        elif mode == "6":
            print("Mode 6: Exit")
            print("Exiting the program. Goodbye!")
            exit()
        else:
            print("Invalid input. Please enter a number between 1 and 6.")