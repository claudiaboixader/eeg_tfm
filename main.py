import warnings
import src.experiment.run_experiment as run_experiment

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    print("\n--------------------------------------------------")
    print("\tTFM - Claudia Boixader")
    print("--------------------------------------------------\n")
    while True:
        print("\nType the number of the mode to be executed:\n")
        print("\t1) Run Experiment\n\t2) Plot Data")
        print("\t3) Create Dataset \n\t4) Preprocess Data")
        print("\t5) Exit")
        mode = input("\nChoose a mode: ")
        if mode == "1":
            print("Mode 1: Run Experiment")
            run_experiment.experiment_menu()
        elif mode == "2":
            print("Mode 2: Plot Data")
        elif mode == "3":
            print("Mode 3: Create Dataset")
        elif mode == "4":
            print("Mode 4: Preprocess Data")
        elif mode == "5":
            print("Mode 5: Exit")
            print("Exiting the program. Goodbye!")
            exit()
        else:
            print("Invalid input. Please enter a number between 1 and 6.")