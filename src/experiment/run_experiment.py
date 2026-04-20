import warnings
from psychopy import visual, core
from src.experiment.config_exp import CONFIG
from src.experiment.utils_exp import *
from pylsl import StreamInfo, StreamOutlet
warnings.filterwarnings("ignore")


def experiment_menu():
    print("\n--------------------------------------------------")
    print("\tRunning Experiment")
    print("--------------------------------------------------\n")
    # Path to your files
    while True:
        participant_id = input("Type the participant ID sub<subject_number>_t<trail_number>_d<day_number> (e.g., sub01_t1_d1): ")
        
        parts = participant_id.split("_")
        if len(parts) != 3:
            print("Invalid format. Use subXX_tX_dX")
        else:
            run(participant_id)
            break


def run(participant_id):
    # create window
    win = visual.Window(size=(1000, 700),
                    fullscr=False,
                    color='black',
                    units='height')
    # init stimuli and output csv with labels
    sounds = init_sounds(CONFIG)
    stimuli = {
        "fixation": visual.TextStim(win, text="+", color="white", height=0.2),
        "rest": visual.TextStim(win, text="Rest", color="white", height=0.1),
        "left": visual.TextStim(win, text="←", color="white", height=0.2),
        "right": visual.TextStim(win, text="→", color="white", height=0.2),
        "eyes_open": visual.TextStim(win, text="Eyes open", height=0.1, color="white"),
        "eyes_close": visual.TextStim(win, text="Eyes closed", height=0.1, color="white"),
        "start": visual.TextStim(win, text="Press SPACE to start\n(ESC to quit)", height=0.1, color="white"),
        "finish": visual.TextStim(win, text="Experiment finished!\nThank you for participating.", height=0.1, color="white")
    }
    csv_file_name = create_csv(CONFIG, participant_id=participant_id)
    
    # generate trials
    trials = generate_trials(CONFIG)
    # init LSL outlet for markers
    info = StreamInfo('Markers', 'Markers', 1, 0, 'int32', 'arrow_markers_v1')
    outlet = StreamOutlet(info)

    stimuli["start"].draw()
    win.flip()

    keys = event.waitKeys(keyList=['space', 'escape'])

    marker = CONFIG["markers"]["start_finish"]
    send_marker(outlet, marker)
    append_csv(
        csv_file_name,
        0,
        "start",
        "start",
        CONFIG["markers"]["start_finish"]
    )
    if 'escape' in keys:
        win.close()
        core.quit()

    stimuli["fixation"].draw()
    sounds["change"].play()
    win.flip()
    wait(CONFIG, "fixation_time", win)

    # run eyes sequence
    run_eyes_sequence(CONFIG, win, stimuli, outlet, csv_file_name)

    # experiment loop
    for block in range(CONFIG["experiment"]["n_blocks"]):
        for trial, direction in enumerate(trials):
            check_escape(win)

            stimuli["fixation"].draw()
            sounds["change"].play()
            win.flip()
            send_marker(outlet, CONFIG["markers"]["rest"])
            append_csv(
                csv_file_name,
                block,
                trial,
                "rest",
                CONFIG["markers"]["rest"]
            )
            wait(CONFIG, "fixation_time", win)

            stimuli[direction].draw()
            sounds["change"].play()
            win.flip()
            send_marker(outlet, CONFIG["markers"][direction])
            append_csv(
                csv_file_name,
                block,
                trial,
                direction,
                CONFIG["markers"][direction]
            )
            wait(CONFIG, "stim_time", win)

        # rest period
        if block < CONFIG["experiment"]["n_blocks"] - 1:
            sounds["change"].play()
            send_marker(outlet, CONFIG["markers"]["rest"])
            append_csv(
                csv_file_name,
                0,
                "rest",
                "rest",
                CONFIG["markers"]["rest"]
            )
            countdown(CONFIG, win, stimuli["rest"])

    # end experiment
    stimuli["finish"].draw()
    win.flip()
    marker = CONFIG["markers"]["start_finish"]
    send_marker(outlet, marker)
    append_csv(
        csv_file_name,
        0,
        "end",
        "end",
        CONFIG["markers"]["start_finish"]
    )
    win.close()
    core.quit() 