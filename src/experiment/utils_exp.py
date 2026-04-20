import csv
import datetime
import random
from psychopy import core, event
from psychopy.sound import Sound


# CSV HANDLING
def create_csv(config, participant_id):
    filename = f"{config['paths']['csv_folder']}/{participant_id}.csv"
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['block', 'trial', 'stimulus', 'marker', 'timestamp'])

    return filename


def append_csv(filename, block, trial, stimulus, marker):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([block, trial, stimulus, marker, timestamp])

# CONTROL
def check_escape(win):
    if 'escape' in event.getKeys():
        win.close()
        core.quit()

def wait(config, key, win):
    """
    Generic wait using config timing values
    """
    duration = config["timing"][key]

    timer = core.Clock()
    while timer.getTime() < duration:
        check_escape(win)

def countdown(config, win, text_stim):
    duration = config["timing"]["rest_time"]
    timer = core.CountdownTimer(duration)
    while timer.getTime() > 0:
        check_escape(win)
        remaining = int(timer.getTime()) + 1
        text_stim.text = f"Rest for {remaining} seconds"
        text_stim.draw()
        win.flip()

        core.wait(0.05)

# SOUND
def init_sounds(config):
    return {
        "open": Sound(value=config["audio"]["open"], secs=config["audio"]["duration"]),
        "close": Sound(value=config["audio"]["close"], secs=config["audio"]["duration"]),
        "change": Sound(value=config["audio"]["change"], secs=config["audio"]["duration"]),
    }


# MARKERS
def send_marker(outlet, marker):
    outlet.push_sample([marker])


# TRIAL GENERATION
def generate_trials(config):
    n_trials = config["experiment"]["n_trials"]
    trials = ['left'] * (n_trials // 2) + ['right'] * (n_trials // 2)
    random.shuffle(trials)

    return trials

# EYES SEQUENCE
def run_eyes_sequence(config, win, stimuli, outlet, csv_file):
    sounds = init_sounds(config)
    eyes_map = {
        "open": {
            "stim": stimuli["eyes_open"],
            "marker": config["markers"]["eyes_open"],
            "sound": config["audio"]["open"]
        },
        "close": {
            "stim": stimuli["eyes_close"],
            "marker": config["markers"]["eyes_close"],
            "sound":config["audio"]["close"]
        }
    }
    for state in config["eyes"]["sequence"]:
        check_escape(win)
        eyes_map[state]["stim"].draw()
        sounds[state].play()
        win.flip()

        marker = eyes_map[state]["marker"]
        send_marker(outlet, marker)
        
        append_csv(
            csv_file,
            block=0, # since it will be only one block at the beggining, we can set it to 0 
            trial="eyes",
            stimulus=state,
            marker=marker
        )

        wait(config, "eyes_time", win)