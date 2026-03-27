CONFIG = {
    "timing": {
        "fixation_time": 2, # 2
        "stim_time": 5, # 5
        "rest_time": 10, # 45
        "eyes_time": 7 # 7
    },

    "experiment": {
        "n_trials": 4, # better if it is even, 30
        "n_blocks": 2 # 3
    },

    "eyes": {
        "sequence": ["open", "close", "open", "close", "open"],
        "duration": 7
    },

    "markers": {
        "eyes_open": 50,
        "eyes_close": 51,
        "start": 100,
        "left": 1,
        "right": 2,
        "rest": 200
    },

    "channels": {
        "eeg_idx": 0
    },

    "paths": {
        "csv_folder": "output/experiment_labels"
    },

    "audio": {
        "open": 800,
        "close": 400,
        "change": 600,
        "duration": 0.3
    }
}