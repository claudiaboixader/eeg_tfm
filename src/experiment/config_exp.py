CONFIG = {
    "timing": {
        "fixation_time": 2, # 2
        "stim_time": 5, # 5
        "rest_time": 10, # 45
        "eyes_time": 7 # 7
    },

    "experiment": {
        "n_trials": 10, # better if it is even, 30
        "n_blocks": 2 # 3
    },

    "eyes": {
        "sequence": ["open", "close", "open", "close", "open"]
    },

    "markers": {
        "eyes_open": 50,
        "eyes_close": 51,
        "start_finish": 100,
        "left": 1,
        "right": 2,
        "rest": 200
    },

    "audio": {
        "open": 800,
        "close": 400,
        "change": 600,
        "duration": 0.3
    },

    "paths": {
        "csv_folder": "output/experiment_labels"
    },

    "type_series": ["raw", "filtered"]

}