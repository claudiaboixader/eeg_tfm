from config import CONFIG_PATHS

CONFIG_PREPROCESSING_old = {
    # required info
    "dataset_path": CONFIG_PATHS['preprocessing'] + 'sub02/filt_sub02_t1_d1_raw.npz',

    # optional info. Use None if you want to skip it
    "save_path": CONFIG_PATHS['preprocessing'] + 'sub02/std_final_eyes_sub02_t1_d1_raw.npz',
    # filter labels
    "labels_to_keep": ["eyes_open", "eyes_close"], 
    "remove_short_trials": True, # discard samples which are shorter than expected (maybe due to error while recording)
    "discard_init_time": True,

    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    "total_stim_time": {
        "eyes_open": 6,
        "eyes_close": 6
    },
    "discarded_time": {
        "eyes_open": 1,
        "eyes_close": 1
    },

    "check_amplitude": True,
    "channels_to_check": {
        "ear": [0,3],
        "scalp": [0,1,2,3,4,5,6,7]
    },

    "average_reference": False,

    "standarize": True,

    # create spectogram images from each labeled sample
    "spectogram": False
}

CONFIG_PREPROCESSING = {
    # required info
    "dataset_path": CONFIG_PATHS['preprocessing'] + 'sub01/filt_sub01_t1_d1_raw.npz',

    # optional info. Use None if you want to skip it
    "save_path": CONFIG_PATHS['preprocessing'] + 'sub01/mi_filt_sub01_t1_d1_raw.npz',

    # filter labels
    "labels_to_keep": ["left", "right"],
    "remove_short_trials": True, # discard samples which are shorter than expected (maybe due to error while recording)
    "discard_init_time": True,
    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    # Specific timing for each type of trial (in seconds)
    "total_stim_time": {
        "left": 4,
        "right": 4
    },
    "discarded_time": {
        "left": 1,
        "right": 1
    },

    "check_amplitude": True,
    "channels_to_check": {
        "ear": [0,3],
        "scalp": [0,1,2,3,4,5,6,7]
    },

    "exclude_block": 1,

    "average_reference": False,

    "standarize": True,

    # create spectogram images from each labeled sample
    "spectogram": False
}


CONFIG_PREPROCESSING_old = {
    # required info
    "dataset_path": CONFIG_PATHS['preprocessing'] + 'sub02/filt_sub02_t1_d1_ear.npz',

    # optional info. Use None if you want to skip it
    "save_path": CONFIG_PATHS['preprocessing'] + 'sub02/mi_filt_sub02_t1_d1_ear.npz',

    # filter labels
    "labels_to_keep": ["left", "right", "rest"],
    "rest_short": True,
    "rest_long": False, 
    "remove_short_trials": True, # discard samples which are shorter than expected (maybe due to error while recording)
    "discard_init_time": True,
    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    # Specific timing for each type of trial (in seconds)
    "total_stim_time": {
        "left": 4,
        "right": 4,
        "rest": 2 # or 25 depending on what you kept!
    },
    "discarded_time": {
        "left": 1,
        "right": 1,
        "rest": 0  # Maybe you don't want to lose the beginning of rest trials
    },

    # separate movement vs non movement trials 

    # create spectogram images from each labeled sample
    "spectogram": False
}
