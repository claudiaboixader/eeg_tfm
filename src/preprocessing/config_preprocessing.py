from config import CONFIG_PATHS

CONFIG_PREPROCESSING_fail = {
    # required info
    "dataset_path": CONFIG_PATHS['preprocessing'] + 'sub01/filt_sub01_t1_d1_ear.npz',

    # optional info. Use None if you want to skip it
    "save_path": CONFIG_PATHS['preprocessing'] + 'sub01/eyes_filt_sub01_t1_d1_ear.npz',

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

    
    # separate movement vs non movement trials 

    # create spectogram images from each labeled sample
    "spectogram": False
}

CONFIG_PREPROCESSING = {
    # required info
    "dataset_path": CONFIG_PATHS['preprocessing'] + 'sub02/filt_sub02_t1_d1_raw.npz',

    # optional info. Use None if you want to skip it
    "save_path": CONFIG_PATHS['preprocessing'] + 'sub02/eyes_filt_sub02_t1_d3_raw.npz',

    # filter labels
    "labels_to_keep": ["eyes_open", "eyes_close"], 
    "remove_short_trials": True, # discard samples which are shorter than expected (maybe due to error while recording)


    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    "discarded_time": 1,
    "total_stim_time": 6,

    
    # separate movement vs non movement trials 

    # create spectogram images from each labeled sample
    "spectogram": False
}

CONFIG_PREPROCESSING_old = {
    # required info
    "dataset_path": CONFIG_PATHS['preprocessing'] + 'sub06/filt_sub06_t1_d1_ear.npz',

    # optional info. Use None if you want to skip it
    "save_path": CONFIG_PATHS['preprocessing'] + 'sub06/preprocess_filt_sub06_t1_d1_ear.npz',

    # filter labels
    "labels_to_keep": ["left", "right"], 
    "remove_short_trials": True, # discard samples which are shorter than expected (maybe due to error while recording)


    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    "discarded_time": 1,
    "total_stim_time": 4,

    
    # separate movement vs non movement trials 

    # create spectogram images from each labeled sample
    "spectogram": False
}
