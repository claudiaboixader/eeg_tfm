from config import CONFIG_PATHS

CONFIG_PREPROCESSING = {
    # required info
    "dataset_path": CONFIG_PATHS['preprocessing'] + 'sub02/sub02_t1_d1_filtered.npz',

    # optional info. Use None if you want to skip it
    "save_path": CONFIG_PATHS['preprocessing'] + 'sub02/preprocess_sub02_t1_d1_filtered.npz',

    # filter labels
    "labels_to_keep": ["left", "right"], 

    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    "discarded_time": 1,
    "total_stim_time": 4,

    # discard samples which are shorter than expected (maybe due to error while recording)

    # separate movement vs non movement trials 

    # create spectogram images from each labeled sample
    "spectogram": True
}