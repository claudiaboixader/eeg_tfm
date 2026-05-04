CONFIG_PREPROCESSING = {
    # required info
    "dataset_path": "data/dataset/sub03/spectogram_sub03_t1_d1_raw.npz",

    # optional info. Use None if you want to skip it
    "save_path": "data/sampled/sub03/preprocess_sub03_t1_d1_raw.npz",

    # filter labels
    "labels_to_keep": ["left", "right"], 

    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    "discarded_time": 1,
    "total_stim_time": 4
}
