CONFIG_PREPROCESSING = {
    # required info
    "dataset_path": "data/dataset/preprocess_sub00_t1_test_filtered.npz",

    # optional info. Use None if you want to skip it
    "save_path": "data/processed/preprocess_sub00_t1_test.npz",

    # filter labels
    "labels_to_keep": ["left", "right"], 

    # discard init time from each sample
    # if you want to standarize the duration, 
    # set discarded_time = 0 and total_stim_time to the total duration
    # standarization is done by discrding init miliseconds
    "discarded_time": None,
    "total_stim_time": None
}

CONFIG_PREPROCESSING__pre_label = {
    # required info
    "dataset_path": "data/raw/scalp/sub00_t1_test.xdf",

    # optional info. Use None if you want to skip it
    "save_path": "data/processed/sub00_filtered_mi.npz",

    # filter labels
    "labels_to_keep": ["right", "left"], 

    # discard init time from each sample
    "discarded_time": 1,
    "target_duration": 4
}