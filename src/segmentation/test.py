from preprocess_scalp_eeg import crop_window_scalp, crop_window_ear
from visualization.load_plot_data import xdf_to_numpy, plot_eeg_with_markers_xdf, edf_to_numpy, plot_eeg_edf


# Path to your files
participant_id = "test_markers"
xdf_file = f"C:/Users/Claudia Boixader/Desktop/eeg/data/{participant_id}.xdf"
edf_file = r"C:\Users\Claudia Boixader\Desktop\eeg\data\0206.edf"
channel_idx = 0

# read data from xdf file
eeg_1, eeg_2, eeg_3, eeg_1_ts, eeg_2_ts, eeg_3_ts, markers = xdf_to_numpy(xdf_file=xdf_file)

# crop a window
start_time = 4
window_size = 5 # eeg_1.shape[0]
# crop window needs seconds as units
cropped, cropped_ts, markers_shifted = crop_window_scalp(eeg=eeg_1, ts=eeg_1_ts, markers=markers,start_time=start_time, window_size=window_size)

plot_eeg_with_markers_xdf(eeg=cropped, timestamps=cropped_ts, markers=markers_shifted, channel_index=channel_idx, save_path=f"output/plots/scalp_{participant_id}_c{channel_idx}_{start_time}_{window_size}.png")