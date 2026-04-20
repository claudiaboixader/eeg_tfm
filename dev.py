from matplotlib import pyplot as plt

from src.visualization.load_plot_data import edf_to_numpy, plot_multichannel_scalp, plot_fft, xdf_to_numpy
import numpy as np

# ---- Load data ----
participant_id = "sub00_filtered_mi"
dataset = f"data/processed/{participant_id}.npz"

data = np.load(dataset, allow_pickle=True)
print(data.files)
X = data["X"]
y = data["y"]

# print dataset information
print(f"Dataset: {dataset}")  
# channels, timestamps, samples  
print(f"Sample {0}: Channels: {X[0].shape}")
print(f"X shape: {X.shape}") 
print(f"y shape: {y.shape}")
print(f"Unique labels / samples per label: {np.unique(y, return_counts=True)}")
#print(f"Duration of each sample: {X.shape[1] / 250} seconds")
