# %% Imports
# Standard library
import os
import numpy as np 
import ast

# Third-party libraries
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from matplotlib.patches import Rectangle
import matplotlib as mpl

from config.parameters import *
plot_config = PlotConfig()

import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import datetime as dt

import scipy as scp

from src.signal_functions import (
    SigFilt_HP,
    SigFilt_LP,
    CMremover
)

from src.utils import LinFit, pltHist, files_list_creator

from src.spectrogram_analysis import (
    spectrogram_resolution, 
    NFFTselector, 
    spectrogram_analysis_nfft, 
    PSDpeak_finder, 
    PSDcut, 
    PSD_CenterMass
)

import h5py 

from src.signal_functions import SigCut, SignalDecay

SCRIPT_NAME = "4_Note_spectrogram.py"

# %% Load KVP picks
csv_path = os.path.join(".","data_example","2024_01_13_07h58m34s_HDAS_SAFE_DASWhaleCalls_example_selectedKVPpicks.csv")
KVP_selected_picks = pd.read_csv(csv_path,sep=";",comment="#")

print("\n=== KVP SELECTED PICKS ===")
print(
    f"Loaded file:       {csv_path}"
)
print(
    f"Number of picks:    {len(KVP_selected_picks)}"
)

print(f"Number of clusters: {KVP_selected_picks['cluster_id'].nunique()}")
picks_per_cluster = (
    KVP_selected_picks
    .groupby("cluster_id")
    .size()
)
print(
    f"Picks/cluster:      "
    f"[{picks_per_cluster.min()},{picks_per_cluster.max()}] "
    f"(median = {picks_per_cluster.median():.0f})"
)

# %% Inspect a cluster:
def read_h5(path):
    with h5py.File(path, "r") as f:
        result = {
            "data": f["data"][:],
            "fs": float(f.attrs["sampling_frequency"]),
            "dx": float(f.attrs["spatial_sampling"]),
            "unix_time_start": float(f.attrs["unix_time_start"]),
            "distance_start": float(f.attrs["distance_start"]),
            "channel_start": int(f.attrs["distance_start"])/float(f.attrs["spatial_sampling"]),
            "channel_end": int(f.attrs["distance_end"])/float(f.attrs["spatial_sampling"]),
        }

    return result

all_h5_paths = files_list_creator(folder=input_dir, filesList_extension=".h5")
path_by_name = {
    os.path.basename(p): p
    for p in all_h5_paths
}

cluster_id = 2
KVP_selected_picks_cluster = KVP_selected_picks[KVP_selected_picks['cluster_id'] == 2].copy()
selected_filenames = KVP_selected_picks_cluster["Filename"].unique()
file_order = []
for name in selected_filenames:
    if name not in path_by_name:
        raise FileNotFoundError(f"HDF5 file not found: {name}")
    with h5py.File(path_by_name[name], "r") as f:
        file_order.append((name, float(f.attrs["unix_time_start"])))
file_order.sort(key=lambda item: item[1])
selected_ordered_names = [name for name, _ in file_order]

# Reference acquisition metadata (first file) for plots and global time axis
ref_meta = read_h5(path_by_name[selected_ordered_names[0]])
fs = ref_meta["fs"]
dx = ref_meta["dx"]
distance_start = ref_meta["distance_start"]
unix_time_start = ref_meta["unix_time_start"]
original_channel_start = ref_meta["channel_start"]
original_channel_end = ref_meta["channel_end"]
n_channels = ref_meta["data"].shape[0]
del ref_meta

array_indices = np.arange(n_channels, dtype=int)
channel_indices = original_channel_start + array_indices
distance = distance_start + array_indices * dx

# Concatenate selected HDF5 data
data_filt = np.concatenate(
    [read_h5(path_by_name[n])["data"] for n in selected_ordered_names],
    axis=1,
)
# Apply filtering
data_filt = SigFilt_HP(data_filt, fs, nfilt, fmin_filt)
data_filt = SigFilt_LP(data_filt, fs, nfilt, fmax_filt)
data_filt, _ = CMremover(data_filt)
# Time and distance axes
n_time = data_filt.shape[1]
dt = 1.0 / fs

unix_time = (np.arange(n_time) * dt) + unix_time_start
time_rel = unix_time - unix_time_start

# %% REPRESENTING THE DATA
vmin, vmax = -0.5, 1
extent = [
    time_rel[0],
    time_rel[-1],
    distance[0] * 1e-3,
    distance[-1] * 1e-3,
]

# Selected cluster picks
t_pick = KVP_selected_picks_cluster["unix_time"] - unix_time_start
d_pick = KVP_selected_picks_cluster["Distance_km"]

# Figure
fig, ax = plt.subplots(figsize=(14, 6))

im = ax.imshow(
    data_filt,
    aspect="auto",
    cmap="jet",
    origin="lower",
    vmin=vmin,
    vmax=vmax,
    extent=extent,
)

# Plot selected picks
color = "red"

ax.scatter(
    t_pick,
    d_pick,
    s=15,
    marker=".",
    color=color,
    alpha=0.9,
    zorder=5,
)

# Bounding box of the selected cluster
t_lo, t_hi = t_pick.min(), t_pick.max()
d_lo, d_hi = d_pick.min(), d_pick.max()

bbox = Rectangle(
    (t_lo, d_lo),
    max(t_hi - t_lo, 1.0 / fs),
    max(d_hi - d_lo, 1e-6),
    fill=False,
    edgecolor=color,
    linewidth=plot_config.linewidth,
    zorder=6,
)

ax.add_patch(bbox)

ax.text(
    t_lo,
    d_hi,
    f"{cluster_id}",
    color=color,
    fontsize=plot_config.legend_size,
    fontweight="bold",
    va="bottom",
    ha="left",
    zorder=7,
)

# Labels and title
ax.set_xlabel(
    "Time from first HDF5 of chunk [s]",
    fontsize=plot_config.label_size,
)

ax.set_ylabel(
    "Distance along the cable [km]",
    fontsize=plot_config.label_size,
)

ax.set_title(
    f"{len(KVP_selected_picks_cluster)} picks in cluster {cluster_id}",
    fontsize=plot_config.title_size,
)

ax.tick_params(
    axis="both",
    labelsize=plot_config.tick_size,
)

# Grid
ax.grid(
    True,
    linewidth=plot_config.grid_width,
    alpha=plot_config.grid_alpha,
)

# Colorbar
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label(
    r"Nanostrain (n$\epsilon$)",
    fontsize=plot_config.label_size,
)
cbar.ax.tick_params(labelsize=plot_config.tick_size)

# Keep the full temporal and spatial extent of the selected HDF5 files
ax.set_xlim(extent[0], extent[1])
ax.set_ylim(extent[2], extent[3])

fig.tight_layout()
plt.show()

# %% EXTRACTING SIGNAL WINDOWS (ONE PER CHANNEL)
Stack_Tw = 1.5  # seconds
Stack_Tw_before = 0.3  # seconds

n_samples = int(round(Stack_Tw * fs)) + 1
n_before = int(round(Stack_Tw_before * fs))
cluster_picks = KVP_selected_picks_cluster.sort_values("Channel")
signal_rows = []
signal_channels = []
for _, row in cluster_picks.iterrows():
    channel = int(row["Channel"])
    channel_idx = channel - int(original_channel_start)
    if not 0 <= channel_idx < data_filt.shape[0]:
        raise IndexError(
            f"Channel {channel} maps to invalid array index {channel_idx}"
        )
    t_pick = row["unix_time"] - unix_time_start
    pick_idx = int(round(t_pick * fs))
    idx_start = pick_idx - n_before
    idx_end = idx_start + n_samples
    if idx_start < 0 or idx_end > data_filt.shape[1]:
        raise ValueError(
            f"Incomplete window for channel {channel}"
        )
    signal = data_filt[channel_idx, idx_start:idx_end]
    signal_rows.append(signal)
    signal_channels.append(channel)

signal_matrix = np.vstack(signal_rows)
signal_channels = np.asarray(signal_channels)
signal_t = np.arange(n_samples) / fs - Stack_Tw_before
print(f"Extracted signals: {signal_matrix.shape}")
print(f"Number of channels: {len(signal_channels)}")
print(f"Signal duration: {signal_t[-1]:.4f} s")
print(f"Sampling frequency: {fs} Hz")

# %% WIGGLE PLOT WITH SIGNAL ENVELOPE
fig, ax = plt.subplots(figsize=(12, 9))
# Time axis
t = signal_t
# Vertical channel positions
y_positions = np.arange(len(signal_channels))
# Plot configuration
scale = 0.4  # Relative amplitude scaling
color_trace = "black"
color_envelope = "steelblue"

for i, channel in enumerate(signal_channels):
    # Original signal
    trace = signal_matrix[i, :]
    # Normalize each trace independently
    max_amp = np.max(np.abs(trace))
    if max_amp == 0:
        continue
    trace_norm = trace / max_amp
    # Envelope using Hilbert transform
    envelope = np.abs(scp.signal.hilbert(trace_norm))
    # Plot central waveform
    ax.plot(
        t,
        y_positions[i] + scale * trace_norm,
        color=color_trace,
        linewidth=1.0,
        alpha=0.7,
    )
    # Plot positive envelope
    ax.fill_between(
        t,
        y_positions[i],
        y_positions[i] + scale * envelope,
        color=color_envelope,
        alpha=0.45,
        linewidth=0,
    )
# Vertical reference line at t = 0 s (KVP pick)
ax.axvline(
    x=0,
    color="red",
    linestyle="--",
    linewidth=plot_config.linewidth,
    alpha=0.9,
    zorder=10,
)
# Axes
ax.set_xlabel("Time relative to window start [s]",
              fontsize=plot_config.label_size)
ax.set_ylabel("DAS channel",
              fontsize=plot_config.label_size)
ax.set_title(
    f"Signal envelopes - Cluster {cluster_id}",
    fontsize=plot_config.title_size,
)
dx_channels = 10
tick_idx = np.arange(0, len(signal_channels), dx_channels)
ax.set_yticks(y_positions[tick_idx])
ax.set_yticklabels(signal_channels[tick_idx])
ax.tick_params(axis="both", labelsize=plot_config.tick_size)
ax.grid(
    True,
    linewidth=plot_config.grid_width,
    alpha=plot_config.grid_alpha,
)
ax.invert_yaxis()
fig.tight_layout()
plt.show()

# %% 