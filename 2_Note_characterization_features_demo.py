# %% Imports
# Standard library
import os
import numpy as np 
import h5py

# Third-party libraries
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from config.parameters import *
plot_config = PlotConfig()

import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import matplotlib as mpl
from matplotlib.ticker import FuncFormatter
from datetime import datetime, timezone

from src.signal_functions import (
    SigFilt_HP,
    SigFilt_LP,
    CMremover
)

SCRIPT_NAME = "2_Note_characterization_features_demo.py"
# %% Load KVP picks
csv_path = os.path.join(".","data_example","2024_01_13_07h57m44s_HDAS_SAFE_DASWhaleCalls_example_selectedKVPpicks.csv")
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
# %% LOAD AND CONCATENATE TWO HDF5 FILES
file_1 = os.path.join(
    ".",
    "data_example",
    "2024_01_13_07h57m44s_HDAS_SAFE_DASWhaleCalls_example.h5",
)
file_2 = os.path.join(
    ".",
    "data_example",
    "2024_01_13_07h58m34s_HDAS_SAFE_DASWhaleCalls_example.h5",
)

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

h5_1 = read_h5(file_1)
h5_2 = read_h5(file_2)

# VALIDATE METADATA
for key in (
    "fs",
    "dx",
    "distance_start",
    "channel_start",
    "channel_end",
):
    if not np.isclose(h5_1[key], h5_2[key]):
        raise ValueError(
            f"Incompatible HDF5 metadata: {key}\n"
            f"File 1: {h5_1[key]}\n"
            f"File 2: {h5_2[key]}"
        )

if h5_1["data"].shape[0] != h5_2["data"].shape[0]:
    raise ValueError("The H5 files have different channel counts.")
if h5_1["data"].shape[0] != (
    h5_1["channel_end"] - h5_1["channel_start"] + 1
):
    raise ValueError("File 1 channel metadata is inconsistent.")
if h5_2["data"].shape[0] != (
    h5_2["channel_end"] - h5_2["channel_start"] + 1
):
    raise ValueError("File 2 channel metadata is inconsistent.")

# VALIDATE TEMPORAL CONTINUITY
fs = h5_1["fs"]

n_samples_1 = h5_1["data"].shape[1]
n_samples_2 = h5_2["data"].shape[1]

expected_start_2 = (
    h5_1["unix_time_start"] + n_samples_1 / fs
)

time_error = (
    h5_2["unix_time_start"] - expected_start_2
)

tolerance = 0.5 / fs  # half a sample

if abs(time_error) > tolerance:
    raise ValueError(
        "The H5 files are not temporally contiguous.\n"
        f"Expected second start: {expected_start_2:.9f}\n"
        f"Actual second start:   {h5_2['unix_time_start']:.9f}\n"
        f"Difference:            {time_error:.9f} s"
    )

# CONCATENATE ALONG TIME AXIS
data = np.concatenate(
    [h5_1["data"], h5_2["data"]],
    axis=1,
)

# Keep the first file's acquisition reference
unix_time_start = h5_1["unix_time_start"]
dx = h5_1["dx"]
distance_start = h5_1["distance_start"]

original_channel_start = h5_1["channel_start"]
original_channel_end = h5_1["channel_end"]

n_channels, n_time = data.shape

dt = 1.0 / fs
unix_time = (np.arange(n_time) * dt) + unix_time_start

array_indices = np.arange(n_channels, dtype=int)

channel_indices = (
    original_channel_start + array_indices
)

distance = (
    distance_start + array_indices * dx
)

duration_original = n_time / fs

print("\n=== CONCATENATED HDF5 ===")
print(f"File 1: {os.path.basename(file_1)}")
print(f"File 2: {os.path.basename(file_2)}")
print(f"Combined shape: {data.shape}")
print(f"Sampling frequency: {fs:.6f} Hz")
print(f"Duration: {duration_original:.3f} s")
print(f"Temporal offset error: {time_error:.9f} s")
print(
    "Start UTC:",
    datetime.fromtimestamp(
        unix_time_start, tz=timezone.utc
    ).isoformat(),
)
print(
    "End UTC:",
    datetime.fromtimestamp(
        unix_time_start + duration_original,
        tz=timezone.utc,
    ).isoformat(),
)
# %% Filtering the data:
data = SigFilt_HP(data,fs,nfilt,fmin_filt)
data = SigFilt_LP(data,fs,nfilt,fmax_filt)
data, _ = CMremover(data)

# %% REPRESENTING THE DATA
vmin, vmax = -0.5, 1
time_rel = unix_time - unix_time_start
extent = [time_rel[0], time_rel[-1], distance[0]*1e-3, distance[-1]*1e-3]
# extent = [time[0], time[-1], distance[0]*1e-3, distance[-1]*1e-3]
cluster_ids = np.sort(KVP_selected_picks["cluster_id"].unique())
colors = mpl.colormaps["jet"].resampled(max(len(cluster_ids), 1))
cluster_colors = {
    int(cid): colors(i)
    for i, cid in enumerate(cluster_ids)
}



fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(14, 10), sharex=True,
    gridspec_kw={"height_ratios": [1, 1]},
)

im1 = ax1.imshow(
    data,
    aspect="auto",
    cmap="jet",
    origin="lower",
    vmin=vmin,
    vmax=vmax,
    extent=extent,
)
ax1.set_ylabel("Distance along the cable [km]")
# ax1.set_title()
cbar1 = fig.colorbar(im1, ax=ax1, pad=0.02)
cbar1.set_label(r"Nanostrain (n$\epsilon$)")

im2 = ax2.imshow(
    data,
    aspect="auto",
    cmap="jet",
    origin="lower",
    vmin=vmin,
    vmax=vmax,
    extent=extent,
)
# Selected picks of this chunk plus one bounding box per cluster.
for cid, cluster in KVP_selected_picks.groupby("cluster_id"):
    color = cluster_colors.get(int(cid), "blue")
    t_pick = cluster["unix_time"] - unix_time_start
    # t_pick = cluster["time_rel"] 
    # t_pick = cluster["unix_time"]
    d_pick = cluster["Distance_km"]
    ax2.scatter(
        t_pick,
        d_pick,
        s=15,
        marker=".",
        color=color,
        alpha=0.9,
        zorder=5,
    )
    t_lo, t_hi = t_pick.min(), t_pick.max()
    d_lo, d_hi = d_pick.min(), d_pick.max()
    bbox = Rectangle(
        (t_lo, d_lo),
        max(t_hi - t_lo, 1.0 / fs),
        max(d_hi - d_lo, 1e-6),
        fill=False,
        edgecolor=color,
        linewidth=1.5,
        zorder=6,
    )
    ax2.add_patch(bbox)
    ax2.text(
        t_lo,
        d_hi,
        f"cluster {int(cid)}",
        color=color,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
        zorder=7,
    )

ax2.set_ylim(np.floor(KVP_selected_picks["y"].array.min()*1e-3),np.ceil(KVP_selected_picks["y"].array.max()*1e-3))
ax2.set_xlabel("Time from first HDF5 of chunk [s]")
ax2.set_ylabel("Distance along the cable [km]")
ax2.set_title(
    f"Selected picks: {len(KVP_selected_picks)} in "
    f"{int(KVP_selected_picks['cluster_id'].nunique())} clusters"
)
cbar2 = fig.colorbar(im2, ax=ax2, pad=0.02)
cbar2.set_label(r"Nanostrain (n$\epsilon$)")
fig.tight_layout()
plt.show()

# %% NC application:
# FWnoteAnalysis output:
note_df_columns = ['Note_T_toa', 'Note_Tdur_toa', 'Note_T_freq', 'Note_Tdur_freq', 
                   'Note_F_toa', 'Note_Fdur_toa', 'Note_F_freq', 'Note_Fdur_freq', 
                   'Note_Fmin_toa', 'Note_Fmax_toa', 'Note_Fmin_freq', 'Note_Fmax_freq',
                   'Note_Emean_toa', 'Note_Estd_toa', 'Note_Emean_freq', 'Note_Estd_freq',
                   'Note_DS_toa', 'Note_DSr_toa', 'Note_DS_freq', 'Note_DSr_freq',
                   'Note_Tdcay', 'Note_SNR', 'sigfile'
                   ]
Results_df_columns = ['Channel', 'kvp_Fmin', 'kvp_Fmax', 'kvp_NBands', 'kvp_toa'] + note_df_columns
Results_df_columns = Results_df_columns + ['cluster_id']

Results_df = [] # one per kvp_file
for cid, cluster in KVP_selected_picks.groupby("cluster_id"):
    for index, row in cluster.iterrows():
        # row.index
        # Index(['Channel', 'Distance_km', 'Number_bands', 
        # 'Lowest_band', 'Highest_band', 'time_rel', 'unix_time',
        # 'x', 'y', 'cluster_id', 'cluster_x0', 'cluster_y0', 
        # 'cluster_Xsize', 'cluster_Ysize', 'y0', 't0', 'vapp',
        # 'rmse', 'r2', 'n_points', 'n_removed'], dtype='str')

        from config.parameters import NFFT_temp, NFFT_freq