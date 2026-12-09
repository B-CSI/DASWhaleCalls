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
from datetime import datetime, timezone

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

from src.signal_functions import SigCut, SignalDecay

SCRIPT_NAME = "2_Note_characterization_features_demo_v1.py"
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

# %% HDF5 ACCESS HELPERS
# The picks carry a "Filename" column (added by 0_KVP_application_demo_v1.py)
# telling which HDF5 each pick came from. The analysis reads one file at a time
# (grouping by Filename) so it scales to datasets of weeks without concatenating
# everything in memory. Only when a pick's cut window crosses into the next file
# are two files concatenated.
input_dir = os.path.join(".", "data_example")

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

# Map Filename -> full path, and the file order (by start time) to find neighbours
all_h5_paths = files_list_creator(folder=input_dir, filesList_extension=".h5")
path_by_name = {}
for p in all_h5_paths:
    path_by_name[os.path.basename(p)] = p

# Ordered list of (basename, unix_time_start) to resolve the "next" file
file_order = []
for name, p in path_by_name.items():
    with h5py.File(p, "r") as f:
        file_order.append((name, float(f.attrs["unix_time_start"])))
file_order.sort(key=lambda item: item[1])
ordered_names = [name for name, _ in file_order]

# Reference acquisition metadata (first file) for plots and global time axis
ref_meta = read_h5(path_by_name[ordered_names[0]])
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

# Small cache so a file read for one pick is reused for the next pick, and the
# neighbour needed for a cross-file window is not re-read.
_cache = {}

def load_filtered(name):
    """Read one HDF5 and return (filtered_data, meta). LRU-ish cache of 2."""
    if name in _cache:
        return _cache[name]
    if name not in path_by_name:
        raise FileNotFoundError(f"HDF5 referenced by picks not found: {name}")
    meta = read_h5(path_by_name[name])
    data_f = SigFilt_HP(meta["data"], fs, nfilt, fmin_filt)
    data_f = SigFilt_LP(data_f, fs, nfilt, fmax_filt)
    data_f, _ = CMremover(data_f)
    data_f = np.ascontiguousarray(data_f, dtype=np.float64)
    meta["data_filt"] = data_f
    _cache[name] = meta
    while len(_cache) > 2:
        oldest = next(iter(_cache))
        if oldest == name:
            break
        _cache.pop(oldest)
    return meta

def next_file_name(name):
    idx = ordered_names.index(name)
    if idx + 1 < len(ordered_names):
        return ordered_names[idx + 1]
    return None

# Margin needed after the KVP pick to fully contain the analysis window:
# Signal cut (Signal_Tw_before + Signal_Tw) plus the note tail (Note_Tw_after).
T_margin_after = Signal_Tw_before + Signal_Tw + Note_Tw_after

# %% REPRESENTING THE DATA
# Concatenate every file ONLY for the plot (the analysis itself never does this).
data_filt = np.concatenate(
    [read_h5(path_by_name[n])["data"] for n in ordered_names],
    axis=1,
)
data_filt = SigFilt_HP(data_filt, fs, nfilt, fmin_filt)
data_filt = SigFilt_LP(data_filt, fs, nfilt, fmax_filt)
data_filt, _ = CMremover(data_filt)

n_time = data_filt.shape[1]
duration_original = n_time / fs
dt = 1.0 / fs
unix_time = (np.arange(n_time) * dt) + unix_time_start

vmin, vmax = -0.5, 1
time_rel = unix_time - unix_time_start
extent = [time_rel[0], time_rel[-1], distance[0]*1e-3, distance[-1]*1e-3]

# Limit the concatenated view to the interval actually containing detections:
# one second before the earliest pick and one second after the latest pick.
# This only affects the visualisation; the analysis is unchanged.
t_pick_all = KVP_selected_picks["unix_time"] - unix_time_start
plot_t_lo = float(t_pick_all.min()) - 1.0
plot_t_hi = float(t_pick_all.max()) + 1.0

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
    data_filt,
    aspect="auto",
    cmap="jet",
    origin="lower",
    vmin=vmin,
    vmax=vmax,
    extent=extent,
)
ax1.set_ylabel("Distance along the cable [km]")
cbar1 = fig.colorbar(im1, ax=ax1, pad=0.02)
cbar1.set_label(r"Nanostrain (n$\epsilon$)")

im2 = ax2.imshow(
    data_filt,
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
# Restrict the shared time axis to the detected interval (+/- 1 s).
ax2.set_xlim(plot_t_lo, plot_t_hi)
fig.tight_layout()
plt.show()

# %% NC application:
# FWnoteAnalysis output:
note_df_columns = ['Note_T_temp', 'Note_Tdur_temp', 'Note_T_freq', 'Note_Tdur_freq', 
                   'Note_F_temp', 'Note_Fdur_temp', 'Note_F_freq', 'Note_Fdur_freq', 
                   'Note_Fmin_temp', 'Note_Fmax_temp', 'Note_Fmin_freq', 'Note_Fmax_freq',
                   'Note_Emean_temp', 'Note_Estd_temp', 'Note_Emean_freq', 'Note_Estd_freq',
                   'Note_S_temp', 'Note_Sr_temp', 'Note_S_freq', 'Note_Sr_freq',
                   'Note_Tdcay', 'Note_SNR'#, 'sigfile',
                   ]
Results_df_columns = ['Channel', 'kvp_Fmin', 'kvp_Fmax', 'kvp_NBands', 'kvp_toa'] + note_df_columns
Results_df_columns = Results_df_columns + ['cluster_id']

from config.parameters import NFFT_temp, NFFT_freq

Results_df = [] # one per pick
# Group by Filename first (one file in memory at a time), then by cluster_id.
for fname, file_df in KVP_selected_picks.groupby("Filename"):
    meta = load_filtered(fname)
    data_filt_local = meta["data_filt"]
    file_start = meta["unix_time_start"]
    file_ch_start = int(meta["channel_start"])
    file_dur = data_filt_local.shape[1] / fs

    for cluster_id, cluster_df in file_df.groupby("cluster_id"):
        cluster_df = cluster_df.sort_values(by="Channel", ascending=True)
        for index, row in cluster_df.iterrows():
            kvp_data_ch = int(row['Channel'])

            # Time of the pick relative to this file's start
            kvp_data_tpick = row['unix_time'] - file_start
            ref_start = file_start

            # If the analysis window crosses into the next file, concatenate the
            # two files and recompute the pick time relative to that pair.
            if kvp_data_tpick + T_margin_after > file_dur:
                nxt = next_file_name(fname)
                if nxt is not None:
                    meta_n = load_filtered(nxt)
                    data_filt_local = np.concatenate(
                        [meta["data_filt"], meta_n["data_filt"]],
                        axis=1,
                    )
                    ref_start = file_start
                    # kvp_data_tpick stays relative to the pair (pair starts at
                    # the first file, so it is unchanged).

            raw_signal = data_filt_local[kvp_data_ch - file_ch_start, :]

            if not np.isclose(fs, fs_params):
                # print("Selecting new NFFT_temp and NFFT_freq:")
                NFFT_df = NFFTselector(fs, Tres_max, Fres_max, Fvalid_max, over=overlap_bin)
                # valores referencia:
                Tres_temp_ref, _, _ = spectrogram_resolution(NFFT=NFFT_temp, fs=fs_params, overlap=overlap_bin)
                _, Fres_freq_ref, _ = spectrogram_resolution(NFFT=NFFT_freq, fs=fs_params, overlap=overlap_bin)
                
                NFFT_df['distance_temp'] = abs(NFFT_df['tbin_s'] - Tres_temp_ref) / Tres_temp_ref            
                NFFT_temp = int(NFFT_df.loc[NFFT_df['distance_temp'].idxmin(), 'NFFT'])
                
                NFFT_df['distance_freq'] = abs(NFFT_df['fbin_Hz'] - Fres_freq_ref) / Fres_freq_ref            
                NFFT_freq = int(NFFT_df.loc[NFFT_df['distance_freq'].idxmin(), 'NFFT'])
        
                print(f'New params: NFFT_temp={NFFT_temp}; NFFT_freq={NFFT_freq}')

            try:
                # Signal (Tw: 8s)
                signal_t, signal = SigCut(raw_signal, fs, kvp_data_tpick-Signal_Tw_before, Signal_Tw, plotter=0)

                # Median Absoulte Desviation (MAD) in Signal (temporal)
                signal_mad = np.median(np.abs(signal - np.median(signal)))

                # Signal Spectrograms (Tw: 8s):  
                signal_tspect_temp, signal_fspect_temp, signal_psd_temp, signal_info_spect_temp = spectrogram_analysis_nfft(signal,fs,NFFT_temp,overlap=overlap_bin,plotter=0)
                signal_tspect_temp = signal_tspect_temp + signal_t[0]
                signal_tspect_freq, signal_fspect_freq, signal_psd_freq, signal_info_spect_freq = spectrogram_analysis_nfft(signal,fs,NFFT_freq,overlap=overlap_bin,plotter=0)
                signal_tspect_freq = signal_tspect_freq + signal_t[0]

                _, signal_temp_T, signal_temp_Tdur, _, _ = PSDpeak_finder(signal_psd_temp, signal_tspect_temp, signal_fspect_temp, signal_info_spect_temp, threshold=ThPeak_temp, fmin=fmin_LB, fmax=fmax_HB, plotter=0)
                            
                # Note (Tw:1.2s)        
                note_t, note = SigCut(raw_signal,fs,signal_temp_T-Note_Tw_before,Note_Tw,plotter=0)

                # Note decay:
                note_abs_Tdecay = SignalDecay(note, note_t, note_decay_th, plotter=0)

                # SNR calculation (temporal):
                note_Amax = np.max(np.abs(note - np.median(note)))
                SNR = 20*np.log10(note_Amax/signal_mad)          

                # Signal Spectrograms (Tw: 1.2s; Fw: [Fmin_note,Fmax_note]): 
                note_psd_temp, note_fspect_temp, note_tspect_temp = PSDcut(signal_psd_temp, signal_fspect_temp, signal_tspect_temp, tmin=signal_temp_T-Note_Tw_before, tmax=signal_temp_T+Note_Tw_after, fmin=fmin_LB, fmax=fmax_HB, plotter=0)
                note_psd_freq, note_fspect_freq, note_tspect_freq = PSDcut(signal_psd_freq, signal_fspect_freq, signal_tspect_freq, tmin=signal_temp_T-Note_Tw_before, tmax=signal_temp_T+Note_Tw_after, fmin=fmin_LB, fmax=fmax_HB, plotter=0)

                # Center of mass in Signal (continuous centroid: not exactly on a bin value)
                note_temp_T, note_temp_Tdur, note_temp_F, note_temp_Fdur, note_temp_Fbins_note, note_temp_Fbins_dur_note, note_tspect_temp_Fbins, note_temp_Emean, note_temp_Estd  = PSD_CenterMass(note_psd_temp, note_tspect_temp, note_fspect_temp, Tdur_sigma, Fdur_sigma)
                note_temp_T = note_temp_T + ref_start
                S_temp_slope, S_temp_intercept, S_temp_fit, S_temp_fit_residuals, S_temp_fit_r2 = LinFit(note_tspect_temp_Fbins, note_temp_Fbins_note)

                note_temp_Fmin, note_temp_Fmax = np.min(note_temp_Fbins_note), np.max(note_temp_Fbins_note)

                note_freq_T, note_freq_Tdur, note_freq_F, note_freq_Fdur, note_freq_Fbins_note, note_freq_Fbins_dur_note, note_tspect_freq_Fbins, note_freq_Emean, note_freq_Estd = PSD_CenterMass(note_psd_freq, note_tspect_freq, note_fspect_freq, Tdur_sigma, Fdur_sigma)
                note_freq_T = note_freq_T + ref_start
                S_freq_slope, S_freq_intercept, S_freq_fit, S_freq_fit_residuals, S_freq_fit_r2 = LinFit(note_tspect_freq_Fbins, note_freq_Fbins_note)
                
                note_freq_Fmin, note_freq_Fmax = np.min(note_freq_Fbins_note), np.max(note_freq_Fbins_note)

                row_data = {
                    'Channel': kvp_data_ch,
                    'kvp_Fmin': row['Lowest_band'],
                    'kvp_Fmax': row['Highest_band'],
                    'kvp_NBands': row['Number_bands'],
                    'kvp_toa': kvp_data_tpick + ref_start
                }

                Results_note = [note_temp_T,note_temp_Tdur, 
                                note_freq_T,note_freq_Tdur,  
                                note_temp_F, note_temp_Fdur, 
                                note_freq_F, note_freq_Fdur, 
                                note_temp_Fmin,note_temp_Fmax,
                                note_freq_Fmin,note_freq_Fmax,
                                note_temp_Emean,note_temp_Estd, 
                                note_freq_Emean,note_freq_Estd,  
                                S_temp_slope, S_temp_fit_r2,
                                S_freq_slope, S_freq_fit_r2,
                                note_abs_Tdecay, SNR]
                    
                # Now append the note parameters to the dictionary using the note_columns
                for col, value in zip(note_df_columns, Results_note[:len(note_df_columns)]):
                    row_data[col] = value
                    row_data['cluster_id'] = int(row['cluster_id'])
                    
                Results_df.append(row_data)
            except Exception as e:
                print(f"Error analysing event in cluster {cluster_id} (channel {kvp_data_ch}): {e}")

Results_df = pd.DataFrame(data=Results_df, columns = Results_df_columns)
# Restore the original cluster_id ordering of the output CSV
Results_df = Results_df.sort_values(
    ["cluster_id", "Channel"], kind="mergesort"
).reset_index(drop=True)

# %% Save the CSV with the KVP picks selected:
input_stem = os.path.splitext(os.path.basename(csv_path))[0]
CSVname = input_stem + "_NoteFeatures.csv"
output_file = os.path.join(output_results, CSVname)
# Creation date
creation_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# Save CSV
with open(output_file,"w",encoding="utf-8",newline="") as f:
    f.write("# KVP SELECTED PICKS\n")
    f.write(f"# created by {SCRIPT_NAME} ({creation_date})\n")
    f.write(f"# Input: {os.path.basename(csv_path)}\n")
    f.write(f"# Output: {CSVname}\n")
    Results_df.to_csv(f,index=False,sep=";")

print(f"\nCSV saved to: {output_file}")

# %% Feature histograms (per cluster + global)
feat_bases = ['Note_Tdur', 'Note_F', 'Note_Fdur', 'Note_S']
feat_binres = [0.005, 0.25, 0.25, 0.5]
feat_units = ['[s]', '[Hz]', '[Hz]', '[-]']

cluster_ids_sorted = np.sort(Results_df["cluster_id"].unique())
show_legend = len(cluster_ids_sorted) <= 10


def _format_hist_axes(ax, xlabel, title):
    ax.set_xlabel(xlabel, fontsize=plot_config.label_size)
    ax.set_ylabel("Samples [counts]", fontsize=plot_config.label_size)
    ax.set_title(title, fontsize=plot_config.title_size, fontweight="bold")
    ax.tick_params(axis="both", which="major", labelsize=plot_config.tick_size)
    ax.tick_params(axis="both", which="minor", labelsize=plot_config.tick_size)
    ax.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)


for base, BinRes, unit in zip(feat_bases, feat_binres, feat_units):
    col_temp = base + "_temp"
    col_freq = base + "_freq"

    # --- Per-cluster figure (overlaid histograms, counts) ---
    fig, (axT, axF) = plt.subplots(1, 2, figsize=(13, 5))
    for ax, method, col in ((axT, "temp", col_temp), (axF, "freq", col_freq)):
        for cid in cluster_ids_sorted:
            vals = Results_df.loc[
                Results_df["cluster_id"] == cid, col
            ].dropna().values
            if len(vals) == 0:
                continue
            mu = np.mean(vals)
            std = np.std(vals)
            Yvalue, Nbins, _, _ = pltHist(vals, BinRes, prob=False, plotter=False)
            color = cluster_colors.get(int(cid), None)
            ax.bar(
                Nbins, Yvalue, width=BinRes * 0.85,
                color=color, alpha=0.5,
                label=f"C{int(cid)}: $\\mu$={mu:.2f}, $\\sigma$={std:.2f}",
            )
        _format_hist_axes(ax, f"{base} {unit}", f"{base} ({method})")
        if show_legend:
            ax.legend(
                fontsize=plot_config.legend_size,
                frameon=True, loc="best",
            )
    fig.suptitle(
        f"{base} by cluster | {len(cluster_ids_sorted)} clusters",
        fontsize=plot_config.title_size, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(
        os.path.join(output_results, f"8_NoteFeat_{base.replace("Note_", "")}.png"),
        dpi=150, bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)

    # --- Global figure (all values, percentages) ---
    fig, (axT, axF) = plt.subplots(1, 2, figsize=(13, 5))
    for ax, method, col in ((axT, "temp", col_temp), (axF, "freq", col_freq)):
        vals = Results_df[col].dropna().values
        mu = np.mean(vals)
        std = np.std(vals)
        Yvalue, Nbins, _, _ = pltHist(vals, BinRes, prob=True, plotter=False)
        ax.bar(Nbins, Yvalue, width=BinRes * 0.85, color="tab:blue", alpha=0.8)
        _format_hist_axes(
            ax,
            f"{base} {unit}",
            f"{base} ({method})\n"
            f"{len(cluster_ids_sorted)} clusters | "
            f"$\\mu$={mu:.2f}, $\\sigma$={std:.2f}",
        )
        ax.set_ylabel("Samples [%]", fontsize=plot_config.label_size)
    fig.suptitle(
        f"{base} - all clusters | {len(cluster_ids_sorted)} clusters",
        fontsize=plot_config.title_size, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(
        os.path.join(output_results, f"8_NoteFeat_{base.replace("Note_", "")}_ALL.png"),
        dpi=150, bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)

# %%
