# %% KVP v0.2.0 installation

# Install KVP v0.2.0 from source (macOS):
# 1. Install GCC: brew install gcc
# 2. Clone repository: git clone https://github.com/B-CSI/kvp.git
# 3. Compile C sources (Apple Clang does not support OpenMP):
#    cd kvp
#    gcc-16 -o kvp/lib/libkvp-maco.so kvp/src/*.c -O3 -march=native -shared -fPIC -fopenmp
# 4. Install in the active Python environment:
#    python -m pip install .
# 5. Verify installation:
#    python -c "import kvp; print(kvp.__version__)"
# 6. Return to the project root and remove the cloned repository:
#    cd ..
#    rm -rf kvp/

# Install KVP v0.2.0 from source (Linux):
# 1. Install GCC: sudo apt install build-essential
# 2. Clone repository: git clone https://github.com/B-CSI/kvp.git
# 3. Compile C sources:
#    cd kvp
#    make
# 4. Install in the active Python environment:
#    python -m pip install .
# 5. Verify installation:
#    python -c "import kvp; print(kvp.__version__)"
# 6. Return to the project root and remove the cloned repository:
#    cd ..
#    rm -rf kvp/

# %% Libraries
import h5py
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from kvp import KVP

from src.signal_functions import (
    SigFilt_HP,
    SigFilt_LP,
    CMremover,
    spectrogram_analysis_nfft
)

from src.kvp_functions import (
    run_kvp_das,
)

from config.parameters import *
plot_config = PlotConfig()

SCRIPT_NAME = "0_KVP_application_demo.py"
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
time = np.arange(n_time) * dt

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
FigName = "0_DAS_data_raw".replace(" ", "")
title_str = (
    datetime.fromtimestamp(
        unix_time_start,
        tz=timezone.utc,
    ).strftime("%Y-%m-%dT%H:%M:%S.%f")[:22] + "Z"
)

# Channel selected for the spectrogram panel
channel = 750
signal = data[channel,:].astype(np.float64)
NFFT_spect = 512

# SPECTROGRAM OF THE SELECTED CHANNEL
tspect, fspect, psd, info_spect = spectrogram_analysis_nfft(signal, fs, NFFT_spect, overlap_bin, plotter=False)
NFFT_s, tbin_s, fbin_s, fvalid_s, over_s = info_spect
psd_plot = psd.copy()
psd_plot[np.isinf(psd_plot)] = np.nan
fvalid_rows = fspect >= fvalid_s
# PSDmin = np.nanmin(psd_plot[fvalid_rows, :])
PSDmin = -40
PSDmax = np.nanmax(psd_plot[fvalid_rows, :])

# Figure: nanostrain heatmap (top) + channel spectrogram (bottom), shared time axis
fig, (ax_data, ax_spec) = plt.subplots(
    2, 1, figsize=(12, 9), sharex=True,
    gridspec_kw={"height_ratios": [1, 1]},
)

vmin, vmax = -0.5, 1
# Plot strain heatmap
im = ax_data.imshow(
    data,
    aspect="auto",
    cmap="jet",
    origin="lower",
    vmin=vmin,
    vmax=vmax,
    extent=[
        time[0],
        time[-1],
        distance[0] / 1e3,
        distance[-1] / 1e3,
    ],
)
# Figure formatting
ax_data.set_title(
    title_str,
    fontsize=plot_config.title_size,
    fontweight="bold"
)
ax_data.set_ylabel(
    "Distance [km]",
    fontsize=plot_config.label_size
)
ax_data.tick_params(
    axis="both",
    which="major",
    labelsize=plot_config.tick_size
)
ax_data.tick_params(
    axis="both",
    which="minor",
    labelsize=plot_config.tick_size
)
ax_data.grid(
    True,
    linewidth=plot_config.grid_width,
    alpha=plot_config.grid_alpha
)
# Colorbar
cbar = fig.colorbar(
    im,
    ax=ax_data,
)
cbar.set_label(
    "Strain",
    fontsize=plot_config.label_size
)
cbar.ax.tick_params(
    labelsize=plot_config.tick_size
)

# Spectrogram panel
orig_map = plt.colormaps.get_cmap("hot")
reversed_map = orig_map.reversed()
im_spec = ax_spec.pcolormesh(tspect, fspect, psd_plot, cmap=reversed_map, vmin=PSDmin, vmax=PSDmax, shading="auto")
ax_spec.axhline(fvalid_s, color="black", linestyle="--", linewidth=2, label=f"$f_{{ok}}\\geq$ {fvalid_s:.0f} Hz")
ax_spec.set_ylim(fmin_LB, fmax_HB)
ax_spec.set_xlabel("Time [s]", fontsize=plot_config.label_size)
ax_spec.set_ylabel("Frequency [Hz]", fontsize=plot_config.label_size)
ax_spec.set_title(
    f"DAS channel {channel} — {distance[channel] / 1e3:.2f} km | "
    f"{NFFT_s}-NFFT (overlap: {int(over_s*100)}% ; f$_{{ok}}\\geq${fvalid_s:.0f} Hz)",
    fontsize=plot_config.title_size,
    fontweight="bold",
)
ax_spec.tick_params(axis="both", which="both", labelsize=plot_config.tick_size)
ax_spec.legend(loc="upper right", fontsize=plot_config.legend_size)
cbar_spec = fig.colorbar(im_spec, ax=ax_spec)
cbar_spec.set_label("PSD [dB re 1A$^2$/Hz]", rotation=270, verticalalignment="baseline", fontsize=plot_config.label_size)
cbar_spec.ax.tick_params(labelsize=plot_config.tick_size)

# Save and display figure
fig.tight_layout()
fig.savefig(
    os.path.join(output_results, f"{FigName}.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# OPTIONAL: time-domain signal of the selected channel (uncomment to plot)
# fig, ax_sig = plt.subplots(figsize=(12, 4))
# ax_sig.plot(time, signal, linewidth=0.8)
# ax_sig.set_xlabel("Time [s]", fontsize=plot_config.label_size)
# ax_sig.set_ylabel("Strain", fontsize=plot_config.label_size)
# ax_sig.set_title(
#     f"DAS channel {channel} — {distance[channel] / 1e3:.2f} km",
#     fontsize=plot_config.title_size,
#     fontweight="bold",
# )
# ax_sig.tick_params(axis="both", which="both", labelsize=plot_config.tick_size)
# ax_sig.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
# fig.tight_layout()
# plt.show()
# plt.close(fig)

# %% KVP CONFIGURATION
# # Ricker:
# freqmax = 20.0
# octaves = 3
# voices = 4
# cf_cycles = 90.0
# jmp_cycles = 4.0
# jump = 2.0
# mingap = 3.0
# nbands = 4

# # Morlet:
# Latorre, H., et al. (2026). Adapting a multiscale phase picking 
# algorithm to detect whale songs in marine environments. 
# Copernicus GmbH. https://doi.org/10.5194/egusphere-gc14-fibreoptic-63
# freqmax = 25.0
# octaves = 1
# voices = 10
# cf_cycles = 150.0
# jmp_cycles = 2.0
# jump = 2.0
# mingap = 1.0
# nbands = 2
# w0 = 2*5.3364
# wavelet = 'morlet'

kvp_picker = KVP(
    freqmax=freqmax,
    octaves=octaves,
    voices=voices,
    cf_cycles=cf_cycles,
    jmp_cycles=jmp_cycles,
    jump=jump,
    mingap=mingap,
    nbands=nbands,
    w0=w0,
    wavelet=wavelet,
)

# %% RUN KVP
df_picks = run_kvp_das(
    data=data,
    fs=fs,
    distance=distance,
    unix_time_start=unix_time_start,
    array_indices=array_indices,
    channel_indices=channel_indices,
    kvp_picker=kvp_picker,
)
# Reccomended selection: 
df_picks = df_picks[
    # (df_picks["Number_bands"] <= 3) &
    (df_picks["Lowest_band"] >= fmin_LB) &
    (df_picks["Highest_band"] <= fmax_HB)
]

print("\n=== KVP DEBUG ===")
print("Concatenated HDF5 shape:", data.shape)
print("Total duration:", duration_original)
print("Number of picks:", len(df_picks))

if not df_picks.empty:
    print(df_picks.head(10))
    print(
        "Time range:",
        df_picks["time_rel"].min(),
        df_picks["time_rel"].max(),
    )
    print(
        "Spatial range:",
        df_picks["Distance_km"].min(),
        df_picks["Distance_km"].max(),
    )
else:
    print("KVP DID NOT RETURN ANY PICKS.")

# print("\n=== FINAL KVP PICKS ===")
# print(df_picks.head)
# print("\nColumns:")
# print(df_picks.columns)

# %% PLOT KVP PICKS
FigName = "0_DAS_data_with_picks"

title_str = (
    datetime.fromtimestamp(
        unix_time_start,
        tz=timezone.utc,
    ).strftime("%Y-%m-%dT%H:%M:%S.%f")[:22] + "Z"
)

fig, ax = plt.subplots(figsize=(12,7))
# DAS strain heatmap
im = ax.imshow(
    data,
    aspect="auto",
    origin="lower",
    cmap="gray",
    vmin=-0.5,
    vmax=1.0,
    extent=[
        time[0],
        time[-1],
        distance[0] / 1e3,
        distance[-1] / 1e3,
    ],
)
# KVP picks
ax.scatter(
    df_picks["time_rel"],
    df_picks["Distance_km"],
    s=12,
    c="red",
    edgecolors="none",
    label=f"{len(df_picks)} KVP picks",
    zorder=3,
)
# Figure formatting
ax.set_title(
    title_str,
    fontsize=plot_config.title_size,
    fontweight="bold"
)
ax.set_xlabel(
    "Time [s]",
    fontsize=plot_config.label_size
)
ax.set_ylabel(
    "Distance [km]",
    fontsize=plot_config.label_size
)
ax.tick_params(
    axis="both",
    which="both",
    labelsize=plot_config.tick_size
)
ax.grid(
    True,
    linewidth=plot_config.grid_width,
    alpha=plot_config.grid_alpha
)
# Colorbar
cbar = fig.colorbar(
    im,
    ax=ax,
)
cbar.set_label(
    "Strain",
    fontsize=plot_config.label_size
)
cbar.ax.tick_params(
    labelsize=plot_config.tick_size
)
# Legend
ax.legend(
    loc="upper left",
    fontsize=plot_config.legend_size
)
fig.tight_layout()
fig.savefig(
    os.path.join(output_results, f"{FigName}.png"),
    dpi=300,
    bbox_inches="tight",
)
# plt.show()
plt.close(fig)

# %% SAVE CSV IN THE SAME DIRECTORY AS THE HDF5
# Output filename
output_filename = (
    os.path.splitext(os.path.basename(file_1))[0]
    + ".csv"
)
output_file = os.path.join(
    os.path.dirname(os.path.abspath(file_1)),
    output_filename,
)
print(
    f"\nSaving KVP picks to:\n"
    f"{output_file}"
)

# %% SAVE CSV WITH METADATA
creation_date = datetime.now().strftime(
    "%Y-%m-%d %H:%M:%S"
)

with open(
    output_file,
    "w",
    encoding="utf-8",
) as f:

    # File information:
    f.write(
        "# KVP PROCESSING METADATA\n"
    )

    f.write(
        f"# created by {SCRIPT_NAME} ({creation_date})\n"
    )

    f.write("\n# === CONCATENATED HDF5 ===")
    f.write(f"\n# File 1: {os.path.basename(file_1)}")
    f.write(f"\n# File 2: {os.path.basename(file_2)}")
    f.write(
        f"\n# output_file: "
        f"{output_filename}\n"
    )

    f.write(
        "#\n"
    )

    # Acquisition metadata:
    f.write(
        "# HDF5 ACQUISITION PARAMETERS\n"
    )

    f.write(
        f"# sampling_frequency_Hz = "
        f"{fs:.12g}\n"
    )

    f.write(
        f"# spatial_sampling_m_per_channel = "
        f"{dx:.12g}\n"
    )

    f.write(
        f"# distance_start_m = "
        f"{distance_start:.12g}\n"
    )

    f.write(
        f"# number_of_channels_in_hdf5 = "
        f"{n_channels}\n"
    )

    f.write(
        f"# number_of_time_samples = "
        f"{n_time}\n"
    )

    f.write(
        f"# original_duration_s = "
        f"{duration_original:.12g}\n"
    )

    f.write(
        f"# unix_time_start = "
        f"{unix_time_start:.12g}\n"
    )

    f.write(
        "#\n"
    )

    # Spatial selection:
    f.write(
        "# SPATIAL CHANNEL SELECTION\n"
    )

    f.write(
        "# Channel values in the CSV are ORIGINAL "
        "HDF5/DAS channel indices.\n"
    )

    f.write(
        f"# original_channel_start = "
        f"{original_channel_start}\n"
    )

    f.write(
        f"# original_channel_end = "
        f"{original_channel_end}\n"
    )

    f.write(
        f"# number_of_processed_channels = "
        f"{n_channels}\n"
    )

    f.write(
        "#\n"
    )

    # Temporal selection:
    f.write(
        "# TEMPORAL ANALYSIS WINDOW\n"
    )

    f.write(
        "# analysis_start_s = 0\n"
    )

    f.write(
        "#\n"
    )

    # KVP parameters:
    f.write(
        "# KVP PICKER PARAMETERS\n"
    )

    f.write(
        f"# fmin_filt_Hz = "
        f"{fmin_filt:.12g}\n"
    )

    f.write(
        f"# fmax_filt_Hz = "
        f"{fmax_filt:.12g}\n"
    )

    f.write(
        f"# filter_order = "
        f"{nfilt}\n"
    )

    f.write(
        f"# freqmax = "
        f"{freqmax:.12g}\n"
    )

    f.write(
        f"# octaves = "
        f"{octaves}\n"
    )

    f.write(
        f"# voices = "
        f"{voices}\n"
    )

    f.write(
        f"# cf_cycles = "
        f"{cf_cycles:.12g}\n"
    )

    f.write(
        f"# jmp_cycles = "
        f"{jmp_cycles:.12g}\n"
    )

    f.write(
        f"# jump = "
        f"{jump:.12g}\n"
    )

    f.write(
        f"# mingap = "
        f"{mingap:.12g}\n"
    )

    f.write(
        f"# nbands = "
        f"{nbands}\n"
    )

    f.write(
            f"# w0 = "
            f"2*5.3364\n"
        )

    f.write(
            f"# wavelet = "
            f"{wavelet}\n"
        )

  
    f.write(
        "#\n"
    )

    df_picks.to_csv(
        f,
        index=False,
        sep=";",
    )


print(
    f"\nCSV saved to:\n"
    f"{output_file}"
)

print(
    f"Rows written: "
    f"{len(df_picks)}"
)


# %% OUTPUT
print(
    "\n========================================"
)

print(
    " CSV SAVED"
)

print(
    "========================================"
)

print(
    f"\nCSV saved to:\n"
    f"{output_file}"
)
# %%
