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
import pandas as pd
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

from src.utils import files_list_creator

from config.parameters import *
plot_config = PlotConfig()

SCRIPT_NAME = "0_KVP_application_demo_v1.py"

# %% INPUT
# The script processes every HDF5 found in this folder as a sliding window.
# Add or remove files to grow or shrink the analysis without touching the code.
input_dir = os.path.join(".", "data_example")

# %% EDGE MARGINS DERIVED FROM THE KVP CONFIGURATION
# KVP builds one band per (octave, voice) pair. The kurtosis window length is
# cf_cycles / fc seconds, so the LOWEST central frequency needs the LONGEST
# window and therefore defines the edge artefact zone.
central_freqs = np.asarray(
    [
        freqmax / 2.0 ** (octave + voice / voices)
        for octave in range(octaves)
        for voice in range(voices)
    ],
    dtype=float,
)
fc_min = float(central_freqs.min())
fc_max = float(central_freqs.max())

# Cross-check against the library so a change in KVP's band layout cannot
# silently invalidate t_cf.
try:
    from kvp import centralfreqs
    _lib_freqs = np.asarray(
        centralfreqs(freqmax=freqmax, octaves=octaves, voices=voices),
        dtype=float,
    )
    if not np.allclose(np.sort(_lib_freqs), np.sort(central_freqs), rtol=1e-3, atol=1e-2):
        raise ValueError(
            "Central frequencies computed locally do not match "
            f"kvp.centralfreqs(): {np.sort(central_freqs)} vs "
            f"{np.sort(_lib_freqs)}"
        )
except ImportError:
    print("kvp.centralfreqs not available: skipping cross-check.")

# Hard limit at the buffer start: kvp/picker.py sets idx_ref = trigger - wlen/2
# and discards the pick when idx_ref < 0, so no pick can appear before half a
# kurtosis window. run_kvp_das() already filters those out.
t_cf = cf_cycles / (2.0 * fc_min)

# Margin at the buffer end: half a kurtosis window (the trigger needs the same
# amount of data on its right) plus the FIR filter tails.
t_fir = 2.0 / fc_min
t_edge = t_cf + t_fir

print("=== EDGE MARGINS (derived from KVP configuration) ===")
print(f"Bands: {len(central_freqs)} | fc_min {fc_min:.4f} Hz | fc max {fc_max:.2f} Hz")
print(f"Longest kurtosis window: {cf_cycles / fc_min:.4f} s")
print(f"t_cf   = cf_cycles / (2 * fc_min) = {t_cf:.4f} s   (start, enforced by KVP)")
print(f"t_fir  = 2 / fc_min               = {t_fir:.4f} s   (filter tails)")
print(f"t_edge = t_cf + t_fir             = {t_edge:.4f} s   (end margin)")

# %% FIND AND SORT INPUT FILES
file_list = files_list_creator(folder=input_dir, filesList_extension=".h5")

if not file_list:
    raise FileNotFoundError(f"No HDF5 files found in {input_dir}")

file_list.sort(key=lambda filepath: os.path.basename(filepath))

t_start = os.path.basename(file_list[0]).split(".")[0]
t_end = os.path.basename(file_list[-1]).split(".")[0]
print(
    f"\n{len(file_list)} HDF5 files in {input_dir} "
    f"from {t_start} to {t_end}"
)

# %% READ HDF5 (DASWhaleCalls format: flat attrs, data already channels x time)
def read_h5(path):
    with h5py.File(path, "r") as f:
        result = {
            "data": f["data"][:],
            "fs": float(f.attrs["sampling_frequency"]),
            "dx": float(f.attrs["spatial_sampling"]),
            "unix_time_start": float(f.attrs["unix_time_start"]),
            "distance_start": float(f.attrs["distance_start"]),
            "channel_start": int(f.attrs["distance_start"]) / float(f.attrs["spatial_sampling"]),
            "channel_end": int(f.attrs["distance_end"]) / float(f.attrs["spatial_sampling"]),
        }
    return result

# Reference metadata from the first file
meta_ref = read_h5(file_list[0])
fs = meta_ref["fs"]
dx = meta_ref["dx"]
distance_start = meta_ref["distance_start"]
unix_time_start = meta_ref["unix_time_start"]
original_channel_start = meta_ref["channel_start"]
original_channel_end = meta_ref["channel_end"]

n_channels = meta_ref["data"].shape[0]
n_samples_first = meta_ref["data"].shape[1]
del meta_ref

if n_channels != (original_channel_end - original_channel_start + 1):
    raise ValueError("File 1 channel metadata is inconsistent.")

array_indices = np.arange(n_channels, dtype=int)
channel_indices = original_channel_start + array_indices
distance = distance_start + array_indices * dx

file_duration = n_samples_first / fs

# %% BUFFER PLAN (auto-derived from file count and edge margins)
# Window size: the smallest number of files that leaves at least as much
# covered data as the total edge margin (about 50% redundancy over the edges).
n_files = max(3, int(np.ceil(2.0 * (t_cf + t_edge) / file_duration)))
if n_files > len(file_list):
    n_files = len(file_list)

T_buffer = n_files * file_duration
T_covered = T_buffer - t_cf - t_edge
# Advance without gaps and without temporal redundancy.
T_advance = T_covered
T_overlap = T_buffer - T_advance
n_retain = int(np.ceil(T_overlap / file_duration))

print("\n=== BUFFER PLAN ===")
print(f"File duration:   {file_duration:.2f} s ({n_samples_first} samples @ {fs} Hz)")
print(f"Window:          {n_files} files = {T_buffer:.2f} s")
print(f"Covered:         {T_covered:.2f} s  [{t_cf:.2f}, {T_buffer - t_edge:.2f}] s")
print(f"Advance:         {T_advance:.2f} s")
print(f"Overlap:         {T_overlap:.2f} s  ({T_overlap / file_duration:.1f} files)")
print(f"Retained:        {n_retain} files")
print(f"Channels:        {n_channels} | dx {dx:.6f} m | "
      f"range {distance[0] / 1e3:.3f} - {distance[-1] / 1e3:.3f} km")

if T_advance > T_covered:
    raise ValueError(
        f"Gap in coverage: advance {T_advance:.2f} s exceeds the covered "
        f"{T_covered:.2f} s."
    )
if n_retain >= n_files:
    raise ValueError(
        f"Overlap {T_overlap:.2f} s requires retaining {n_retain} of "
        f"{n_files} files. Increase n_files."
    )
print("Coverage is gap free.\n")

# %% VALIDATE METADATA CONSISTENCY ACROSS FILES
ref_values = {
    "fs": fs,
    "dx": dx,
    "distance_start": distance_start,
    "channel_start": original_channel_start,
    "channel_end": original_channel_end,
}
for filepath in file_list:
    meta_i = read_h5(filepath)
    for key, ref_val in ref_values.items():
        if not np.isclose(meta_i[key], ref_val):
            raise ValueError(f"Incompatible HDF5 metadata: {key} in {filepath}")
    if meta_i["data"].shape[0] != n_channels:
        raise ValueError(f"Different channel count in {filepath}")
    # Allow a small per-file sample-count difference (e.g. 5000 vs 5001):
    # buffer timing is derived from the actual concatenated time axis, so a
    # one-sample discrepancy between files does not invalidate the plan.
    if abs(meta_i["data"].shape[1] - n_samples_first) > 1:
        raise ValueError(
            f"Sample count differs by more than one in {filepath} "
            f"({meta_i['data'].shape[1]} vs {n_samples_first})"
        )
    del meta_i

# %% SLIDING-WINDOW KVP ANALYSIS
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

data_list = []
time_list = []
buffer_files = []
samples_buffer = 0
previous_end = None
target_samples = int(round(T_buffer * fs))

all_picks = []
covered_intervals = []
n_buffers_processed = 0
n_gaps_detected = 0

for filepath in file_list:
    h5_i = read_h5(filepath)
    data_i = h5_i["data"]
    tini = h5_i["unix_time_start"]
    n_samples = data_i.shape[1]
    time_i = tini + np.arange(n_samples) / fs

    # Check temporal continuity: restart the window on an acquisition gap
    if previous_end is not None:
        tolerance = max(1e-3, 0.5 / fs)
        if not np.isclose(tini, previous_end, rtol=0, atol=tolerance):
            print(
                f"\nGap detected before {os.path.basename(filepath)} "
                f"({tini - previous_end:+.3f} s). "
                f"Discarding incomplete buffer ({samples_buffer / fs:.1f} s)."
            )
            n_gaps_detected += 1
            data_list = []
            time_list = []
            buffer_files = []
            samples_buffer = 0

    data_list.append(data_i)
    time_list.append(time_i)
    buffer_files.append(os.path.basename(filepath).split(".")[0])
    samples_buffer += n_samples
    previous_end = tini + n_samples / fs

    # Process the buffer once it is complete (>= tolerates a one-sample
    # difference between files).
    if samples_buffer >= target_samples:
        n_buffers_processed += 1

        data_buffer = np.concatenate(data_list, axis=1)
        time_buffer = np.concatenate(time_list)

        # Filtering chain identical to 0_KVP_application_demo.py
        data_buffer = SigFilt_HP(data_buffer, fs, nfilt, fmin_filt)
        data_buffer = SigFilt_LP(data_buffer, fs, nfilt, fmax_filt)
        data_buffer, _ = CMremover(data_buffer)
        data_buffer = np.ascontiguousarray(data_buffer, dtype=np.float64)

        t0 = float(time_buffer[0])
        T_buffer_actual = data_buffer.shape[1] / fs
        t_cover_lo = t0 + t_cf
        t_cover_hi = t0 + T_buffer_actual - t_edge
        covered_intervals.append((t_cover_lo, t_cover_hi, buffer_files[0]))

        df_buffer = run_kvp_das(
            data=data_buffer,
            fs=fs,
            distance=distance,
            unix_time_start=t0,
            array_indices=array_indices,
            channel_indices=channel_indices,
            kvp_picker=kvp_picker,
            show_progress=False,
        )

        if not df_buffer.empty:
            # Source file of each pick, resolved element by element.
            file_indices = np.clip(
                ((df_buffer["unix_time"] - t0) // file_duration).astype(int),
                0,
                len(buffer_files) - 1,
            )
            source_names = np.asarray(buffer_files, dtype=object)[file_indices]
            df_buffer["Filename"] = [name + ".h5" for name in source_names]

            # Hard edge filter plus the selection band
            df_buffer = df_buffer[
                (df_buffer["unix_time"] >= t_cover_lo)
                & (df_buffer["unix_time"] < t_cover_hi)
                & (df_buffer["Lowest_band"] >= fmin_LB)
                & (df_buffer["Highest_band"] <= fmax_HB)
            ]
            if not df_buffer.empty:
                all_picks.append(df_buffer)

        del data_buffer, time_buffer

        # SLIDING WINDOW: retain the last n_retain files to cover both edges
        data_list = data_list[-n_retain:]
        time_list = time_list[-n_retain:]
        buffer_files = buffer_files[-n_retain:]
        samples_buffer = sum(d.shape[1] for d in data_list)

# %% CONSOLIDATE PICKS
if all_picks:
    df_picks = pd.concat(all_picks, ignore_index=True)
    df_picks = df_picks.sort_values("unix_time").reset_index(drop=True)
    # Normalise relative time to the global acquisition start
    df_picks["time_rel"] = df_picks["unix_time"] - unix_time_start
else:
    df_picks = pd.DataFrame(
        columns=[
            "Channel", "Distance_km", "Number_bands",
            "Lowest_band", "Highest_band", "time_rel", "unix_time",
            "Filename",
        ]
    )

print("\n=== KVP DEBUG ===")
print(f"Buffers processed: {n_buffers_processed}")
print(f"Acquisition gaps:  {n_gaps_detected}")
print(f"Total picks:       {len(df_picks)}")
if not df_picks.empty:
    print(df_picks.head(10))
    print("Time range:", df_picks["time_rel"].min(), df_picks["time_rel"].max())
    print("Spatial range:", df_picks["Distance_km"].min(), df_picks["Distance_km"].max())
else:
    print("KVP DID NOT RETURN ANY PICKS.")

# %% COVERAGE VERIFICATION
print("\n=== COVERAGE VERIFICATION ===")
if not covered_intervals:
    print("No complete buffer was processed.")
else:
    covered_intervals.sort(key=lambda x: x[0])
    union_lo = covered_intervals[0][0]
    union_hi = covered_intervals[0][1]
    gaps = []
    for lo, hi, first_file in covered_intervals[1:]:
        if lo > union_hi:
            gaps.append((union_hi, lo, first_file))
            union_hi = hi
        else:
            union_hi = max(union_hi, hi)
    total_covered = sum(hi - lo for lo, hi, _ in covered_intervals)
    span = covered_intervals[-1][1] - covered_intervals[0][0]
    print(f"Buffers processed:   {len(covered_intervals)}")
    print(f"Total span:          {span:.2f} s")
    print(f"Total covered:       {total_covered:.2f} s")
    print(f"Gaps detected:       {len(gaps)}")
    if gaps:
        print("\nUNCOVERED INTERVALS:")
        for g_lo, g_hi, first_file in gaps:
            print(f"  {g_lo:.3f} -> {g_hi:.3f}  ({g_hi - g_lo:.3f} s)  before buffer {first_file}")
    else:
        print("Coverage is continuous. No gaps.")

# %% REPRESENTING THE DATA
# Concatenate every file (already filtered above per buffer is not reused here):
# rebuild the full filtered record for the heatmap so the figure matches the
# original 0_KVP_application_demo.py output.
#
# EDGE EFFECT NOTE (for the reader): this figure shows the RAW filtered record,
# so it spans the full acquisition. KVP, however, cannot pick in the first
# t_cf seconds and the last t_edge seconds of the record: it needs a complete
# kurtosis window on both sides of a pick (t_cf at the start is enforced by the
# library, t_edge = t_cf + filter tails is the margin we discard at the end).
# Those edge seconds are analysed as part of the sliding window only when a
# following buffer covers them; at the very start and very end of the record
# there is no neighbouring buffer, so no picks are expected there. This is
# expected behaviour, not a bug: the two most obvious notes at the edges are
# intentionally not picked.
print(
    f"\nNOTE (KVP edge effect): the first {t_cf:.2f} s and the last "
    f"{t_edge:.2f} s of the record are not analysed by KVP "
    f"(needs a full kurtosis window on both sides of a pick). "
    f"No picks are expected in those edge intervals."
)
data = np.concatenate([read_h5(p)["data"] for p in file_list], axis=1)
n_time = data.shape[1]
time = np.arange(n_time) * (1.0 / fs)
duration_original = n_time / fs

data = SigFilt_HP(data, fs, nfilt, fmin_filt)
data = SigFilt_LP(data, fs, nfilt, fmax_filt)
data, _ = CMremover(data)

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
plt.show()
plt.close(fig)

# %% SAVE CSV IN THE SAME DIRECTORY AS THE HDF5
# Output filename
output_filename = (
    os.path.splitext(os.path.basename(file_list[0]))[0]
    + ".csv"
)
output_file = os.path.join(
    os.path.dirname(os.path.abspath(file_list[0])),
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
    f.write(f"\n# File 1: {os.path.basename(file_list[0])}")
    f.write(f"\n# File 2: {os.path.basename(file_list[-1])}")
    f.write(
        f"\n# output_file: "
        f"{output_filename}\n"
    )

    f.write(
        "#\n"
    )

    # Sliding-window metadata:
    f.write(
        "# SLIDING-WINDOW PROCESSING\n"
    )
    f.write(f"# n_files_window = {n_files}\n")
    f.write(f"# file_duration_s = {file_duration:.12g}\n")
    f.write(f"# T_buffer_s = {T_buffer:.12g}\n")
    f.write(f"# T_covered_s = {T_covered:.12g}\n")
    f.write(f"# T_advance_s = {T_advance:.12g}\n")
    f.write(f"# t_cf_s = {t_cf:.12g}\n")
    f.write(f"# t_fir_s = {t_fir:.12g}\n")
    f.write(f"# t_edge_s = {t_edge:.12g}\n")
    f.write(f"# fc_min_Hz = {fc_min:.12g}\n")
    f.write(f"# buffers_processed = {n_buffers_processed}\n")
    f.write(f"# acquisition_gaps = {n_gaps_detected}\n")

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
