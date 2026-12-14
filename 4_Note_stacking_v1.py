# %% ============================================================================
# NOTE REPRESENTATION: XNCC ALIGNMENT, ROBUST STACKING AND INSTANTANEOUS
# ATTRIBUTES FOR EVERY KVP CLUSTER
#
# Structure of this file, and why it is like this:
#
#   Every "# %%" block below is at module level and is one cell. Nothing is nested
#   inside a loop or a function, so each cell can be run on its own.
#
#   The CALCULATION lives in src/note_stacking.py: pure functions, no matplotlib,
#   no file writes. This file owns loading, the cluster loop, the figures and the
#   output tables.
#
#   The cluster loop is a plain "for" over groupby("cluster_id"). Each iteration
#   produces that cluster's variables; the figures are functions that receive what
#   they draw and return nothing.
#
#   To work interactively on one cluster, run the loading cells, then set
#   ONLY_CLUSTER below to its id and run the loop cell once.
# %% ============================================================================

# %% IMPORTS
# Standard library
import os

# Third-party libraries
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import scipy as scp
import h5py

# Explicit module import, NOT `from config.parameters import *`.
#
# Why this is not a star import. The star import gave no way to tell which names the driver
# depended on, and in an interactive kernel it failed at RUN TIME, deep inside the cluster
# loop, with `NameError: name 'pilot_n_channels' is not defined` whenever the import cell had
# not been run in the current kernel. A qualified import fails at IMPORT time instead, which
# is the only point at which a missing parameter can be reported usefully.
#
# It also hides a real hazard: config.parameters defines 84 names and this driver uses 21 of
# them. The other 63 belong to the KVP, clustering and positioning stages, and several collide
# by name with things a note-stage script might otherwise mean. Importing all 84 into the
# driver's namespace made those collisions invisible.
#
# Why the alias is `das_params` and not `params`. It was `params` first, and that produced a
# second failure in the user's kernel: `AttributeError: module 'config.parameters' has no
# attribute 'pilot_n_channels'`. The module itself is fine — a clean process reports the
# attribute — so the object bound to `params` in that kernel was NOT this module. `params` is an
# extremely common variable name, and this repository already uses it as a plain variable
# (2_Note_characterization_features_demo_v1.py:321). A short generic alias living in the kernel's
# __main__ namespace can be rebound by any other cell the user has run, and then every
# `params.X` lookup resolves against the wrong object. `das_params` is specific enough that an
# accidental rebinding is not plausible, and a collision would be visible at a glance.
import config.parameters as das_params
print("FLAG extend_stack_off_pick =", das_params.extend_stack_off_pick)
# das_params.extend_stack_off_pick = True 
# das_params.cc_threshold = 0.3

plot_config = das_params.PlotConfig()

from src.utils import files_list_creator
from src.signal_functions import SigCut
from src.spectrogram_analysis import (
    NFFTselector,
    spectrogram_analysis_nfft,
)

# The calculation. Nothing in this file computes a note attribute directly.
from src.note_stacking import (
    STACK_METHODS,
    filter_array,
    map_picks_to_array,
    extract_windows,
    normalise_for_stacking,
    pilot_seeds,
    delay_window,
    align_and_stack,
    build_stacks,
    note_window,
    envelope_threshold_times,
    note_attributes,
    stack_quality,
    make_tables,
    extend_pool_with_offpick,
)
from src.stacking import instantaneous_attributes

SCRIPT_NAME = "4_Note_stacking_v1.py"

# Output layout. Everything this script writes goes under one directory named after the
# script, inside das_params.output_results, so a run is self-contained and cannot mix with
# the output of the other pipeline stages that share ./results.
#
# Three levels, and the split is by what a figure SHOWS, not by where in the file it is
# written:
#   ALIGNED_FIG_DIR  the three figures about how the traces were aligned and whether the
#                    stack can be trusted (Horne fig. 6, delay/stack, trace-trace cc).
#   PILOT_FIG_DIR    the two figures about the shape of the stacked pilot itself
#                    (Horne fig. 7, and its spectrogram as context).
#   OUTPUT_ROOT      everything that is not a per-cluster alignment or pilot view: the picks
#                    overview, the cross-cluster figures, the polarity map, the CSVs.
#
# These directories are created here and not in config.parameters because that module is
# shared by all five pipeline stages and owns only ./results itself (its line 181).
# exist_ok=True is what keeps every cell re-runnable in a kernel with state.
OUTPUT_ROOT = os.path.join(
    das_params.output_results, os.path.splitext(SCRIPT_NAME)[0])
ALIGNED_FIG_DIR = os.path.join(OUTPUT_ROOT, "aligned_traces_and_correlation")
PILOT_FIG_DIR = os.path.join(OUTPUT_ROOT, "pilot_waveform_features")
for _output_directory in (OUTPUT_ROOT, ALIGNED_FIG_DIR, PILOT_FIG_DIR):
    os.makedirs(_output_directory, exist_ok=True)

# Set to a cluster id to work on that cluster alone in an interactive session.
# None means "every cluster", which is what the batch run uses.
ONLY_CLUSTER = None

# Diagnostic for the off-pick extension. When True (and extend_stack_off_pick is on), each
# cluster prints the |cc| distribution of the evaluated off-pick channels, so a run that adds 0
# channels can be read as "no candidate cleared the threshold" rather than "the flag did nothing".
# Off by default: it is a debugging aid, not part of the normal output.
extend_diagnostic = False

# Window geometry now lives in config.parameters (Stack_Tw, Stack_Tw_before). These aliases keep
# the local names used throughout the figure and loop code pointing at the single source of truth.
Stack_Tw = das_params.Stack_Tw
Stack_Tw_before = das_params.Stack_Tw_before

# %% FIGURE FUNCTIONS
# Every figure is a function that receives what it draws and writes one PNG. They read
# nothing from the loop's namespace, which is what makes it possible to re-run a single
# figure over already computed variables without recomputing the cluster.

STACK_COLOURS = {"mean": "tab:blue", "median": "tab:orange", "pws": "tab:red"}


def plot_cluster_overview(cluster_id, data_filt, time_rel, distance, cluster_picks,
                          fs, plot_config, output_dir):
    """Time-distance view of the filtered array with the cluster's picks on it.

    Saves and closes the figure; returns nothing. Nothing in this file calls plt.show():
    see the note at the end of the cluster loop.

    output_dir : str
        Directory for the PNG. This one goes in OUTPUT_ROOT, not in a per-cluster figure
        subdirectory: it shows the whole array and where the cluster sits in it, which is
        the overview a reader needs before any of the alignment figures.
    """
    vmin, vmax = -0.5, 1
    extent = [time_rel[0], time_rel[-1], distance[0] * 1e-3, distance[-1] * 1e-3]

    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(
        data_filt, aspect="auto", cmap="jet", origin="lower",
        vmin=vmin, vmax=vmax, extent=extent,
    )

    color = "red"
    ax.scatter(
        cluster_picks["t_concat_rel"], cluster_picks["Distance_km"],
        s=15, marker=".", color=color, alpha=0.9, zorder=5,
    )

    # Bounding box of the selected cluster
    t_lo, t_hi = cluster_picks["t_concat_rel"].min(), cluster_picks["t_concat_rel"].max()
    d_lo, d_hi = cluster_picks["Distance_km"].min(), cluster_picks["Distance_km"].max()
    ax.add_patch(Rectangle(
        (t_lo, d_lo), max(t_hi - t_lo, 1.0 / fs), max(d_hi - d_lo, 1e-6),
        fill=False, edgecolor=color, linewidth=plot_config.linewidth, zorder=6,
    ))
    ax.text(
        t_lo, d_hi, f"{cluster_id}", color=color, fontsize=plot_config.legend_size,
        fontweight="bold", va="bottom", ha="left", zorder=7,
    )

    ax.set_xlabel("Time from first HDF5 of chunk [s]", fontsize=plot_config.label_size)
    ax.set_ylabel("Distance along the cable [km]", fontsize=plot_config.label_size)
    ax.set_title(
        f"{len(cluster_picks)} picks in cluster {cluster_id}",
        fontsize=plot_config.title_size,
    )
    ax.tick_params(axis="both", labelsize=plot_config.tick_size)
    ax.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Nanostrain (n$\epsilon$)", fontsize=plot_config.label_size)
    cbar.ax.tick_params(labelsize=plot_config.tick_size)

    # Keep the full temporal and spatial extent of the selected HDF5 files
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"Picks_overview_cluster{cluster_id}.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_alignment_selection(cluster_id, aligned, selected, stack_channels, cc_values,
                             pilots, stack_result, signal_t, n_stacking, n_used,
                             cc_threshold, stack_method, plot_config, output_dir,
                             is_extra=None):
    """Aligned traces and correlation marginal (as Horne et al. 2025, Fig. 6).

    Trimmed to what this figure is for: reading the selection. It shows the traces that
    entered the stack as a wiggle, each trace's correlation coefficient against the pilot
    as a marginal bar right next to it, the three stacks, and how the selection converged.

    Two panels were dropped. The wiggle of ALL traces, rejected included, is redundant
    with the superposed-traces panel of the alignment figure, and the cc-versus-channel
    scatter plotted the same variable against the same axis as the marginal here; the
    marginal is the one kept because it is aligned row by row with the traces it describes.

    is_extra : np.ndarray, optional
        Boolean mask, True on traces added by the off-pick extension. Those traces are drawn in
        RED (wiggle and cc marginal) so a reader can see which arrivals came from the hyperbola
        prediction rather than a KVP pick. None (the default) means no extension was run.
    """
    if is_extra is None:
        is_extra = np.zeros(n_stacking, dtype=bool)
    is_extra = np.asarray(is_extra, dtype=bool)
    fig = plt.figure(figsize=(14, 10))
    # 70/30, not 50/50: the wiggle panel carries up to 257 channels and needs the height;
    # the stack comparison below it is three curves and reads fine in a narrow band.
    gs = fig.add_gridspec(
        2, 3, width_ratios=[1, 1, 0.16], height_ratios=[7, 3], wspace=0.22, hspace=0.28
    )
    wiggle_scale = 0.5
    y_pos = np.arange(n_stacking)

    def wiggle(axis, mask, title, highlight=True):
        """Plot traces as wiggle lines, rejected ones thin and grey, kept ones in colour.

        Kept off-pick traces are red; kept KVP traces are black; rejected traces are grey.
        """
        for i in range(n_stacking):
            if not mask[i]:
                continue
            trace = aligned[i]
            amplitude = np.max(np.abs(trace))
            if amplitude == 0:
                continue
            kept = selected[i]
            if not kept:
                colour, width, alpha = "grey", 0.4, 0.4
            elif is_extra[i]:
                colour, width, alpha = "tab:red", 1.1, 0.95
            else:
                colour, width, alpha = "black", 0.9, 0.85
            axis.plot(
                signal_t, y_pos[i] + wiggle_scale * trace / amplitude,
                color=colour, linewidth=width, alpha=alpha,
            )
            if highlight and kept:
                envelope = np.abs(scp.signal.hilbert(trace / amplitude))
                axis.fill_between(
                    signal_t, y_pos[i], y_pos[i] + wiggle_scale * envelope,
                    color="indianred" if is_extra[i] else "steelblue", alpha=0.35, linewidth=0,
                )
        axis.axvline(0, color="red", linestyle="--", linewidth=1.0, alpha=0.8)
        axis.set_ylim(n_stacking, -1)
        axis.set_xlim(signal_t[0], signal_t[-1])
        axis.set_title(title, fontsize=plot_config.title_size - 2)
        axis.set_xlabel("Time relative to KVP pick [s]", fontsize=plot_config.label_size - 2)
        axis.set_ylabel("DAS channel", fontsize=plot_config.label_size - 2)
        axis.set_yticks(y_pos[:: max(1, n_stacking // 20)])
        axis.set_yticklabels(stack_channels[:: max(1, n_stacking // 20)],
                             fontsize=plot_config.tick_size - 2)
        axis.tick_params(axis="x", labelsize=plot_config.tick_size)
        axis.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
        if is_extra.any():
            axis.plot([], [], color="tab:red", linewidth=1.1,
                      label=f"off-pick channels ({int(is_extra.sum())})")
            axis.plot([], [], color="black", linewidth=0.9, label="KVP-picked channels")
            axis.legend(fontsize=plot_config.legend_size - 2, loc="lower right")

    wiggle(
        fig.add_subplot(gs[0, :2]), selected,
        f"Aligned and selected - {n_used} traces (|cc| >= {cc_threshold})",
    )

    # Correlation coefficient as a marginal plot to the right
    ax_cc = fig.add_subplot(gs[0, 2])
    for i in range(n_stacking):
        if not selected[i]:
            colour, alpha = "grey", 0.4
        elif is_extra[i]:
            colour, alpha = "tab:red", 0.95
        else:
            colour, alpha = "tab:blue", 0.9
        ax_cc.barh(y_pos[i], cc_values[i], height=1.0, color=colour, alpha=alpha)
    ax_cc.axvline(cc_threshold, color="red", linestyle="--", linewidth=1.0)
    ax_cc.axvline(-cc_threshold, color="red", linestyle="--", linewidth=1.0)
    ax_cc.axvline(0, color="black", linewidth=0.6)
    ax_cc.set_ylim(n_stacking, -1)
    ax_cc.set_xlim(-1, 1)
    ax_cc.set_title("cc", fontsize=plot_config.title_size - 2)
    ax_cc.set_xlabel("cc [a.u.]", fontsize=plot_config.label_size - 2)
    ax_cc.tick_params(axis="both", labelsize=plot_config.tick_size - 2)
    ax_cc.grid(True, axis="x", linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)

    # Stacked pilot in amplitude: mean, median and PWS compared. Each stack is drawn on
    # its own peak. The shared-scale comparison, which is the one that matters for note
    # type, is in the attributes figure; here the point is waveform shape. The best single
    # trace is not drawn: it is on the attributes figure, and on this panel it only
    # competes with the stacks for attention.
    ax_stack = fig.add_subplot(gs[1, :2])
    for name, pilot_i in pilots.items():
        ax_stack.plot(
            signal_t, pilot_i / np.max(np.abs(pilot_i)),
            linewidth=1.6 if name == stack_method else 1.0, label=name,
        )
    ax_stack.axvline(0, color="red", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_stack.set_xlabel("Time relative to KVP pick [s]", fontsize=plot_config.label_size)
    ax_stack.set_ylabel("Amplitude [unit peak]", fontsize=plot_config.label_size)
    ax_stack.set_title(
        f"Stacked pilot - cluster {cluster_id} - {n_used}/{n_stacking} traces",
        fontsize=plot_config.title_size,
    )
    ax_stack.legend(fontsize=plot_config.legend_size, ncol=3)
    ax_stack.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
    ax_stack.tick_params(axis="both", labelsize=plot_config.tick_size)

    # Convergence of the selection across iterations
    ax_iter = fig.add_subplot(gs[1, 2])
    ax_iter.plot(
        np.arange(1, len(stack_result["n_selected"]) + 1),
        stack_result["n_selected"], marker="o", markersize=3, color="tab:blue",
    )
    ax_iter.axhline(n_stacking, color="grey", linestyle=":", linewidth=0.8)
    ax_iter.set_xlabel("Iteration", fontsize=plot_config.label_size - 3)
    ax_iter.set_ylabel("Traces in stack", fontsize=plot_config.label_size - 3)
    ax_iter.set_title("Convergence", fontsize=plot_config.title_size - 4)
    ax_iter.tick_params(axis="both", labelsize=plot_config.tick_size - 3)
    ax_iter.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)

    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir,
        f"Aligned_traces_and_correlation_marginal_cluster{cluster_id}.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_delay_and_stack(cluster_id, delays, max_delay, stack_channels, aligned, selected,
                         polarity, pilots, signal_t, n_stacking, n_used, n_rejected,
                         cc_pair_median, note_centre, note_tw, plot_config, output_dir,
                         is_extra=None, stack_stats=None):
    """Delay per channel, and the superposed traces against the three stacks.

    The traces are drawn AFTER the polarity and delay the pipeline applied to them, so this
    panel shows what actually enters the stack. Each trace is coloured by the polarity it
    received: solid blue for +1, dashed orange for -1. That split is the reason the panel is
    readable at all — once a trace has been flipped, it looks identical to one that never
    needed flipping, and without the colour there is no way to see that roughly 45% of the
    set arrived inverted.

    The traces are normalised individually on purpose. They enter the stack divided by
    their own noise scale, which leaves a peak range of roughly a factor of seven across a
    cluster, and on an absolute scale the stack would be visibly dominated by the loudest
    channels instead of showing the phase agreement that actually produced it.

    What the cloud of traces means. Each trace is drawn divided by its own peak, so the
    panel is about SHAPE and phase agreement, not amplitude. It does not collapse onto the
    stacks, and that is honest: the pairwise cc median among the selected traces, printed in
    the title, is ~0.5, so the traces agree only weakly. A control with 140 synthetic traces
    that ARE phase aligned gives mean/single amplitude 0.98; the same traces with a random
    +-0.10 s misalignment give 0.079; cluster 2 gives 0.15 against 1/sqrt(140) = 0.085. A
    panel where the traces collapsed onto the stacks would be the misleading one.

    The rejected traces are not drawn; they are in the CSV and printed per cluster. Worth
    recording what that costs: across the 12 clusters, 48 of the 125 rejected traces have a
    single-trace SNR above the median of the accepted ones, and the best rejected trace
    (18.02 dB) beats the best accepted one (17.12 dB). If the selection ever misbehaves,
    these traces have to be drawn again to diagnose it.

    is_extra : np.ndarray, optional
        Boolean mask, True on traces added by the off-pick extension. Their delay bars are drawn
        in RED so the predicted-arrival channels are distinguishable from the KVP-picked ones.
    stack_stats : dict, optional
        Output of ``stack_quality``. When given, each stack's legend entry carries its true peak
        in MAD units and its SNR in dB, because the curves themselves are drawn at unit peak only
        for legibility. Without it the legend can only say "unit peak", which hides the real scale.
    """
    if is_extra is None:
        is_extra = np.zeros(n_stacking, dtype=bool)
    is_extra = np.asarray(is_extra, dtype=bool)
    fig, axs = plt.subplots(2, 1, figsize=(13, 11),
                            gridspec_kw={"height_ratios": [1, 1.5]})

    # Bars from zero, not lines. The cluster does not sample every channel: the picks are
    # sparse along the channel axis, so a line joins points that are not neighbours in
    # space and draws bridges across the gaps.
    bar_width = float(np.median(np.diff(np.sort(stack_channels)))) or 1.0

    delay_colours = np.where(is_extra, "tab:red", "tab:blue")
    axs[0].bar(stack_channels, delays * 1e3, width=bar_width, align="center",
               color=delay_colours, label="CC delay")
    axs[0].axhline(0, color="black", linewidth=0.8)
    axs[0].axhline(max_delay * 1e3, color="red", linestyle=":", label="search limit")
    axs[0].axhline(-max_delay * 1e3, color="red", linestyle=":")
    axs[0].set_ylabel("CC delay [ms]", fontsize=plot_config.label_size)
    axs[0].set_xlabel("DAS channel", fontsize=plot_config.label_size)
    axs[0].set_title(
        f"Delay measured by cross-correlation - cluster {cluster_id}",
        fontsize=plot_config.title_size,
    )
    if is_extra.any():
        axs[0].bar([], [], color="tab:red", label=f"off-pick channels ({int(is_extra.sum())})")
    axs[0].legend(fontsize=plot_config.legend_size)

    # Traces are drawn with their polarity ALREADY corrected, so what this panel shows is
    # what actually enters the stack. They are coloured by the polarity applied: solid blue
    # for +1, dashed orange for -1. Without the colour split the panel is unreadable,
    # because a trace inverted by the pipeline and one that was never inverted look
    # identical once aligned, and the whole point of the panel is to show that the
    # destructive interference seen before the correction is gone.
    for i in range(n_stacking):
        if not selected[i]:
            continue
        trace = aligned[i]
        peak = float(np.max(np.abs(trace)))
        if peak <= 0:
            continue
        inverted = polarity[i] < 0
        axs[1].plot(
            signal_t, trace / peak,
            color="tab:orange" if inverted else "tab:blue",
            linestyle="--" if inverted else "-",
            linewidth=0.6, alpha=0.3,
        )

    for name, trace in pilots.items():
        peak = float(np.max(np.abs(trace)))
        if peak <= 0:
            continue
        if stack_stats is not None and name in stack_stats:
            stats = stack_stats[name]
            scale_note = (f"peak {stats['peak_mad_units']:.2f} MAD, "
                          f"SNR {stats['snr_db']:.1f} dB")
        else:
            scale_note = "unit peak"
        axs[1].plot(
            signal_t, trace / peak, color=STACK_COLOURS.get(name, "black"),
            linewidth=1.8, label=f"{name} stack ({scale_note})",
        )

    axs[1].axvspan(
        note_centre - note_tw / 2.0, note_centre + note_tw / 2.0, color="tab:purple",
        alpha=0.10, label=f"Tw = {note_tw:.1f} s, centred on max. Hilbert envelope",
    )
    axs[1].axvline(0, color="red", linestyle="--", linewidth=1.0, alpha=0.8,
                   label="KVP pick")
    # One proxy entry per polarity so the colour split is explained in the legend. The
    # traces themselves are drawn without labels: 250 of them would fill the panel.
    n_inverted = int((np.asarray(polarity)[np.asarray(selected, dtype=bool)] < 0).sum())
    axs[1].plot([], [], color="tab:blue", linestyle="-", linewidth=0.9, alpha=0.6,
                label=f"selected traces, polarity +1 ({n_used - n_inverted})")
    axs[1].plot([], [], color="tab:orange", linestyle="--", linewidth=0.9, alpha=0.6,
                label=f"selected traces, polarity -1 ({n_inverted})")
    axs[1].set_ylabel("Amplitude [unit peak]", fontsize=plot_config.label_size)
    axs[1].set_xlabel("Time relative to KVP pick [s]", fontsize=plot_config.label_size)
    axs[1].set_title(
        f"Selected traces (polarity-corrected) and the three stacks - cluster {cluster_id}\n"
        f"{n_used} traces at unit peak, {n_inverted} inverted, pairwise cc median "
        f"{cc_pair_median:.2f} | {n_rejected} rejected "
        f"({100.0 * n_rejected / n_stacking:.1f}%, not shown)",
        fontsize=plot_config.title_size,
    )
    axs[1].set_xlim(signal_t[0], signal_t[-1])
    axs[1].legend(fontsize=plot_config.legend_size, loc="upper right")

    for axis in axs:
        axis.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
        axis.tick_params(axis="both", labelsize=plot_config.tick_size)

    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"Alignment_and_stack_cluster{cluster_id}.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_instantaneous_attributes(cluster_id, pilots, aligned, snr_single, stack_channels,
                                  signal_t, fs, stack_stats, decay_stats, note_centre,
                                  note_tw, note_decay_th, note_decay_db, decay_hold_s,
                                  stack_method, n_used, plot_config, output_dir):
    """Waveform, envelope and instantaneous frequency of each stack (Horne Fig. 7).

    The instantaneous frequency is the attribute that benefits most from stacking: on a
    single trace with SNR ~4 the Hilbert phase is not monotonic in the envelope minima, so
    f_i oscillates around the true value. With N aligned traces the coherent component
    grows ~N and the noise ~sqrt(N), so f_i is ~sqrt(N) times cleaner.

    Amplitude is on ONE shared scale, not per curve. Dividing each stack by its own maximum
    forces every curve to peak at 1.0 and removes the only axis on which the two fin whale
    note types differ: Horne et al. (2025, Fig. 7) separate Type 1 from Type 2 exactly
    there. The axis stays in arbitrary units, though, because the stacks are built from
    traces scaled by their own noise level, so their absolute amplitude is not a physical
    strain and could not be compared across clusters anyway. Each label carries its own
    peak in MAD units so nothing is hidden by framing the axis 0-1.
    """
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    attributes = {}
    # Fraction of the envelope maximum below which the instantaneous frequency is not
    # drawn. Outside the note the analytic signal approaches zero amplitude and the phase,
    # hence F, is meaningless.
    envelope_mask = 0.10
    amplitude_reference = max(float(np.max(np.abs(t))) for t in pilots.values())

    for name, trace in pilots.items():
        envelope, freq_inst = instantaneous_attributes(trace, fs, smooth_samples=11)
        attributes[name] = (envelope, freq_inst)
        style = dict(linewidth=1.8 if name == stack_method else 1.1)
        # Decay-cut indices for this stack, computed once so the frequency panel can split the
        # curve into the measured segment (solid) and the out-of-note tails (dashed, faded).
        (_t_rise, _t_decay, i_rise, i_decay,
         _re, _de) = envelope_threshold_times(
            signal_t, envelope, float(note_decay_th), decay_hold_s, fs
        )
        axs[0].plot(
            signal_t, trace / amplitude_reference,
            label=f"{name}: peak {stack_stats[name]['peak_mad_units']:.2f} MAD", **style,
        )
        # The envelope of an analytic signal has the same amplitude units as the signal, so
        # the same reference keeps this panel consistent with the one above it.
        axs[1].plot(
            signal_t, envelope / amplitude_reference,
            label=f"{name}: SNR {stack_stats[name]['snr_db']:.1f} dB", **style,
        )
        # angle(analytic)/dt is confined to [-fs/2, +fs/2] and WRAPS wherever the analytic
        # signal passes through zero amplitude, where the phase is undefined. Measured on
        # the median pilot: F reaches exactly -50.00 Hz = -fs/2 at a sample whose envelope
        # is 0.000 of its maximum. Plotting those samples makes a clean note look like an
        # upsweep and destroys the frequency diagnostic, so they are masked, not smoothed.
        valid = envelope >= envelope_mask * envelope.max()
        # The instantaneous frequency is only meaningful inside the note. The part of the
        # curve that runs before the first decay cut or after the last one is drawn dashed and
        # faded so it cannot be mistaken for the measured sweep; the segment between the two
        # marker balls is the solid, full-opacity part that the endpoints and slope refer to.
        inside_note = np.zeros(len(signal_t), dtype=bool)
        inside_note[i_rise:i_decay + 1] = True
        core = valid & inside_note
        tail = valid & ~inside_note
        axs[2].plot(signal_t[core], freq_inst[core], label=name, **style)
        axs[2].plot(signal_t[tail], freq_inst[tail], color=STACK_COLOURS[name],
                    linestyle="--", linewidth=style["linewidth"], alpha=0.35)

    # Single-trace reference: what the same attributes look like without stacking. The trace
    # is the one with the highest single-trace SNR, which is NOT the pilot and is not
    # necessarily near the apex: the cos^2(theta) directivity makes the closest channel one
    # of the weakest.
    best = int(np.argmax(snr_single))
    # snr_single is a peak-to-MAD RATIO, so the label must convert it to dB; printing the
    # raw ratio next to a "dB" unit would be wrong by 20 log10.
    env_single, _ = instantaneous_attributes(aligned[best], fs, smooth_samples=11)
    single_scale = float(np.max(np.abs(aligned[best])))
    axs[0].plot(
        signal_t, aligned[best] / single_scale, color="grey", linewidth=0.8, alpha=0.8,
        label=(f"Ref. trace ch. {stack_channels[best]} "
               f"(SNR {20 * np.log10(snr_single[best]):.1f} dB)"),
    )
    axs[1].plot(signal_t, env_single / float(np.max(env_single)),
                color="grey", linewidth=0.8, alpha=0.8)
    # The instantaneous frequency of a single trace is deliberately NOT plotted. At SNR ~4
    # the Hilbert phase is not monotonic and the curve is dominated by phase wraps; overlaid
    # on the stacked curves it only adds visual noise without conveying anything measurable.

    axs[0].axvspan(
        note_centre - note_tw / 2.0, note_centre + note_tw / 2.0, color="tab:purple",
        alpha=0.10, label=f"Tw = {note_tw:.1f} s, centred on max. Hilbert envelope",
    )
    axs[0].axvline(0, color="red", linestyle="--", linewidth=1.0, alpha=0.8,
                   label="KVP pick")
    for axis in axs:
        axis.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
        axis.tick_params(axis="both", labelsize=plot_config.tick_size)
        axis.legend(fontsize=plot_config.legend_size, loc="best")
    # The waveform panel is symmetric about zero: the pilot is an oscillation, not a
    # rectified quantity, and half of every cycle is below the axis.
    axs[0].set_ylim(-1, 1)
    # axs[0] carries three stack curves plus the Tw band and the KVP pick line, so five entries
    # in one column is tall enough to cover the traces. Redone here with three columns AFTER the
    # loop above, which sets the same legend on all three axes: the envelope and instantaneous
    # frequency panels have fewer entries and are fine in one column.
    axs[0].legend(fontsize=plot_config.legend_size, loc="best", ncol=3)

    # Mark the note-anchored measurement interval on the two panels where it is the actual
    # measurement basis. The decay threshold is drawn at note_decay_th of EACH stack's own
    # maximum: it is defined on the self-normalised envelope, so it is not on the shared
    # amplitude scale of this panel, and is labelled as such.
    for name, (envelope, _freq_inst) in attributes.items():
        colour = STACK_COLOURS[name]
        (_t_rise, _t_decay, i_rise, i_decay,
         _re, _de) = envelope_threshold_times(
            signal_t, envelope, float(note_decay_th), decay_hold_s, fs
        )
        axs[1].axhline(
            note_decay_th * float(envelope.max()) / amplitude_reference,
            color=colour, linestyle=":", linewidth=0.8, alpha=0.7,
        )
        axs[1].axvline(signal_t[i_rise], color=colour, linestyle="-.", linewidth=0.9,
                       alpha=0.8)
        axs[1].axvline(signal_t[i_decay], color=colour, linestyle="-.", linewidth=0.9,
                       alpha=0.8)
        axs[2].plot(
            [signal_t[i_rise], signal_t[i_decay]],
            [decay_stats[name]["f_rise"], decay_stats[name]["f_decay"]],
            "o", color=colour, markersize=6, markeredgecolor="black", markeredgewidth=0.5,
        )
        axs[2].axvline(signal_t[i_rise], color=colour, linestyle="-.", linewidth=0.9,
                       alpha=0.8)
        axs[2].axvline(signal_t[i_decay], color=colour, linestyle="-.", linewidth=0.9,
                       alpha=0.8)

    axs[0].set_ylabel("Amplitude [shared scale]", fontsize=plot_config.label_size)
    axs[0].set_title(
        f"Pilot waveforms - cluster {cluster_id} ({len(pilots)} stacks, {n_used} traces)\n"
        "the three stacks share one amplitude scale; label peaks are MAD units",
        fontsize=plot_config.title_size,
    )
    axs[1].set_ylabel("Envelope [shared scale]", fontsize=plot_config.label_size)
    axs[1].set_title("Hilbert envelope", fontsize=plot_config.title_size)
    axs[2].set_ylabel("Inst. frequency [Hz]", fontsize=plot_config.label_size)
    axs[2].set_xlabel("Time relative to KVP pick [s]", fontsize=plot_config.label_size)
    axs[2].set_title(
        "Instantaneous frequency (stacked pilots only)", fontsize=plot_config.title_size
    )

    # Rebuild the frequency legend carrying the numbers the A/B classification would use, so
    # the figure can be read without the console. The label states the two endpoints, the
    # slope and the interval they are measured over: the slope without its interval is not
    # interpretable, -7 Hz/s over 0.1 s and over 0.9 s are different notes.
    handles, labels = axs[2].get_legend_handles_labels()
    new_labels = []
    for label in labels:
        stats = decay_stats.get(label)
        if stats is None:
            new_labels.append(label)
            continue
        duration = stats["t_decay"] - stats["t_rise"]
        new_labels.append(
            f"{label}: {stats['f_rise']:.1f} → {stats['f_decay']:.1f} Hz, "
            f"{stats['slope_hz_s']:+.1f} Hz/s, Δt {duration:.2f} s"
        )
    axs[2].legend(handles, new_labels, fontsize=plot_config.legend_size, loc="upper right")
    axs[2].set_xlim(signal_t[0], signal_t[-1])
    # Clipped to the analysis band so the 12 cluster figures are directly comparable. Left on
    # autoscale, each figure chose its own limits from whatever the curve happened to reach, which
    # made them impossible to compare side by side.
    #
    # The clip is consistent with the mask applied upstream: outside the note, the instantaneous
    # frequency is angle(analytic)/dt and wraps at +-fs/2, reaching -50.00 Hz on samples whose
    # envelope is 0.000. Those samples are already masked, and anything between the band edge and
    # the wrap is now also off-axis. A curve that appears to touch the top of the panel is leaving
    # the filter band, not a feature of the note.
    axs[2].set_ylim(das_params.fmin_filt, das_params.fmax_filt)

    axs[1].text(
        0.02, 0.95,
        f"decay th. {note_decay_db:+.1f} dB = {note_decay_th:.3f} of peak",
        transform=axs[1].transAxes, fontsize=plot_config.legend_size,
        va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir,
                     f"Instantaneous_attributes_cluster{cluster_id}.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_cc_matrix(cluster_id, cc_matrix, stack_channels, selected, n_used, plot_config,
                   output_dir):
    """Trace-trace correlation matrix, quality control only.

    The alignment uses a single evolving pilot, not pairwise delays. A block structure
    along the channel axis would indicate sub-groups, e.g. two wavefronts.
    """
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(
        cc_matrix, cmap="jet", vmin=-1, vmax=1, origin="lower", aspect="auto",
        extent=[
            stack_channels[selected].min(), stack_channels[selected].max(),
            stack_channels[selected].min(), stack_channels[selected].max(),
        ],
    )
    ax.set_xlabel("DAS channel", fontsize=plot_config.label_size)
    ax.set_ylabel("DAS channel", fontsize=plot_config.label_size)
    ax.set_title(
        f"Trace-trace correlation - cluster {cluster_id} ({n_used} selected traces)",
        fontsize=plot_config.title_size,
    )
    ax.tick_params(axis="both", labelsize=plot_config.tick_size)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("cc [a.u.]", fontsize=plot_config.label_size)
    cbar.ax.tick_params(labelsize=plot_config.tick_size)
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir,
                     f"Trace_correlation_matrix_cluster{cluster_id}.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_pilot_spectrogram(cluster_id, pilot, fs, fmin, fmax, plot_config, output_dir):
    """Spectrogram of the stacked pilot. Secondary: the pilot is only ~Stack_Tw long."""
    NFFT_spect = int(NFFTselector(fs, das_params.Tres_max, das_params.Fres_max, das_params.Fvalid_max, over=das_params.overlap_bin)
                     .iloc[-1]["NFFT"])
    tspect, fspect, psd, _info = spectrogram_analysis_nfft(
        pilot, fs, NFFT_spect, overlap=das_params.overlap_bin, plotter=False
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(tspect, fspect, psd, cmap="jet", shading="auto")
    ax.set_xlabel("Time relative to KVP pick [s]", fontsize=plot_config.label_size)
    ax.set_ylabel("Frequency [Hz]", fontsize=plot_config.label_size)
    ax.set_title(
        f"Spectrogram of the stacked pilot - cluster {cluster_id}\n"
        f"NFFT={NFFT_spect} (overlap: {int(das_params.overlap_bin * 100)}%)",
        fontsize=plot_config.title_size,
    )
    # ax.set_ylim(fmin, fmax)
    ax.tick_params(axis="both", labelsize=plot_config.tick_size)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("PSD [dB re 1A$^2$/Hz]", fontsize=plot_config.label_size)
    cbar.ax.tick_params(labelsize=plot_config.tick_size)
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"Spectrogram_cluster{cluster_id}.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_stack_snr_by_cluster(summary, stack_method, plot_config, output_dir):
    """Stack SNR against cluster id, one axis per stacking estimator.

    This is the cross-cluster view of the three numbers printed in the legend of the envelope
    panel of plot_instantaneous_attributes, which is the only place they were shown before. That
    panel draws one cluster at a time, so the estimator comparison existed only inside a single
    cluster's figure and could not be read across clusters.

    One axis per estimator rather than three series on one axis. The three do not share a range:
    measured over the 12 example clusters, mean spans 12.8-40.3 dB and median 12.3-43.0 dB, while
    pws spans 19.8-81.8 dB. On a shared axis pws would stretch the scale and flatten the other two
    into the bottom third, which is exactly the comparison worth reading. Separate axes give each
    its own autoscaled range at no cost, since there is one panel per estimator anyway.

    Only the median line is drawn, and deliberately NOT the +-1 std band that
    plot_feature_by_cluster uses. The measured coefficient of variation of snr_stack_dB within one
    estimator is 28.5 % (median stack), against 1.9-12.3 % for the note descriptors those figures
    plot, and most of that spread is not the note: corr(snr_stack_dB, log10 n_used) = 0.80 over
    the 12 clusters, so 64 % of the variance is the size of the stack, which raises the peak by
    roughly sqrt(N) while lowering the stack's own pre-event MAD. A +-1 std band around a median
    would therefore look like a note-property envelope while mostly describing how many traces
    each cluster contributed. n_used is printed next to each cluster by the cell that calls this.

    Parameters
    ----------
    summary : pandas.DataFrame
        Concatenated per-stack summary, all estimators, as read from 4_note_stacking_summary.csv.
    stack_method : str
        Estimator named in the suptitle as the one the run treats as primary.
    plot_config : config.parameters.PlotConfig
        Font sizes.
    output_dir : str
        Where to write the PNG.

    Returns
    -------
    None

    Notes
    -----
    The y label is short and unrotated on purpose. A rotated label is as tall as the text is long,
    and the long form ("Stack SNR 20 log10(peak / MAD pre-event) [dB]") measures ~430 px against
    this figure's 690 px canvas; the long labels cut the y axis off in two earlier cross-cluster
    figures and tight_layout cannot shrink a label. The full definition goes in the suptitle.
    """
    figure, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    for axis, name in zip(axes, STACK_METHODS):
        frame = summary.loc[summary["stack"] == name].sort_values("cluster_id")
        values = pd.to_numeric(frame["snr_stack_dB"], errors="coerce")
        median = float(values.median())
        positions = np.arange(len(frame))
        axis.axhline(median, color="black", linewidth=0.9, linestyle="--",
                     label=f"median {median:.2f} dB")
        axis.plot(positions, values, "o-", color="tab:blue", markersize=6,
                  linewidth=0.9, zorder=3)
        axis.set_xticks(positions)
        axis.set_xticklabels([str(int(c)) for c in frame["cluster_id"]])
        axis.set_xlabel("cluster id", fontsize=plot_config.label_size)
        axis.set_ylabel("Stack SNR [dB]", fontsize=plot_config.label_size)
        axis.set_title(f"{name} stack", fontsize=plot_config.label_size - 2, loc="center")
        axis.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
        axis.tick_params(axis="both", labelsize=plot_config.tick_size)
        axis.legend(fontsize=plot_config.legend_size, loc="best")
        # Name the thinnest and fullest stacks: they are what explains most of the spread.
        if not frame["n_used"].empty:
            thin = frame.loc[frame["n_used"].idxmin()]
            full = frame.loc[frame["n_used"].idxmax()]
            axis.text(0.5, -0.30,
                      f"n used: {int(thin['n_used'])} (cluster {int(thin['cluster_id'])}) to "
                      f"{int(full['n_used'])} (cluster {int(full['cluster_id'])})",
                      transform=axis.transAxes, ha="center", va="top",
                      fontsize=plot_config.legend_size, style="italic")

    figure.suptitle(
        f"Stack SNR per cluster, 20 log10(peak / pre-event MAD) - primary estimator: "
        f"{stack_method}\n"
        "each axis has its own scale: pws is not three times cleaner than median, it has a "
        "different amplitude law (see peak_over_max_pre)",
        fontsize=plot_config.title_size,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(os.path.join(output_dir, "Stack_SNR_by_cluster.png"), dpi=150)
    plt.close(figure)


# %% CROSS-CLUSTER FEATURE COMPARISON
# Both figures below are built from the per-stack summary table, not from the waveforms, so they
# can be redrawn from the CSV alone. They answer one question: which descriptors are stable enough
# across clusters that a deviation would mean something.
#
# The v1 figure set is smaller than the v0 one. The v0 exploration drew three "by cluster" figures
# (frequency, shape, sweep) plus a three-panel scatter and an amplitude test; the sweep figure and
# the amplitude test are gone, and the surviving descriptors are regrouped into exactly two
# three-axis figures so every axis carries a descriptor that survived both the within-type spread
# and the change-of-estimator test. What is dropped and why:
#   f_center         - redundant with f_ini / f_end once the scatter pairs those two directly.
#   d_f_semitones    - "separation of the cuts in semitones": a second view of d_f_hz that is noisier
#                      (CV 27.9%) and harder to read than the Hz form, so it is dropped.
#   slope_raw_hz_s   - a quotient of two point values, no error bar, CV 30.1%; the sweep it measures
#                      is not significant on this data (|t| stays 0.6-2.1), so it is dropped.
#   slope_t          - the significance test for that same non-significant sweep; dropped with it.
#   amplitude test   - the raw-window amplitude does not separate the 12 clusters (1.4x, no gap), and
#                      the amplitude info lives in the per-channel CSV, so the figure and its table
#                      are removed.
#
# What these two figures CANNOT do is separate note type A from note type B. All 12 example clusters
# are the SAME type, so every spread shown here is within-type variability. That is the intended
# product: it is the floor a future type B has to stand clear of. Reading a cluster as "different"
# from these plots is reading it as an outlier against a single-type baseline, which is not the same
# as reading it as another type.
def _feature_frame(summary, stack_method):
    """Summary rows of one estimator, artefact rows removed, sorted by cluster id.

    Parameters
    ----------
    summary : pandas.DataFrame
        Concatenated per-stack summary, all estimators.
    stack_method : str
        Estimator to keep. The other two are stacking QC, not note descriptors.

    Returns
    -------
    pandas.DataFrame
        Rows of ``stack_method`` with ``fminmax_artefact`` rows dropped, sorted by cluster id.
    """
    frame = summary.loc[summary["stack"] == stack_method].copy()
    frame = frame.loc[~frame["fminmax_artefact"].astype(bool)]
    return frame.sort_values("cluster_id").reset_index(drop=True)


# Shared label tables. The CV numbers are measured over the 12 example clusters of the median
# stack (.temp/feature_spread.py); they are printed in the panel captions so a reader can weigh how
# much a departure means. The short forms are the rotated ylabels: a rotated label is as tall as the
# text is long, so the long form (with the CV) does not fit and is kept only in the caption.
_FEATURE_LABELS = {
    "f_ini": "Frequency at the first decay-level cut [Hz]  (CV 5.1%)",
    "f_end": "Frequency at the second decay-level cut [Hz]  (CV 1.9%)",
    "f_peak": "Frequency at the envelope peak [Hz]  (CV 4.0%)",
    "note_duration_s": "Note duration [s]  (CV 12.3%)",
    "d_f_hz": "Frequency drop between the two cuts [Hz]  (CV 28.5%)",
}
_FEATURE_SHORT = {
    "f_ini": "Freq. at 1st cut [Hz]",
    "f_end": "Freq. at 2nd cut [Hz]",
    "f_peak": "Freq. at peak [Hz]",
    "note_duration_s": "Duration [s]",
    "d_f_hz": "Freq. drop [Hz]",
}


def plot_feature_scatter(summary, stack_method, plot_config, output_dir):
    """One figure, three axes: the 1st-vs-2nd-cut scatter and the two cut frequencies per cluster.

    The v0 scatter drew three pairs (f_center/f_ini, f_center/f_end, f_ini/f_end). Only the last is
    kept, and its axes are swapped so the first cut is on the Y axis and the second on the X axis:
    a downsweep then reads top-left to bottom-right, which is the faster orientation to scan. The two
    line panels put the same two frequencies against cluster id, so the figure reads as one story:
    the scatter shows which clusters leave the cloud, the lines show which cluster and which cut is
    responsible.

    Parameters
    ----------
    summary : pandas.DataFrame
        Concatenated per-stack summary, all estimators.
    stack_method : str
        Estimator to plot.
    plot_config : config.parameters.PlotConfig
        Font sizes.
    output_dir : str
        Where to write the PNG.

    Returns
    -------
    None
    """
    frame = _feature_frame(summary, stack_method)

    figure, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))

    # Axis 1: scatter, f_ini on Y against f_end on X, each point annotated with its cluster id.
    axis = axes[0]
    axis.scatter(frame["f_end"], frame["f_ini"], s=52, zorder=3,
                 edgecolor="black", linewidth=0.6)
    for _, row in frame.iterrows():
        axis.annotate(f"{int(row['cluster_id'])}", (row["f_end"], row["f_ini"]),
                      textcoords="offset points", xytext=(6, 4),
                      fontsize=plot_config.tick_size)
    axis.set_xlabel(_FEATURE_SHORT["f_end"], fontsize=plot_config.label_size)
    axis.set_ylabel(_FEATURE_SHORT["f_ini"], fontsize=plot_config.label_size)
    axis.set_title("1st cut vs 2nd cut frequency",
                   fontsize=plot_config.label_size - 2, loc="center")
    axis.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
    axis.tick_params(axis="both", labelsize=plot_config.tick_size)

    # Axes 2 and 3: each cut frequency against cluster id, median and +-1 std reference.
    for axis, key in zip(axes[1:], ("f_ini", "f_end")):
        _draw_descriptor_vs_cluster(axis, frame, key, plot_config)

    figure.suptitle(
        f"Cross-cluster note frequencies ({stack_method} stack, {len(frame)} clusters)\n"
        "all clusters are the SAME note type: this is the within-type floor, not an A/B separation",
        fontsize=plot_config.title_size,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.84))
    figure.savefig(os.path.join(output_dir, "Features_scatter.png"), dpi=150)
    plt.close(figure)


def _draw_descriptor_vs_cluster(axis, frame, key, plot_config):
    """Draw one descriptor against cluster id with the median and +-1 std reference.

    The shaded band is +-1 std of the same-type distribution, so a point outside it is a 1-sigma
    departure measured against the only baseline this data can provide. The CV lives in the panel
    title (``_FEATURE_LABELS``), not the rotated ylabel, which is kept short so it fits.
    """
    values = pd.to_numeric(frame[key], errors="coerce")
    median = float(values.median())
    std = float(values.std())
    positions = np.arange(len(frame))
    axis.axhspan(median - std, median + std, color="grey", alpha=0.18,
                 label=f"median +/- 1 std ({len(frame)} same-type clusters)")
    axis.axhline(median, color="black", linewidth=0.9, linestyle="--",
                 label=f"median {median:.3f}")
    axis.plot(positions, values, "o-", color="tab:blue", markersize=6,
              linewidth=0.9, zorder=3)
    axis.set_xticks(positions)
    axis.set_xticklabels([str(int(c)) for c in frame["cluster_id"]])
    axis.set_xlabel("cluster id", fontsize=plot_config.label_size)
    axis.set_ylabel(_FEATURE_SHORT[key], fontsize=plot_config.label_size)
    axis.set_title(_FEATURE_LABELS[key], fontsize=plot_config.label_size - 2, loc="center")
    axis.grid(True, linewidth=plot_config.grid_width, alpha=plot_config.grid_alpha)
    axis.tick_params(axis="both", labelsize=plot_config.tick_size)
    axis.legend(fontsize=plot_config.legend_size, loc="best")


def plot_feature_by_cluster(summary, stack_method, plot_config, output_dir):
    """One figure, three axes: the note-shape descriptors per cluster.

    The v0 drew a separate "shape" and "sweep" figure. The sweep descriptors were dropped (the
    sweep is not measurable on this data), and the surviving shape descriptors are f_peak, the note
    duration and the frequency drop between the two decay cuts (d_f_hz, the "bandwidth" of the two
    cuts). d_f_hz replaces the old semitone separation, which was the same quantity in a noisier,
    harder-to-read unit.

    Parameters
    ----------
    summary : pandas.DataFrame
        Concatenated per-stack summary, all estimators.
    stack_method : str
        Estimator to plot.
    plot_config : config.parameters.PlotConfig
        Font sizes.
    output_dir : str
        Where to write the PNG.

    Returns
    -------
    None
    """
    frame = _feature_frame(summary, stack_method)

    figure, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    for axis, key in zip(axes, ("f_peak", "note_duration_s", "d_f_hz")):
        _draw_descriptor_vs_cluster(axis, frame, key, plot_config)

    figure.suptitle(
        f"Note shape descriptors per cluster ({stack_method} stack)",
        fontsize=plot_config.title_size,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(os.path.join(output_dir, "Features_by_cluster_shape.png"), dpi=150)
    plt.close(figure)



# %% LOAD KVP PICKS
csv_path = os.path.join(
    ".", "data_example",
    "2024_01_13_07h58m34s_HDAS_SAFE_DASWhaleCalls_example_selectedKVPpicks.csv",
)
KVP_selected_picks = pd.read_csv(csv_path, sep=";", comment="#")

print("\n=== KVP SELECTED PICKS ===")
print(f"Loaded file:       {csv_path}")
print(f"Number of picks:    {len(KVP_selected_picks)}")
print(f"Number of clusters: {KVP_selected_picks['cluster_id'].nunique()}")
picks_per_cluster = KVP_selected_picks.groupby("cluster_id").size()
print(
    f"Picks/cluster:      [{picks_per_cluster.min()},{picks_per_cluster.max()}] "
    f"(median = {picks_per_cluster.median():.0f})"
)

# %% LOAD THE ARRAY
# The HDF5 files are read here, once, and kept in memory. All 12 example clusters
# live in the same 3 files, so reading them per cluster meant 12 identical reads.
def read_h5(path):
    """Read one DAS HDF5 file into an array plus its acquisition metadata."""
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


all_h5_paths = files_list_creator(folder=das_params.input_dir, filesList_extension=".h5")
path_by_name = {os.path.basename(p): p for p in all_h5_paths}

# Files are concatenated in acquisition order, which is the order the picks refer to.
all_ordered_names = sorted(
    path_by_name,
    key=lambda n: float(h5py.File(path_by_name[n], "r").attrs["unix_time_start"]),
)
file_meta = {name: read_h5(path_by_name[name]) for name in all_ordered_names}

# Reference acquisition metadata (first file) for plots and the global time axis
ref_meta = file_meta[all_ordered_names[0]]
fs = ref_meta["fs"]
dx = ref_meta["dx"]
distance_start = ref_meta["distance_start"]
unix_time_start = ref_meta["unix_time_start"]
original_channel_start = ref_meta["channel_start"]
original_channel_end = ref_meta["channel_end"]
n_channels = ref_meta["data"].shape[0]

array_indices = np.arange(n_channels, dtype=int)
channel_indices = original_channel_start + array_indices
distance = distance_start + array_indices * dx

data_raw = np.concatenate([file_meta[n]["data"] for n in all_ordered_names], axis=1)
for name in all_ordered_names:
    if file_meta[name]["data"].shape[0] != n_channels:
        raise ValueError(
            f"{name}: {file_meta[name]['data'].shape[0]} channels, expected {n_channels}. "
            f"Concatenation along time requires a common channel count."
        )

# Sample offset where each concatenated file begins, and each file's own start time.
# Both are needed to place a pick: see src.note_stacking.map_picks_to_array.
file_time_start = {name: file_meta[name]["unix_time_start"] for name in all_ordered_names}
file_sample_offset = {}
offset = 0
for name in all_ordered_names:
    file_sample_offset[name] = offset
    offset += file_meta[name]["data"].shape[1]

print(
    f"\nArray loaded: {len(all_ordered_names)} file(s), "
    f"{n_channels} channels x {data_raw.shape[1]} samples, fs={fs} Hz, dx={dx} m"
)

# %% FILTER THE ARRAY
# Applied to the concatenated array, never file by file: see src.note_stacking.filter_array.
data_filt = filter_array(data_raw, fs, das_params.nfilt, das_params.fmin_filt, das_params.fmax_filt)

n_time = data_filt.shape[1]
dt = 1.0 / fs
unix_time = (np.arange(n_time) * dt) + unix_time_start
time_rel = unix_time - unix_time_start

# %% CLUSTER LOOP
# One iteration per cluster. Everything the figures and the tables need is rebound here,
# so an interactive session can stop at any point and inspect the names below.
channel_tables = []
summary_tables = []

cluster_ids = (
    sorted(KVP_selected_picks["cluster_id"].unique())
    if ONLY_CLUSTER is None
    else [ONLY_CLUSTER]
)
print(f"\nProcessing {len(cluster_ids)} cluster(s)")

for cluster_id, cluster_picks in KVP_selected_picks.groupby("cluster_id"):
    if cluster_id not in cluster_ids:
        continue

    cluster_picks = map_picks_to_array(
        cluster_picks, file_time_start, file_sample_offset, fs
    )
    selected_filenames = cluster_picks["Filename"].unique()
    selected_ordered_names = [
        name for name in all_ordered_names if name in set(selected_filenames)
    ]
    print(
        f"\n{'=' * 74}\n=== CLUSTER {cluster_id}: {len(cluster_picks)} picks "
        f"from {len(selected_ordered_names)} file(s), "
        f"channels {cluster_picks['Channel'].min()}-{cluster_picks['Channel'].max()}\n"
        f"{'=' * 74}"
    )

    # --- extraction -----------------------------------------------------------
    windows = extract_windows(
        data_filt, cluster_picks, fs, original_channel_start,
        window_s=Stack_Tw, before_s=Stack_Tw_before,
    )
    signal_matrix = windows["signal_matrix"]
    signal_channels = windows["signal_channels"]
    signal_t = windows["signal_t"]
    cluster_picks = windows["cluster_picks"]
    n_samples = windows["n_samples"]
    n_before = windows["n_before"]
    is_extra = np.zeros(signal_channels.size, dtype=bool)
    n_extra_candidates = 0
    print(f"Extracted signals: {signal_matrix.shape}")
    print(f"Number of channels: {len(signal_channels)}")
    print(f"Sampling frequency: {fs} Hz")

    # --- off-pick channel extension (optional) --------------------------------
    # When the flag is on, channels the hyperbola covers but KVP never picked are added to the
    # SAME pool that enters correlate_and_stack, so there is a single pass and the stack can only
    # gain traces. The candidates are correlated against the median pilot of the picked pool over
    # a window twice as long (2*Stack_Tw, same pre-pick lead) so the predicted-arrival error fits
    # inside the delay search, and only those clearing |cc| >= cc_threshold are kept. They are
    # flagged in is_extra so the figures can draw them in red.
    if das_params.extend_stack_off_pick:
        margin_channels = das_params.marginBB_y / dx
        extended = extend_pool_with_offpick(
            data_filt, windows, cluster_picks, fs, original_channel_start,
            distance, dx, margin_channels, das_params.cc_threshold,
            das_params.extend_max_lag_s, 2 * Stack_Tw, Stack_Tw_before,
        )
        signal_matrix = extended["signal_matrix"]
        signal_channels = extended["signal_channels"]
        is_extra = extended["is_extra"]
        # cluster_picks gains one synthetic row per accepted candidate (predicted arrival time,
        # NaN pick columns), sorted by channel to match the extended matrix rows. Downstream code
        # indexes it positionally against the traces, so it must stay row-aligned.
        cluster_picks = extended["picks"]
        n_extra_candidates = extended["n_candidates"]
        n_extra = int(is_extra.sum())
        print(
            f"Off-pick extension: {n_extra}/{n_extra_candidates} in-apex channels added "
            f"(|cc| >= {das_params.cc_threshold}, apex +/- {das_params.marginBB_y:.0f} m)"
        )
        # --- summary of picks and off-pick evaluation (check) ---------------------
        n_kvp = int((~is_extra).sum())
        n_extra_valued = n_extra_candidates
        n_extra_passed = int(is_extra.sum())
        print(
            f"[cluster {cluster_id}] KVP picks = {n_kvp}"
            + (
                f" | off-pick valorados = {n_extra_valued}, "
                f"pasaron |cc|>={das_params.cc_threshold} = {n_extra_passed}"
                if das_params.extend_stack_off_pick else
                " | flag OFF: no se valoran canales extra"
            )
        )
        if extend_diagnostic:
            all_cc = extended["all_cc"]["cc"].to_numpy()
            if all_cc.size:
                abs_cc = np.abs(all_cc)
                q = np.percentile(abs_cc, [50, 90, 95])
                print(
                    f"    off-pick |cc| distribution over {abs_cc.size} evaluated: "
                    f"max {abs_cc.max():.3f} | median {q[0]:.3f} | p90 {q[1]:.3f} | "
                    f"p95 {q[2]:.3f} | umbral {das_params.cc_threshold} | "
                    f"encima del umbral {int((abs_cc >= das_params.cc_threshold).sum())}"
                )
            else:
                print("    off-pick: no candidate reached the correlation step "
                      "(all failed the array-edge or noise-scale guard)")


    # --- normalisation --------------------------------------------------------
    stack_matrix, valid_scale, noise_scale = normalise_for_stacking(
        signal_matrix, n_before
    )
    stack_channels = signal_channels[valid_scale]
    is_extra = is_extra[valid_scale]
    stack_picks = cluster_picks.loc[valid_scale.nonzero()[0]].reset_index(drop=True)
    n_stacking, n_window = stack_matrix.shape
    print(f"Traces with a usable noise scale: {valid_scale.sum()}/{len(noise_scale)}")
    print(f"Matrix for stacking: {stack_matrix.shape}")

    seeds, snr_single = pilot_seeds(
        stack_matrix, n_before, fs, das_params.pilot_n_channels, das_params.pilot_min_snr
    )
    print(
        f"Single-trace SNR: min={snr_single.min():.2f} "
        f"median={np.median(snr_single):.2f} max={snr_single.max():.2f}"
    )
    print(
        f"Pilot seeds: {seeds.sum()} traces "
        f"(K={das_params.pilot_n_channels}, SNR >= {das_params.pilot_min_snr}) "
        f"-> channels {stack_channels[seeds].min()}-{stack_channels[seeds].max()}"
    )

    # --- alignment and stacking ----------------------------------------------
    max_delay = delay_window(
        cluster_picks, das_params.max_lag_s, das_params.max_lag_from_fit_rmse, das_params.max_lag_rmse_factor
    )
    if das_params.max_lag_from_fit_rmse:
        cluster_rmse = float(cluster_picks["rmse"].iloc[0])
        print(
            f"\nDelay window from the pick error: cluster fit RMSE = {cluster_rmse:.3f} s "
            f"(r2 = {float(cluster_picks['r2'].iloc[0]):.3f})\n"
            f"  {das_params.max_lag_rmse_factor:g} x RMSE = {das_params.max_lag_rmse_factor * cluster_rmse:.3f} s, "
            f"clamped to {max_delay:.3f} s"
        )
    print(f"\n=== CORRELATE AND STACK (cluster {cluster_id}) ===")
    print(
        f"cc_threshold={das_params.cc_threshold}  max_delay={max_delay} s  "
        f"n_iterations={das_params.n_stack_iter}  polarity_flip={das_params.allow_polarity_flip}"
    )

    stack_result = align_and_stack(
        stack_matrix, fs, seeds, das_params.cc_threshold, max_delay, das_params.n_stack_iter,
        das_params.stack_method, das_params.allow_polarity_flip, das_params.stack_fmin, das_params.stack_fmax,
    )
    cc_values = stack_result["cc"]
    delays = stack_result["delays"]
    polarity = stack_result["polarity"]
    selected = stack_result["selected"]
    aligned = stack_result["aligned"]
    pilot = stack_result["pilot"]

    n_used = int(selected.sum())
    n_rejected = n_stacking - n_used
    print(
        f"\nStack: {n_used}/{n_stacking} traces "
        f"({100.0 * n_used / n_stacking:.1f}%)  |  "
        f"rejected: {n_rejected} ({100.0 * n_rejected / n_stacking:.1f}%)"
    )
    print(
        f"|cc| of selected: median={np.median(np.abs(cc_values[selected])):.3f}  "
        f"min={np.abs(cc_values[selected]).min():.3f}"
    )
    print(
        f"|cc| of rejected: median={np.median(np.abs(cc_values[~selected])):.3f}"
        if n_rejected else "No trace rejected"
    )
    n_flipped = int((polarity < 0).sum())
    print(
        f"Polarity flips: {n_flipped}/{n_stacking} "
        f"({100.0 * n_flipped / n_stacking:.1f}%)"
    )
    if n_flipped:
        flip_ch = stack_channels[polarity < 0]
        print(
            f"  flipped channels: {flip_ch.min()}-{flip_ch.max()} "
            f"(apex at channel {cluster_picks['y0'].iloc[0] / dx:.0f})"
        )
    print(
        f"Delay refinement vs KVP: median |delay| = {np.median(np.abs(delays)) * 1e3:.1f} ms"
        f"  max = {np.abs(delays).max() * 1e3:.1f} ms  (1 sample = {1e3 / fs:.0f} ms)"
    )

    # --- the stacks -----------------------------------------------------------
    built = build_stacks(
        aligned, selected, fs, das_params.stack_fmin, das_params.stack_fmax, das_params.max_lag_s, das_params.allow_polarity_flip
    )
    pilots = built["pilots"]
    cc_matrix = built["cc_matrix"]
    cc_pair_median = built["cc_pair_median"]

    # --- note window and attributes ------------------------------------------
    win = note_window(pilots, signal_t, fs, das_params.Note_Tw)
    note_centre = win["note_centre"]
    note_t = win["note_t"]
    note_tw = float(das_params.Note_Tw)
    print(
        f"\nNote window ({note_tw:.2f} s, centred on the median-pilot envelope maximum):"
        f"\n  envelope peak at t = {note_centre:+.3f} s relative to the KVP pick"
        f"\n  window: t = {note_t[0]:+.3f} s to {note_t[-1]:+.3f} s ({len(note_t)} samples)"
    )
    if win["touches_edge"]:
        print(
            "  NOTE: the visualisation window touches the edge of the extracted trace. This "
            "does not affect the measured attributes, which are anchored to the envelope "
            "maximum and the decay threshold, but part of the panel is cut."
        )

    print(
        f"\nFrequency at the decay threshold "
        f"(note_decay_db = {das_params.note_decay_db:+.1f} dB, i.e. {das_params.note_decay_th:.3f} of the "
        f"envelope peak, hold = {das_params.decay_hold_s:.2f} s):"
    )
    print(f"  {'stack':>7} {'t_rise':>8} {'F_rise':>7} {'t_peak':>8} {'F_peak':>7} "
          f"{'t_decay':>8} {'F_decay':>7} {'dF':>7} {'edge':<6}")
    print(f"  {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>7} {'':<6}  "
          f"{'Fcen':>6} {'slope+/-SE':>14} {'t':>4} {'c':>5}")
    print(f"  {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>7} {'':<6}  "
          f"{'dF':>6} {'st':>6} {'rel':>6}  (separation of the two decay cuts)")

    decay_stats = note_attributes(
        pilots, signal_t, fs, note_centre, max_delay, float(das_params.note_decay_th),
        das_params.decay_hold_s, das_params.note_min_duration_s,
    )
    for name in STACK_METHODS:
        st = decay_stats[name]
        edge = ("R" if st["rise_is_edge"] else "-") + ("D" if st["decay_is_edge"] else "-")
        print(
            f"  {name:>7} {st['t_rise']:+8.3f} {st['f_rise']:7.2f} {st['t_peak']:+8.3f} "
            f"{st['f_peak']:7.2f} {st['t_decay']:+8.3f} {st['f_decay']:7.2f} "
            f"{st['d_f']:+7.2f} {edge:<6}"
        )
        print(
            f"  {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>7} {'':<6}  "
            f"{st['f_center']:6.2f} {st['slope_hz_s']:+7.1f}+/-{st['slope_se_hz_s']:5.1f} "
            f"t={st['slope_t']:3.1f} c={st['contrast']:4.1f}"
        )
        print(
            f"  {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>8} {'':>7} {'':>7} {'':<6}  "
            f"{st['d_f']:+6.2f} {st['d_f_semitones']:+6.2f} {st['d_f_relative']:6.3f}"
        )
    print("  F in Hz, times in s relative to the KVP pick. dF = F(t_decay) - F(t_rise).")
    print("  The decay level (note_decay_db) is an ENERGY criterion, so t_rise / t_decay mark where the note's")
    print("        power halves, NOT its duration. What they are for here is the frequency pair")
    print("        read at those two cuts: dF in Hz, in semitones (st) and relative to Fcen.")
    print("  edge: R = no threshold crossing found before the peak, so t_rise is the array edge;")
    print("        D = same for t_decay after it. Those markers measure nothing about the note.")
    print("  contrast: envelope at the peak over the median envelope outside the note interval.")
    print("        Below ~5 the interval is not separating a note from the background.")
    print("  slope: least-squares slope of the smoothed instantaneous frequency, with its block")
    print("        bootstrap error. |t| = |slope|/SE; below ~3 the sweep is NOT measurable and")
    print("        must not be used to classify the note. Measured over the 12 example clusters")
    print("        this |t| stays in 0.6-2.1 for every stack: no slope here is significant, and")
    print("        its sign even changes between estimators (cluster 7: +138 vs -135 Hz/s).")
    print("        Use dF, not the slope, to compare notes.")

    # --- stack quality --------------------------------------------------------
    stack_stats = stack_quality(pilots, n_before)
    print("\nStack peak and SNR, referenced to the pre-event noise of the stack:")
    print(f"  {'stack':>7} {'peak':>9} {'MAD_pre':>9} {'max_pre':>9} {'peak [MAD]':>11} "
          f"{'SNR [dB]':>9} {'peak/max_pre':>13}")
    for name, stats in stack_stats.items():
        print(f"  {name:>7} {stats['peak']:9.4f} {stats['mad_pre']:9.5f} "
              f"{stats['max_pre']:9.5f} {stats['peak_mad_units']:11.2f} "
              f"{stats['snr_db']:9.2f} {stats['peak_over_max_pre']:13.1f}")
    print("  SNR = 20 log10(peak / MAD_pre). It is a stacking quality control, not a note-type")
    print("  discriminator: measured over the 12 clusters it does not grow with the number of")
    print("  traces in the stack, because the background is stationary broadband noise.")
    print("  It is also not comparable between stacks: see the comment in src.note_stacking.")

    # --- tables ---------------------------------------------------------------
    stacking_table, summary_table = make_tables(
        cluster_id, stack_channels, stack_picks, snr_single, cc_values, delays, polarity,
        selected, stack_stats, decay_stats, cc_pair_median, max_delay, das_params.cc_threshold,
        das_params.fmin_filt, das_params.fmax_filt, is_extra,
    )
    channel_tables.append(stacking_table)
    summary_tables.append(summary_table)

    # --- figures --------------------------------------------------------------
    # Each figure is a function of what it draws. They can be re-run here, one at a
    # time, without recomputing anything above.
    plot_cluster_overview(
        cluster_id, data_filt, time_rel, distance, cluster_picks, fs, plot_config,
        OUTPUT_ROOT,
    )
    plot_alignment_selection(
        cluster_id, aligned, selected, stack_channels, cc_values, pilots, stack_result,
        signal_t, n_stacking, n_used, das_params.cc_threshold, das_params.stack_method, plot_config,
        ALIGNED_FIG_DIR, is_extra,
    )
    plot_delay_and_stack(
        cluster_id, delays, max_delay, stack_channels, aligned, selected, polarity,
        pilots, signal_t, n_stacking, n_used, n_rejected, cc_pair_median, note_centre,
        note_tw, plot_config, ALIGNED_FIG_DIR, is_extra, stack_stats,
    )
    plot_instantaneous_attributes(
        cluster_id, pilots, aligned, snr_single, stack_channels, signal_t, fs,
        stack_stats, decay_stats, note_centre, note_tw, das_params.note_decay_th, das_params.note_decay_db,
        das_params.decay_hold_s, das_params.stack_method, n_used, plot_config, PILOT_FIG_DIR,
    )
    plot_cc_matrix(
        cluster_id, cc_matrix, stack_channels, selected, n_used, plot_config,
        ALIGNED_FIG_DIR,
    )
    plot_pilot_spectrogram(
        cluster_id, pilot, fs, das_params.fmin_filt, das_params.fmax_filt, plot_config, PILOT_FIG_DIR
    )

    print(
        f"Pairwise cc among selected traces: median={cc_pair_median:.3f} "
        f"min={cc_matrix[np.triu_indices(n_used, 1)].min():.3f}"
    )
    # No plt.show(): every figure is saved by its own function, which closes it there.
    # Showing them would block a batch run on 72 windows and open a window on the user's
    # desktop in an interactive one. To inspect a figure interactively, call its plot_*
    # function again and show the returned figure explicitly.


# %% GLOBAL TABLES
# Wrapped in a function so an interactive single-cluster session (ONLY_CLUSTER set) does not
# overwrite the full 12-cluster CSVs with one cluster's rows. The figures are per cluster and
# are always written; these two tables are the only aggregate output.
#
# The v0 wrote a third table, 4_note_amplitude.csv, with the raw-window amplitude and a Horne
# Type 1 / Type 2 assignment. It is gone: the amplitude figure it fed did not separate the 12
# clusters (a 1.4x spread with no gap is one population), and the per-trace amplitude already
# lives in the per-channel table, so the aggregate added nothing that is not already exported.
def export_global_tables(channel_tables, summary_tables, stack_method, extend_stack_off_pick):
    """Concatenate, write and summarise the per-channel and per-stack tables.

    Parameters
    ----------
    channel_tables : list of pandas.DataFrame
        One per-channel table per processed cluster.
    summary_tables : list of pandas.DataFrame
        One per-stack summary per processed cluster.
    stack_method : str
        The estimator the summary lines are referenced to.
    extend_stack_off_pick : bool
        Value of the off-pick extension flag for this run. It is written as a header comment on
        both CSVs, because it changes which channels are in the pool and therefore what every
        downstream number describes.
    """
    all_channels = pd.concat(channel_tables, ignore_index=True)
    all_summary = pd.concat(summary_tables, ignore_index=True)

    channels_csv = os.path.join(OUTPUT_ROOT, "4_note_stacking_channels.csv")
    summary_csv = os.path.join(OUTPUT_ROOT, "4_note_stacking_summary.csv")
    header = (
        f"# 4_Note_stacking_v1.py output\n"
        f"# extend_stack_off_pick = {extend_stack_off_pick}\n"
        f"#   True: channels inside +/- marginBB_y of the apex that KVP did not pick were added\n"
        f"#         to the correlation pool when their |cc| against the pilot cleared cc_threshold;\n"
        f"#         those rows carry is_extra_channel = True.\n"
        f"#   False: picked channels only (v0 behaviour).\n"
    )
    for frame, path in ((all_channels, channels_csv), (all_summary, summary_csv)):
        frame.to_csv(path, index=False)
        with open(path) as handle:
            body = handle.read()
        with open(path, "w") as handle:
            handle.write(header + body)

    print(f"\n{'=' * 74}")
    print(f"Per-channel table:  {channels_csv}  ({len(all_channels)} rows, "
          f"{all_channels['cluster_id'].nunique()} clusters)")
    print(f"Per-stack summary:  {summary_csv}  ({len(all_summary)} rows)")
    print(f"extend_stack_off_pick = {extend_stack_off_pick}")
    if "is_extra_channel" in all_channels.columns:
        n_extra = int(all_channels["is_extra_channel"].astype(bool).sum())
        n_extra_kept = int((all_channels["is_extra_channel"].astype(bool)
                            & all_channels["selected"].astype(bool)).sum())
        print(f"  off-pick channels in pool: {n_extra}  (selected into stacks: {n_extra_kept})")
    print(f"{'=' * 74}")

    kept = all_channels["selected"].sum()
    print(f"\nTraces kept {kept}/{len(all_channels)} "
          f"({100.0 * kept / len(all_channels):.1f}%), "
          f"rejected {len(all_channels) - kept} "
          f"({100.0 * (1 - kept / len(all_channels)):.1f}%)")
    print(f"Pairwise cc among selected traces: "
          f"median={all_summary['cc_pairwise_median'].median():.3f} "
          f"range [{all_summary['cc_pairwise_median'].min():.3f}, "
          f"{all_summary['cc_pairwise_median'].max():.3f}]")

    # Rows whose raw frequency extremes are physically impossible are excluded from the
    # spread, because they measure a phase wrap, not a note.
    robust = all_summary[~all_summary["fminmax_artefact"]]
    main_stack = robust[robust["stack"] == stack_method]

    print(f"Note/background contrast ({stack_method} stack): "
          f"median={main_stack['note_contrast'].median():.1f} "
          f"range [{main_stack['note_contrast'].min():.1f}, "
          f"{main_stack['note_contrast'].max():.1f}]  "
          f"(<5 means the interval does not separate a note from the background)")
    print(f"Stack SNR [dB]: median={all_summary['snr_stack_dB'].median():.1f} "
          f"range [{all_summary['snr_stack_dB'].min():.1f}, "
          f"{all_summary['snr_stack_dB'].max():.1f}]  (stacking QC, not a note-type metric)")
    flagged = int(all_summary["fminmax_artefact"].sum())
    print(f"Rows whose raw fmin/fmax fall outside the analysis band: {flagged}/"
          f"{len(all_summary)}  -> use f_center and d_f_hz, not fmin/fmax")

    # Within-stack spread of the descriptors the two feature figures draw. No A/B labels exist in
    # this data, so this measures same-type variability only; it is printed as the floor any A/B
    # separator has to beat. Reported for the main estimator, stack_method.
    print(f"\nSpread across clusters ({stack_method} stack only, artefact rows excluded):")
    for column in ("f_ini", "f_end", "f_peak", "d_f_hz", "note_duration_s"):
        values = main_stack[column].dropna()
        if len(values) < 2:
            continue
        print(f"  {column:>16}: mean {values.mean():8.3f}   std {values.std():7.3f}   "
              f"[{values.min():8.3f}, {values.max():8.3f}]")

    # Cross-cluster figures. Only reachable with every cluster, which is the same condition as
    # this function: a one-cluster figure of "spread across clusters" would be meaningless.
    plot_feature_scatter(all_summary, stack_method, plot_config, OUTPUT_ROOT)
    plot_feature_by_cluster(all_summary, stack_method, plot_config, OUTPUT_ROOT)

    return all_channels, all_summary


if ONLY_CLUSTER is None:
    export_global_tables(channel_tables, summary_tables,
                         das_params.stack_method, das_params.extend_stack_off_pick)
else:
    print(f"\nONLY_CLUSTER = {ONLY_CLUSTER}: global CSVs not written, they would hold one "
          f"cluster.\nSet ONLY_CLUSTER = None for the full run.")



# %% POLARITY MAP
# One cell per (cluster x channel), coloured by the polarity the XNCC alignment applied.
#
# This cell reads 4_note_stacking_channels.csv, which the cell above has just written, and
# KVP_selected_picks, which the LOAD KVP PICKS cell binds. It recomputes nothing, so it can be
# re-run on its own from the CSV alone, like the two cross-cluster figures.
#
# What it is for. allow_polarity_flip is True and about half the selected traces arrive 180
# degrees out of phase with the pilot, so they are inverted before entering the stack. This is
# the only view that shows WHICH channels those are, cluster by cluster, against the channel
# axis. Read it against the apex marker: if the flips were a propagation or directivity effect
# they would be ordered along the channel axis and the map would show bands. It does not: the
# field is salt and pepper, and neighbour sign agreement is 0.33-0.59 against the 0.50 expected
# from a coin flip (measured over the 12 clusters, selected traces only). So the sign is a
# stable property of each trace with NO spatial ordering along the cable. That is an open
# question in its own right - see docs/4_note_readme.md - and this figure documents it, it does
# not explain it. Do not adjust the figure to make structure appear.
#
# ORIENTATION (v1). Clusters run along the X axis and channels along the Y axis. The v0 drew
# clusters on Y, which is fine for a dozen clusters but becomes an unusably tall strip once a
# single song has ~178 notes: the long axis (X) is the one that should carry the many items, and
# the channel range (a few hundred) fits the short axis. The channel axis is therefore vertical
# here, with cluster 0 at the left.
#
# Two choices here are load-bearing and were established by measurement, not taste:
#
#   shading="nearest" is REQUIRED, not stylistic. The channel axis is sampled at only
#   0.15-0.37 density within a cluster, so a cell is ~4 px wide at this figsize and dpi. With
#   shading="flat" matplotlib interpolates the mask across the NaN neighbours of an isolated
#   cell and erases it: measured, cluster 0 lost 149 of its 179 cells and cluster 11 lost all
#   166. A map that silently drops two thirds of the traces is worse than no map.
#
#   A two-colour ListedColormap, not "coolwarm". coolwarm's midpoint is near white, which is
#   the figure background, and the masked gaps are transparent, so on a 4 px cell "no pick on
#   this channel" and "polarity neither +1 nor -1" become the same visible thing. Two saturated
#   endpoints with vmin/vmax pinned to -1/+1 keep the mapping fixed whatever the frame holds.
POLARITY_BLUE = "#2166ac"   # polarity +1, trace kept as recorded
POLARITY_RED = "#b2182b"    # polarity -1, trace inverted for stacking
# True plots the within-cluster channel RANK instead of the channel number. That removes the
# 63-85% of the axis that is empty because no pick exists there, and gives a uniform square
# mesh. Default False: the question this figure asks is spatial, so it should show true channel
# positions and let the gaps be visible.
polarity_map_compact = False

polarity_map_cmap = ListedColormap([POLARITY_BLUE, POLARITY_RED])
# Transparent, not white: the gaps must read as "no pick here", not as a third polarity.
polarity_map_cmap.set_bad("none")

channels_csv = os.path.join(OUTPUT_ROOT, "4_note_stacking_channels.csv")
polarity_table = pd.read_csv(channels_csv, comment="#")
# Selected traces only: these are the ones that enter the stack, so they are the ones whose
# polarity explains the stack amplitude. It also makes the map well defined - the 7 duplicate
# (cluster, channel) rows in the CSV are all rejected traces, so every cell here is one
# distinct channel and no aggregation rule is needed.
polarity_frame = polarity_table.loc[polarity_table["selected"].astype(bool)].copy()
if polarity_frame.empty:
    raise RuntimeError(
        f"{channels_csv}: no selected traces, the polarity map would be empty. "
        "Run the cluster loop and the GLOBAL TABLES cell first."
    )

# The apex is the only physical reference available on this axis. y0 is in metres and is
# constant within a cluster (nunique == 1 for all 12), so first() is exact, not an average.
apex_channel = KVP_selected_picks.groupby("cluster_id")["y0"].first() / dx

polarity_clusters = np.sort(polarity_frame["cluster_id"].unique())
polarity_channels = np.sort(polarity_frame["channel"].unique())
n_map_channels = polarity_channels.size
n_map_clusters = polarity_clusters.size
channel_row = {int(c): i for i, c in enumerate(polarity_channels)}
cluster_column = {int(c): i for i, c in enumerate(polarity_clusters)}

# +1 / -1 -> 1 / 0, so the colour index is explicit and NaN stays reserved for "no pick".
# Rows are channels, columns are clusters.
map_grid = np.full((n_map_channels, n_map_clusters), np.nan)
for row, column, sign in zip(
        polarity_frame["cluster_id"], polarity_frame["channel"], polarity_frame["polarity"]):
    map_grid[channel_row[int(column)], cluster_column[int(row)]] = 1.0 if sign > 0 else 0.0

fig_pol, ax_pol = plt.subplots(figsize=(13.0, 7.0))
if polarity_map_compact:
    # One square per trace, no gaps. Cell height is then uniform, which is what makes the
    # pattern readable, at the cost of no longer being a channel axis. The rank is just the
    # position of the channel in that cluster's sorted channel list.
    map_grid_compact = np.full((n_map_channels, n_map_clusters), np.nan)
    cluster_channels_sorted = {
        int(c): np.sort(
            polarity_frame.loc[polarity_frame["cluster_id"] == c, "channel"].unique())
        for c in polarity_clusters}
    for row, column, sign in zip(
            polarity_frame["cluster_id"], polarity_frame["channel"],
            polarity_frame["polarity"]):
        rank = int(np.where(cluster_channels_sorted[int(row)] == column)[0][0])
        map_grid_compact[rank, cluster_column[int(row)]] = 1.0 if sign > 0 else 0.0
    n_plot = int(polarity_frame.groupby("cluster_id").size().max())
    # shading="nearest" takes the CELL CENTRES, so X and Y have the same length as C's
    # dimensions. matplotlib then builds the boundaries at the midpoints, which puts the outer
    # half-cell outside the data range - harmless here, and it is the only combination that
    # does not raise. Passing N+1 edges with "nearest" is a TypeError.
    ax_pol.pcolormesh(
        np.arange(n_map_clusters, dtype=float) + 0.5,
        np.arange(n_plot, dtype=float) + 0.5,
        np.ma.masked_invalid(map_grid_compact[:n_plot, :]), cmap=polarity_map_cmap,
        vmin=0.0, vmax=1.0, shading="nearest",
    )
    ax_pol.set_yticks(np.arange(n_plot) + 0.5)
    ax_pol.set_yticklabels([])
    ax_pol.set_ylabel(
        f"channel rank within the cluster (compact: {n_plot} rows)",
        fontsize=das_params.PlotConfig().label_size,
    )
else:
    ax_pol.pcolormesh(
        np.arange(n_map_clusters, dtype=float) + 0.5,
        np.arange(n_map_channels, dtype=float) + 0.5,
        np.ma.masked_invalid(map_grid), cmap=polarity_map_cmap, vmin=0.0, vmax=1.0,
        shading="nearest",
    )
    # Channel ticks (vertical axis) at round channel numbers, chosen from the populated range so
    # the first and last ticks sit near the data edges instead of leaving a long unlabelled margin
    # (the v0 placed a tick only where a channel was an exact multiple of 100, so the axis started
    # just before 1500 and ran far past the last 1900 tick). The channel axis is only ~25%
    # populated, so a tick per channel would be unreadable and imply data where none was picked.
    ch_lo, ch_hi = int(polarity_channels.min()), int(polarity_channels.max())
    tick_step = 100 if (ch_hi - ch_lo) > 400 else 50
    round_channels = list(range(
        int(np.ceil(ch_lo / tick_step)) * tick_step, ch_hi + 1, tick_step))
    ax_pol.set_yticks([channel_row[c] + 0.5 for c in round_channels
                       if c in channel_row])
    ax_pol.set_yticklabels([str(c) for c in round_channels if c in channel_row])
    ax_pol.set_ylabel("DAS channel", fontsize=das_params.PlotConfig().label_size)

ax_pol.set_xlim(0.0, float(n_map_clusters))
ax_pol.set_ylim(0.0, float(n_map_channels if not polarity_map_compact else n_plot))
# Channel numbers increase upward.
ax_pol.set_xticks(np.arange(n_map_clusters) + 0.5)
ax_pol.set_xticklabels([str(int(c)) for c in polarity_clusters],
                       fontsize=das_params.PlotConfig().tick_size)
ax_pol.set_xlabel("cluster id", fontsize=das_params.PlotConfig().label_size)
ax_pol.tick_params(axis="both", labelsize=das_params.PlotConfig().tick_size)

# The channel nearest the apex, marked on the column it belongs to. White with a dark edge: white
# alone is 3.9:1 on the red and 4.4:1 on the blue, both above the WCAG large-text floor, and the
# dark edge is what keeps it legible where a cell sits near the pale end of the range.
for j, cluster_id in enumerate(polarity_clusters):
    col_channels = np.sort(
        polarity_frame.loc[polarity_frame["cluster_id"] == cluster_id, "channel"].unique())
    nearest = int(np.argmin(np.abs(col_channels - apex_channel.loc[cluster_id])))
    y_index = (nearest if polarity_map_compact
               else channel_row[int(col_channels[nearest])])
    ax_pol.plot(
        j + 0.5, y_index + 0.5, marker="x", color="white", markersize=7.0,
        markeredgewidth=1.8, markeredgecolor=(0.15, 0.15, 0.15, 0.85),
        linestyle="none", zorder=5, clip_on=False,
    )

# Swatches are Rectangles, not Line2D markers: a Line2D marker at this scale reads as a
# gridline. Anchored above the axes so no swatch lands inside the raster - the swatches are
# themselves blue and red, so one inside the raster would corrupt any check that locates the
# raster by its colours.
polarity_handles = [
    Rectangle((0, 0), 1, 1, color=POLARITY_BLUE, label="polarity +1  (kept as recorded)"),
    Rectangle((0, 0), 1, 1, color=POLARITY_RED, label="polarity -1  (flipped for stacking)"),
    plt.Line2D([], [], marker="x", linestyle="none", color="white", markeredgecolor="0.15",
               markersize=9, markeredgewidth=1.8,
               label="channel nearest the cluster apex"),
]
ax_pol.legend(
    handles=polarity_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=3,
    fontsize=das_params.PlotConfig().legend_size,
    frameon=False,
    borderaxespad=0.0,
    columnspacing=1.5,
    handletextpad=0.5,
)

n_flipped_map = int((polarity_frame["polarity"] < 0).sum())
ax_pol.set_title(
    "Trace polarity applied by the XNCC alignment, per channel (rows) and cluster (columns)\n"
    f"{100.0 * n_flipped_map / len(polarity_frame):.1f}% of traces are inverted",
    fontsize=das_params.PlotConfig().label_size,
)

fig_pol.tight_layout()
polarity_map_png = os.path.join(OUTPUT_ROOT, "Polarity_map.png")
fig_pol.savefig(polarity_map_png, dpi=150)
plt.close(fig_pol)

print(f"\nPolarity map written to {polarity_map_png}")
print(f"  {n_map_clusters} clusters x {n_map_channels} distinct channels, "
      f"{len(polarity_frame)} cells drawn")
print(f"  inverted {n_flipped_map}/{len(polarity_frame)} "
      f"({100.0 * n_flipped_map / len(polarity_frame):.1f}%)")
print("  Per cluster: channels, inverted, neighbour sign agreement (0.50 = coin flip)")
for cluster_id in polarity_clusters:
    block = polarity_frame.loc[polarity_frame["cluster_id"] == cluster_id].sort_values("channel")
    signs = np.sign(block["polarity"].to_numpy())
    agreement = float((signs[1:] == signs[:-1]).mean()) if signs.size > 1 else float("nan")
    print(f"    cluster {int(cluster_id):2d}  {signs.size:4d} traces  "
          f"{int((signs < 0).sum()):4d} inverted  agreement {agreement:.3f}")

# %% STACK SNR PER CLUSTER
# The three SNR values that the envelope panel of plot_instantaneous_attributes only ever showed
# one cluster at a time, drawn across all clusters, one axis per stacking estimator.
#
# This cell reads 4_note_stacking_summary.csv, which the GLOBAL TABLES cell has just written, and
# recomputes nothing. Like the polarity map and the two cross-cluster figures it can be re-run on
# its own from the CSV alone.
summary_csv = os.path.join(OUTPUT_ROOT, "4_note_stacking_summary.csv")
if ONLY_CLUSTER is not None:
    # Same condition as GLOBAL TABLES: with one cluster there is no "per cluster" to plot, and a
    # 1-point series with a median line through it would look like a result.
    print(f"\nONLY_CLUSTER = {ONLY_CLUSTER}: the stack SNR figure needs every cluster, skipped.")
elif not os.path.exists(summary_csv):
    print(f"\n{summary_csv} does not exist: run the cluster loop and the GLOBAL TABLES cell first.")
else:
    snr_summary = pd.read_csv(summary_csv, comment="#")
    plot_stack_snr_by_cluster(snr_summary, das_params.stack_method, plot_config, OUTPUT_ROOT)

    # The figure is honest about the estimator difference but not about WHY the clusters differ,
    # because that is not a note property. Print the correlation so the reader of the PNG is not
    # left reading a stack-size trend as a signal-strength one.
    print(f"\nStack SNR per cluster written to "
          f"{os.path.join(OUTPUT_ROOT, 'Stack_SNR_by_cluster.png')}")
    for name in STACK_METHODS:
        frame = snr_summary.loc[snr_summary["stack"] == name]
        snr = pd.to_numeric(frame["snr_stack_dB"], errors="coerce")
        n_used = pd.to_numeric(frame["n_used"], errors="coerce")
        print(f"  {name:>7}: median {snr.median():6.2f} dB  range [{snr.min():6.2f}, "
              f"{snr.max():6.2f}]  CV {100.0 * snr.std() / snr.mean():4.1f}%")
        if snr.notna().sum() >= 3 and n_used.notna().sum() >= 3:
            correlation = float(np.corrcoef(snr, np.log10(n_used))[0, 1])
            print(f"           corr with log10(n used) {correlation:+.3f}"
                  f"  ->  {100.0 * correlation ** 2:.0f}% of this spread is stack size, not the note")

# %%
