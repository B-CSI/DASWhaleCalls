# %% Libs
import os
from dataclasses import dataclass

# %% Defined params
# DAS acquisition (reference values; actual values read from HDF5)
dist_ch = 10                    # [m]
fs = 100 # [Hz]
FontSize = 16
input_dir = "./data_example"    # Input
output_results = "./results"    # Output
# KVP CONFIGURATION [used by 0_KVP_application_demo.py]:
fmin_filt = 10.0                # Bandpass filtering min [Hz]
fmax_filt = 30.0                # Bandpass filtering max [Hz]
nfilt = 4                       # Bandpass filter order
wavelet = "morlet"              # Wavelet configuration
freqmax = 25.0                  # Maximum central frequency [Hz]
octaves = 1                     # Number of frequency octaves
voices = 10                     # Number of voices per octave
cf_cycles = 150.0               # Window length in cycles 
jmp_cycles = 2.0                # Jump-window length in cycles
jump = 2.0                      # Jump detection threshold
mingap = 1.0                    # Minimum temporal gap between consecutive 
nbands = 2                      # Number of frequency bands required for grouping
w0 = 2 * 5.3364                 # Dimensionless central frequency parameter
fmin_LB = 16                    # Lower frequency bound of the KVP analysis [Hz]
fmax_HB = 28                    # Upper frequency bound of the KVP analysis [Hz]
# DBSCAN PARAMETERS [used by 1_KVP_clustering_fitting_demo.py]
c_sound = 1500                  # [m/s]
eps_m = 500                     # [m]
min_pts = 5
# CLUSTER MERGING PARAMETERS [used by 1_KVP_clustering_fitting_demo.py]
Xdist = 2                       # [s]
Ydist = 5000                    # [m]
marginBB_x = 1                  # [s]
marginBB_y = 1000               # [m]
# HYPERBOLIC FIT PARAMETERS [used by 1_KVP_clustering_fitting_demo.py]:
refit_bool = True
min_fit_points = 5
fit_grid_size = 500
early_time_weight = 20
early_time_weight_power = 10
refit_time_threshold = 0.5      # [s]
# NOTE CHARACTERIZATION PARAMETERS [used by 2_Note_characterization_features_demo]:
fs_params = 100 # [Hz]
Signal_Tw = 4 #8
Signal_Tw_before = 0.5
NFFT_freq = 64 #Fpeak # If 100 Fres=1Hz
NFFT_temp = 32 #ToA
overlap_bin = 0.85 
ThPeak_temp = 0.6
ThPeak_freq = 0.6
# Note_Tw is defined once, in the note-stacking section below, together with the rest of
# the note-characterisation parameters. It used to be duplicated here with the same value.
Note_Tw_before = 0.6
Note_Tw_after = Note_Tw_before  # Kept for the scripts that still read it
SignalSNR_Tw = 4
SignalSNR_Tw_before = 1
Fdur_sigma = 1.5
Tdur_sigma = 1.5
Tres_max = 100e-3   # [s]
Fres_max = 5        # [Hz]
Fvalid_max = 10     # [Hz]
# POSITIONING PARAMETERS [used by 3_Note_localization_demo]:
dx_res = 25                     # [m]
dy_res = 25                     # [m]
minX = -3e3                     # [m]
maxX = 3e3                      # [m]
minY = -3e3                     # [m]
maxY = 3e3                      # [m]
n_sigma_terr = 1
minNpts_HyperBranch = 3
# NOTE STACKING PARAMETERS [used by 4_Note_stacking]:
cc_threshold = 0.5              # Min |cc| for a trace to contribute to the stack [a.u.]
max_lag_s = 0.30                # Hard upper bound for the delay search [s]
# The delay window bounds the KVP PICK ERROR, not the propagation delay: every window is
# cut around its own pick, so the moveout the hyperbola predicts is already removed.
max_lag_from_fit_rmse = True    # Derive the delay window from the cluster fit RMSE
max_lag_rmse_factor = 2.0       # Delay window = factor x cluster fit RMSE [-]
n_stack_iter = 10               # Correlation/stack iterations
stack_method = "median"         # Pilot estimator: "mean" | "median" | "pws"
# Chosen by measurement, not preference. Over the 12 example clusters, the ratio between the
# note's envelope peak and the envelope median measured outside the note interval:
#     mean 3.4-7.0   median 5.4-16.8   pws 4.5-38.4
# The median separates the note from the background in every cluster; the mean does it worst,
# because averaging weakly coherent traces leaves an incoherent background nearly as high as
# the note (cluster 2: peak 7.8 MAD, background 7.4 MAD). pws scores highest but its global
# envelope maximum is not always the note: on cluster 2 it lands 0.63 s after it, on a
# feature the median of the traces does not have. See results/probe_decay_threshold_sweep.csv
# Polarity flipping is ON. The traces that reach cc_threshold are inverted when their
# SIGNED correlation with the pilot is negative, which is what removes the destructive
# interference visible in the superposed-trace panel.
# Measured over the 12 example clusters, on the selected traces, signed cc recomputed
# against the final pilot (.temp/probe_polarity*.py):
#   frac(cc < 0)                    0.45   (41-49% per cluster)
#   |cc|_negative / |cc|_positive   0.976  -> the inverted traces are as coherent as the
#                                             others, so they are not noise near cc = 0
#   sign flip rate, first vs best
#   iteration                       0.000  -> the sign is a stable property of the trace,
#                                             not an artefact of whichever pilot measured it
#   frac(cc < 0) by |cc| bin        45% at 0.50-0.65, 44% at 0.65-0.80, 21% above 0.80
#                                             -> it does NOT collapse as |cc| grows, which
#                                                rules out a sign set by noise
#   stack peak gain from aligning   +76% at |cc| 0.50-0.65, +115% at 0.65-0.80,
#   the signs                     +1% below 0.20 (neutral, where the sign would be noise)
# No extra SNR gate is applied: cc_threshold = 0.5 already cuts exactly where the sign
# becomes reliable, and the gain in the low-|cc| bins is negligible either way.
# WHY THIS WAS DISABLED BEFORE, AND WHY THAT WAS WRONG. The earlier decision rested on
# "adjacent channels disagree in sign 60.5% of the time, which no propagation effect can
# produce". That statistic does not discriminate: with signs split 50/50 at random, two
# neighbours disagree 50% of the time, and so do they under a real spatially-coherent
# polarity reversal, where the sign changes at a single crossing point. The number is
# compatible with both readings, so it could not have settled the question. The statistics
# that do settle it are the stability of the sign and the coherence of the inverted traces,
# and both say the inversion is real.
# WHAT THE SIGN IS NOT. It is not the apex: flipping every trace on one side of the fitted
# apex makes the stack peak WORSE by 15% (median over the 12 clusters), and the fraction of
# negative cc is the same on both sides of the apex (0.46 left, 0.44 right). Nor is it
# spatially structured along the channel axis: adjacent-channel sign agreement is 0.46,
# indistinguishable from chance. The sign is stable per trace but has no spatial ordering,
# which is consistent with a dependence on the angle at which the wavefront strains the
# fibre rather than on the channel's position relative to the source. That mechanism is NOT
# established here; the correction is empirical and its origin is an open question.
allow_polarity_flip = True      # Invert traces with cc < 0 instead of discarding them
pilot_n_channels = 20           # Traces used to seed the initial pilot (K)
pilot_min_snr = 3.0             # Min single-trace SNR to be eligible as pilot seed
stack_fmin = 10.0               # Lower band of the PWS coherence [Hz]
stack_fmax = 30.0               # Upper band of the PWS coherence [Hz]
# Window geometry of the extracted traces. The extraction margin is deliberately zero: see
# src.note_stacking.extract_windows for the measurement that established it.
Stack_Tw = 1.5                  # [s] length of each extracted trace
Stack_Tw_before = 0.3           # [s] kept before the KVP pick
Note_Tw = 1.2                   # [s] Note window for characterisation, centred on the
                                # Hilbert envelope maximum of the median pilot
# Normalised envelope level marking the note's onset and offset, from note_decay_db.
# -3 dB is half power: the note's energy halves there. It is an ENERGY criterion, not a
# duration, so t_rise / t_decay must not be read as the note's length. -8 dB was the
# previous value and is unreachable for a mean stack (cluster 2: note duration 1.17 s at
# -8 dB against 0.06 s at -3 dB). See results/probe_decay_threshold_sweep.csv
#
# The value here is -6.0, NOT the -3.0 the paragraph above and docs/4_note_readme.md describe.
# That is a known, unresolved inconsistency, flagged rather than silently fixed: the sweep
# behind the -3 dB argument (results/probe_decay_threshold_sweep.csv) is gitignored and is not
# in the current results/, so its numbers cannot be re-checked to decide which value the
# comparison was actually made at. Every figure in results/ is generated at -6.0 and prints
# "decay th. -6.0 dB = 0.501 of peak" on the panel, so the shipped output is self-consistent.
# The documentation is what disagrees with it.
note_decay_db = -6.0              # [dB] Half-power level defining the note interval
note_decay_th = 10 ** (note_decay_db / 20.0)
# Minimum duration the envelope must stay below note_decay_th for the crossing to count.
# A single sample below the level is what an oscillating envelope does, not what a note
# decay does: on cluster 2 the mean-pilot envelope falls to 0.30 at +0.16 s after the peak
# and rises back to 0.55 at +0.26 s, a genuine secondary maximum inside the same note.
decay_hold_s = 0.10               # [s] Hold required for a decay-threshold crossing
# Floor on the marker interval. Without it the markers can collapse onto one sample: the
# pws stack of cluster 2 returned t_rise = t_decay = +0.45 s, whose f_center came out NaN
# because the frequency fit had a single point. A fin whale note is ~0.2 s (Horne et al.
# 2025), so anything under a quarter of that is a spike, not a note.
note_min_duration_s = 0.05        # [s] Minimum duration of the note interval
sound_speed_water = 1500.0      # [m/s] c used to bound the delay search by geometry
channel_spacing_m = 10.0        # [m] dx between consecutive channels
# OFF-PICK CHANNEL EXTENSION [used by 4_Note_stacking_v1]:
# When True, channels that lie within +/- marginBB_y of the cluster apex but were NOT picked
# by KVP are added to the correlation pool, using the hyperbolic fit's predicted arrival time
# as their reference pick. They enter the SAME single correlate-and-stack pass as the picked
# channels (no second pass), and only those whose |cc| clears cc_threshold join the stack, so
# the stack can only improve. The extra channels are extracted over a window twice as long as
# the picked ones (2*Stack_Tw) so the predicted-time error fits inside the delay search; the
# pre-pick lead stays Stack_Tw_before so the doubled window still contains the base window
# centred on the predicted arrival. When False the pipeline is exactly the v0 behaviour:
# picked channels only.
extend_stack_off_pick = False   # Add unpicked in-apex channels to the stack pool
# Delay ceiling for the off-pick channels. The picked channels derive their delay window from
# the cluster fit RMSE (max_lag_from_fit_rmse), but an off-pick channel has no KVP pick, so
# its only reference is the fit itself and its error can be larger. This is a fixed ceiling
# for those channels; it does not touch the picked-channel window.
extend_max_lag_s = 0.40         # [s] Delay search ceiling for off-pick channels

# %% Derivated params and others
# PLOTTING PARAMETERS
TITLE_SIZE = FontSize 
LABEL_SIZE = FontSize - 4
TICK_SIZE = LABEL_SIZE - 1
LEGEND_SIZE = LABEL_SIZE - 2
LINEWIDTH = 2.0
GRID_WIDTH = 0.3
GRID_ALPHA = 0.6

@dataclass(frozen=True)
class PlotConfig:
    """Configuration parameters for matplotlib figures."""
    title_size: int = TITLE_SIZE
    label_size: int = LABEL_SIZE
    tick_size: int = TICK_SIZE
    legend_size: int = LEGEND_SIZE

    linewidth: float = LINEWIDTH
    grid_width: float = GRID_WIDTH
    grid_alpha: float = GRID_ALPHA

os.makedirs(output_results, exist_ok=True)