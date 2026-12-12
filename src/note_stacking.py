"""
Note representation for DAS fin whale clusters: extraction, XNCC alignment, stacking and
instantaneous attributes.

This module holds the CALCULATION of the note-representation stage. It never imports
matplotlib and never writes a file: it takes a filtered array plus a pick table and returns
numpy arrays and pandas DataFrames. The script 4_Note_stacking.py owns loading, figures and
output. The split exists because the calculation has to be runnable, and testable, section by
section, without drawing anything.

The functions are meant to be called in this order, once per cluster:

    windows = extract_windows(data_filt, cluster_picks, fs, ...)
    aligned, selected, stack_result, ... = align_and_stack(windows, ...)
    pilots, cc_matrix, cc_pair_median = build_stacks(aligned, selected, fs, ...)
    note_centre, note_window, decay_stats = note_attributes(pilots, signal_t, fs, ...)
    stack_stats = stack_quality(pilots, n_before)
    stacking_table, summary_table = make_tables(cluster_id, ...)

Design notes that are easy to get wrong and are recorded here rather than in a comment at the
call site:

* Sign convention follows MyFunctions.SigCorr_delay and scipy.signal.correlate: delay > 0
  means signal1 lags, and alignment resamples at t + delay. See src.stacking.
* The windows are cut with NO extra margin. Widening them inflates the measured delay by a
  factor of 2.4 because xcorr_delay normalises each lag by the overlapping window energy.
* build_stacks is a separate function because the three stacks are the RESULT of the
  alignment, not a detail of the figure that displays them. They used to be built inside the
  figure code, which made the whole downstream calculation impossible to reach without
  plotting.
"""

import numpy as np
import pandas as pd
import scipy as scp

from src.stacking import (
    trace_noise_scale,
    pairwise_cc_matrix,
    build_pilot,
    correlate_and_stack,
    instantaneous_attributes,
)

from src.signal_functions import SigFilt_HP, SigFilt_LP, CMremover

__all__ = [
    "filter_array",
    "map_picks_to_array",
    "extract_windows",
    "pilot_seeds",
    "delay_window",
    "align_and_stack",
    "build_stacks",
    "note_window",
    "envelope_threshold_times",
    "enforce_min_duration",
    "robust_note_frequency",
    "note_attributes",
    "stack_quality",
    "make_tables",
]

# The three stacking estimators, in the order they are reported everywhere: CSV rows, figure
# legends, console tables. Keeping it in one place stops the order from drifting between them.
STACK_METHODS = ("mean", "median", "pws")


# %% FILTERING
def filter_array(data, fs, nfilt, fmin, fmax):
    """Band-pass and common-mode-reject a spatio-temporal array.

    Parameters
    ----------
    data : np.ndarray
        Raw array, shape (n_channels, n_samples).
    fs : float
        Sampling rate [Hz].
    nfilt : int
        Filter order.
    fmin, fmax : float
        Passband edges [Hz].

    Returns
    -------
    np.ndarray
        Filtered array, same shape as `data`.

    Notes
    -----
    Filtering is applied to the CONCATENATED array, never file by file. A filter has a
    transient at each end of the signal it processes; filtering each file separately would put
    a transient at every seam, and a cluster whose window straddles a seam would read it as
    structure.
    """
    filtered = SigFilt_HP(data, fs, nfilt, fmin)
    filtered = SigFilt_LP(filtered, fs, nfilt, fmax)
    filtered, _ = CMremover(filtered)
    return filtered


def map_picks_to_array(picks, file_time_start, file_sample_offset, fs):
    """Add the concatenated-array sample index and relative time to a pick table.

    Parameters
    ----------
    picks : pandas.DataFrame
        Picks with "Filename" and "unix_time" columns.
    file_time_start : dict
        Mapping from HDF5 basename to that file's own unix_time_start [s].
    file_sample_offset : dict
        Mapping from HDF5 basename to its sample offset in the concatenated array.
    fs : float
        Sampling rate [Hz].

    Returns
    -------
    pandas.DataFrame
        Copy of `picks` with "concat_sample" and "t_concat_rel" columns.

    Raises
    ------
    KeyError
        If a Filename is not among the loaded HDF5 files.

    Notes
    -----
    A pick belongs to the HDF5 named in its "Filename" column, which is not necessarily the
    first concatenated file. Indexing every pick against the first file's unix_time_start
    displaces picks of later files by ~60 s, which made the window extraction of clusters 4-11
    fail entirely.
    """
    out = picks.copy()
    missing = set(out["Filename"]) - set(file_time_start)
    if missing:
        raise KeyError(f"Pick files not loaded: {sorted(missing)}")
    out["concat_sample"] = [
        file_sample_offset[name] + int(round((t - file_time_start[name]) * fs))
        for name, t in zip(out["Filename"], out["unix_time"])
    ]
    out["t_concat_rel"] = out["concat_sample"] / fs
    return out


# %% WINDOW EXTRACTION
def extract_windows(data_filt, cluster_picks, fs, original_channel_start,
                    window_s=1.5, before_s=0.3):
    """Cut one trace window per channel, each centred on its own KVP pick.

    Parameters
    ----------
    data_filt : np.ndarray
        Filtered array, shape (n_channels, n_samples).
    cluster_picks : pandas.DataFrame
        Picks of one cluster, already through ``map_picks_to_array``. Needs "Channel" and
        "concat_sample".
    fs : float
        Sampling rate [Hz].
    original_channel_start : float
        Channel number of array row 0, used to turn a channel into a row index.
    window_s : float
        Length of the extracted window [s].
    before_s : float
        Seconds kept before the pick.

    Returns
    -------
    dict
        ``signal_matrix`` (n_traces, n_samples), ``signal_channels`` (int array),
        ``signal_t`` (time axis [s], t = 0 at pick + before_s), ``cluster_picks`` sorted by
        channel and reset-indexed to match the matrix rows, ``n_samples``, ``n_before``.

    Raises
    ------
    IndexError
        If a pick's channel is outside the array.
    ValueError
        If a pick's window does not fit inside the array.

    Notes
    -----
    NO extraction margin. An earlier version cut the windows ``ceil(max_lag_s * fs)`` samples
    wider on each side so that ``shift_traces`` could read real samples instead of synthesising
    an edge. It was reverted, and the measurement that forced the revert is worth keeping:

        no margin   -> median |delay| =  70.6 ms, 153/173 traces kept, pairwise cc 0.505
        n_pad = 30  -> median |delay| = 168.1 ms, 135/173 traces kept, pairwise cc 0.520

    Widening the window inflates the measured delay by 2.4x. The reason is in ``xcorr_delay``:
    each lag is normalised by the energy of the overlapping windows, so when the pilot spans
    211 samples and a trace's real data stops 30 samples short of that, the correlation can
    raise its coefficient by sliding the trace into the added margin, where the normalisation
    no longer penalises noise. The search then drifts to the largest available lag instead of
    finding the arrival.

    No margin is needed anyway: ``shift_traces`` pads the span it cannot interpolate with the
    trace's own first or last sample (see the regression tests in tests/test_stacking.py),
    which is a constant, not a zero ramp, so it injects no artificial edge transient.
    """
    n_samples = int(round(window_s * fs)) + 1
    n_before = int(round(before_s * fs))

    ordered = cluster_picks.sort_values("Channel")
    signal_rows = []
    signal_channels = []
    for _, row in ordered.iterrows():
        channel = int(row["Channel"])
        channel_idx = channel - int(original_channel_start)
        if not 0 <= channel_idx < data_filt.shape[0]:
            raise IndexError(
                f"Channel {channel} maps to invalid array index {channel_idx}"
            )
        pick_idx = int(row["concat_sample"])
        idx_start = pick_idx - n_before
        idx_end = idx_start + n_samples
        if idx_start < 0 or idx_end > data_filt.shape[1]:
            raise ValueError(f"Incomplete window for channel {channel}")
        signal_rows.append(data_filt[channel_idx, idx_start:idx_end])
        signal_channels.append(channel)

    return {
        "signal_matrix": np.vstack(signal_rows),
        "signal_channels": np.asarray(signal_channels),
        # t = 0 is the pick plus before_s, so the KVP pick sits at -before_s.
        "signal_t": np.arange(n_samples) / fs - before_s,
        "cluster_picks": ordered.reset_index(drop=True),
        "n_samples": n_samples,
        "n_before": n_before,
    }


# %% ALIGNMENT AND STACKING
def pilot_seeds(stack_matrix, n_before, fs, k, min_snr):
    """Select the traces that seed the initial pilot.

    Parameters
    ----------
    stack_matrix : np.ndarray
        Noise-normalised traces, shape (n_traces, n_samples).
    n_before : int
        Samples before the pick; the peak is searched after it.
    fs : float
        Sampling rate [Hz]. Unused, kept so the signature matches the call site history.
    k : int
        Number of seeds.
    min_snr : float
        Minimum single-trace SNR to be eligible.

    Returns
    -------
    tuple
        ``(seeds, snr_single)``: boolean mask over traces, and the per-trace peak-to-MAD ratio.
    """
    post = np.abs(stack_matrix[:, n_before:])
    snr_single = post.max(axis=1)
    eligible = snr_single >= min_snr
    ranking = np.argsort(-np.where(eligible, snr_single, -np.inf))
    seeds = np.zeros(stack_matrix.shape[0], dtype=bool)
    seeds[ranking[: int(k)]] = True
    return seeds, snr_single


def delay_window(cluster_picks, max_lag_s, from_fit_rmse, rmse_factor):
    """Bound the delay search by the cluster's own pick error.

    Parameters
    ----------
    cluster_picks : pandas.DataFrame
        Picks of one cluster; needs "rmse" and "r2" from the hyperbolic fit.
    max_lag_s : float
        Hard upper bound for the search [s].
    from_fit_rmse : bool
        Derive the window from the fit RMSE instead of using `max_lag_s` directly.
    rmse_factor : float
        Multiplier applied to the RMSE.

    Returns
    -------
    float
        The delay window [s].

    Notes
    -----
    Each window is cut around its OWN KVP pick, so the moveout predicted by the hyperbolic fit
    is already removed by construction: what the cross-correlation has to absorb is only the
    ERROR of the two picks, never the propagation delay. Two bounds were tried against the data
    and rejected:

    * ``n_channels_to_apex * dx / c`` gave 2.35 s for cluster 2, i.e. it bounded the moveout
      that the windows have already subtracted;
    * ``dx / c`` per neighbour (6.7 ms) is the neighbour-to-neighbour limit, but the alignment
      is against the pilot, not against a neighbour, so it is far too tight.

    The fit already reports the RMSE of the cluster's picks against the hyperbola, in seconds,
    which is exactly the quantity being corrected. Two RMSE is used, and it ranges 0.19-0.41 s
    over the 12 example clusters, so it adapts to each cluster's pick quality instead of
    trusting one global number.
    """
    if not from_fit_rmse:
        return float(max_lag_s)
    cluster_rmse = float(cluster_picks["rmse"].iloc[0])
    return float(np.clip(rmse_factor * cluster_rmse, 0.01, max_lag_s))


def normalise_for_stacking(signal_matrix, n_before):
    """Detrend and divide every trace by its own pre-event noise level.

    Parameters
    ----------
    signal_matrix : np.ndarray
        Extracted windows, shape (n_traces, n_samples).
    n_before : int
        Samples before the pick, used as the noise window.

    Returns
    -------
    tuple
        ``(stack_matrix, valid_scale, noise_scale)``. `valid_scale` marks the traces with a
        usable, finite, positive noise scale.
    """
    noise_scale = trace_noise_scale(signal_matrix, n_before)
    valid_scale = np.isfinite(noise_scale) & (noise_scale > 0)
    stack_matrix = scp.signal.detrend(signal_matrix[valid_scale], axis=1, type="constant")
    stack_matrix = stack_matrix / noise_scale[valid_scale, None]
    return stack_matrix, valid_scale, noise_scale


def align_and_stack(stack_matrix, fs, seeds, cc_threshold, max_delay, n_iterations,
                    method, allow_polarity_flip, fmin, fmax):
    """Run the iterative XNCC align-and-stack.

    Parameters
    ----------
    stack_matrix : np.ndarray
        Noise-normalised traces, shape (n_traces, n_samples).
    fs : float
        Sampling rate [Hz].
    seeds : np.ndarray
        Boolean mask of pilot seeds.
    cc_threshold : float
        Minimum |cc| for a trace to contribute.
    max_delay : float
        Delay search window [s].
    n_iterations : int
        Number of correlate/stack iterations.
    method : str
        Pilot estimator, see ``src.stacking.build_pilot``.
    allow_polarity_flip : bool
        Invert traces with cc < 0 instead of discarding them.
    fmin, fmax : float
        Band used by the phase-weighted coherence [Hz].

    Returns
    -------
    dict
        The result of ``src.stacking.correlate_and_stack``: ``cc``, ``delays``, ``polarity``,
        ``selected``, ``aligned``, ``pilot``, ``n_selected``.
    """
    return correlate_and_stack(
        stack_matrix,
        fs,
        pilot_seeds=seeds,
        cc_threshold=cc_threshold,
        max_delay=max_delay,
        n_iterations=n_iterations,
        method=method,
        allow_polarity_flip=allow_polarity_flip,
        fmin=fmin,
        fmax=fmax,
        printter=True,
    )


# %% THE STACKS THEMSELVES
def build_stacks(aligned, selected, fs, fmin, fmax, max_delay, allow_polarity_flip,
                 methods=STACK_METHODS):
    """Build every stacked pilot and measure the coherence of the selected set.

    Parameters
    ----------
    aligned : np.ndarray
        Aligned traces, shape (n_traces, n_samples).
    selected : np.ndarray
        Boolean mask of the traces that survived selection.
    fs : float
        Sampling rate [Hz].
    fmin, fmax : float
        Band used by the phase-weighted coherence [Hz].
    max_delay : float
        Maximum lag allowed in the pairwise coherence [s].
    allow_polarity_flip : bool
        Use "normal" cc when True, "abs" when False.
    methods : tuple of str
        Estimators to build. Defaults to ``STACK_METHODS``.

    Returns
    -------
    dict
        ``pilots`` (name -> 1-D array), ``cc_matrix`` (selected x selected),
        ``cc_pair_median`` (median off-diagonal cc).

    Notes
    -----
    This is a calculation step, not part of any figure. It used to live inside the Fig. 6
    plotting block, which meant the stacks could not be obtained without drawing, and every
    downstream attribute silently depended on the figure being present.

    ``cc_matrix`` is computed here, before anything is drawn, because the superposed-trace
    panel is only interpretable against it: the grey cloud of individually normalised traces
    is thin by construction, and the median pairwise cc is what says whether that is honest
    incoherence or a scaling mistake.
    """
    pilots = {}
    for name in methods:
        pilot_i, _ = build_pilot(
            np.asarray(aligned)[np.asarray(selected, dtype=bool)],
            method=name, fs=fs, fmin=fmin, fmax=fmax,
        )
        pilots[name] = pilot_i

    cc_matrix = pairwise_cc_matrix(
        np.asarray(aligned)[np.asarray(selected, dtype=bool)],
        max_delay=max_delay,
        mode="normal" if allow_polarity_flip else "abs",
    )
    n_used = int(np.asarray(selected, dtype=bool).sum())
    cc_pair_median = float(np.median(cc_matrix[np.triu_indices(n_used, 1)]))
    return {
        "pilots": pilots,
        "cc_matrix": cc_matrix,
        "cc_pair_median": cc_pair_median,
    }


# %% NOTE WINDOW AND ATTRIBUTES
def note_window(pilots, signal_t, fs, note_tw):
    """Locate the note and return the visualisation window around it.

    Parameters
    ----------
    pilots : dict
        Stacked pilots by estimator name; "median" is the reference.
    signal_t : np.ndarray
        Time axis of the traces [s].
    fs : float
        Sampling rate [Hz].
    note_tw : float
        Length of the visualisation window [s].

    Returns
    -------
    dict
        ``note_centre`` [s], ``note_t`` (the window's time axis), ``note_lo`` / ``note_hi``
        (slice bounds into ``signal_t``), ``touches_edge`` (bool).

    Notes
    -----
    The window is for VISUALISATION: it fixes what the attribute panels show. The attributes
    themselves are anchored to the envelope maximum and to the decay threshold, not to the
    edges of this window.

    The reference is the Hilbert envelope maximum of the MEDIAN pilot: the most stable of the
    three estimators against residual noise between notes, and not pulled by the few
    highest-amplitude traces the way the mean is, so its envelope peak does not jump when a
    loud trace enters or leaves the stack. The same centre is applied to all three stacks,
    which keeps them directly comparable.
    """
    note_env_ref, _ = instantaneous_attributes(pilots["median"], fs, smooth_samples=11)
    note_centre = float(signal_t[int(np.argmax(note_env_ref))])
    note_sample = int(np.argmin(np.abs(signal_t - note_centre)))
    note_half = int(round(note_tw * fs / 2.0))
    note_lo = max(note_sample - note_half, 0)
    note_hi = min(note_sample + note_half, len(signal_t))
    return {
        "note_centre": note_centre,
        "note_t": signal_t[note_lo:note_hi],
        "note_lo": note_lo,
        "note_hi": note_hi,
        "touches_edge": bool(note_lo == 0 or note_hi == len(signal_t)),
    }


def envelope_threshold_times(signal_t, envelope, threshold, hold_s, fs,
                             anchor_t=None, search_half_s=None):
    """Times where a normalised envelope crosses a threshold, before and after its maximum.

    Parameters
    ----------
    signal_t : np.ndarray
        Time axis of the envelope [s].
    envelope : np.ndarray
        Envelope, any positive scaling; it is normalised to its maximum here.
    threshold : float
        Normalised crossing level in (0, 1).
    hold_s : float
        Minimum duration [s] the envelope must remain below `threshold` for a crossing to
        count. Prevents a dip inside the note from being read as its end.
    fs : float
        Sampling rate [Hz].
    anchor_t : float, optional
        Time [s] of the note. When given, the envelope maximum is searched only within
        `search_half_s` of it instead of over the whole window.
    search_half_s : float, optional
        Half-width [s] of the search interval around `anchor_t`.

    Returns
    -------
    tuple
        ``(t_rise, t_decay, i_rise, i_decay, rise_is_edge, decay_is_edge)``. ``t_rise`` is the
        last sample before the peak from which the envelope was below the threshold for
        ``hold_s``, i.e. the onset side; ``t_decay`` the first sample from which it stays below
        for ``hold_s``. When no sample qualifies on a side, index 0 / last is returned and
        marks the array edge.

    Why the anchor exists
    ---------------------
    The phase-weighted stack of cluster 2 has its GLOBAL envelope maximum at +0.85 s, 0.63 s
    after the note the median stack puts at +0.22 s. That late maximum is not an arrival: the
    median of the same traces is -0.28 at +0.85 s against +0.02 at +0.22 s. It is a property of
    the phase-coherence weighting, which multiplies the amplitude by |mean phase|**p and can
    favour a patch of coherent noise over the note. Left free to take its own global maximum,
    the pws stack reports a note that is not the note. The anchor makes every estimator
    describe the same arrival.

    Why the hold exists
    -------------------
    SignalDecay() takes the FIRST sample at or below the threshold after the peak. On the
    stacked envelope that is too early: measured on cluster 2, the mean-pilot envelope falls to
    0.30 at +0.16 s after the peak and rises again to 0.55 at +0.26 s, a genuine secondary
    amplitude maximum inside the same note. The first crossing reports Tdecay = 0.14 s for a
    note still strong half a second later. A single sample below the threshold is what an
    oscillating envelope does, not what a note decay does.
    """
    norm = envelope / np.max(envelope)
    if anchor_t is None:
        i_peak = int(np.argmax(norm))
    else:
        half = len(norm) if search_half_s is None else int(round(search_half_s * fs))
        i_anchor = int(np.argmin(np.abs(signal_t - float(anchor_t))))
        lo = max(i_anchor - half, 0)
        hi = min(i_anchor + half + 1, len(norm))
        i_peak = lo + int(np.argmax(norm[lo:hi]))
    below = norm <= threshold
    hold = max(int(round(hold_s * fs)), 1)

    i_decay = len(norm) - 1
    decay_is_edge = True
    for k in range(i_peak, len(norm) - hold + 1):
        if below[k:k + hold].all():
            i_decay = k
            decay_is_edge = False
            break

    i_rise = 0
    rise_is_edge = True
    for k in range(i_peak, hold - 1, -1):
        if below[k - hold:k].all():
            i_rise = k - 1
            rise_is_edge = False
            break

    return (
        float(signal_t[i_rise]), float(signal_t[i_decay]),
        i_rise, i_decay, rise_is_edge, decay_is_edge,
    )


def enforce_min_duration(signal_t, i_rise, i_decay, i_peak, min_duration_s, fs):
    """Widen a marker pair symmetrically until it spans at least min_duration_s.

    Parameters
    ----------
    signal_t : np.ndarray
        Time axis of the envelope [s].
    i_rise, i_decay : int
        Indices returned by ``envelope_threshold_times``.
    i_peak : int
        Index of the envelope maximum the markers were measured around.
    min_duration_s : float
        Minimum interval duration [s].
    fs : float
        Sampling rate [Hz].

    Returns
    -------
    tuple
        ``(i_rise, i_decay)`` after widening, clamped to the array bounds.

    Notes
    -----
    Without a floor the markers can collapse onto a single sample: the pws stack of cluster 2,
    anchored inside max_delay of the note, returned t_rise = t_decay = +0.45 s, a one-sample
    "note" whose slope and centre frequency are meaningless (f_center came out NaN because the
    fit had one point). A fin whale note is ~0.2 s (Horne et al. 2025), so an interval shorter
    than a quarter of that is a spike, not a note, and growing it symmetrically is the honest
    reading of "the threshold cannot resolve the edges here".
    """
    need = int(round(min_duration_s * fs))
    if i_decay - i_rise >= need:
        return i_rise, i_decay
    missing = need - (i_decay - i_rise)
    lo = i_rise - missing // 2
    hi = i_decay + missing - missing // 2
    # Clamp to the array, and push the other end when one side runs out, so the
    # duration is met even for a note at the edge of the window.
    lo = max(lo, 0)
    hi = min(hi, len(signal_t) - 1)
    if hi - lo < need:
        if lo == 0:
            hi = min(need, len(signal_t) - 1)
        else:
            lo = max(hi - need, 0)
    return int(lo), int(hi)


def robust_note_frequency(freq_inst, signal_t, i_from, i_to, fs, window_s=0.05,
                          bootstrap_resamples=2000, seed=20260812):
    """Central frequency and sweep of the instantaneous-frequency curve over an interval.

    The instantaneous frequency is reported as a central value rather than as a raw min/max.
    Measured across the 12 example clusters the raw extremes are not a property of the note:
    the mean stack gives Fmin = -32.5 Hz for cluster 7 and 5.1 Hz for cluster 3, both
    physically impossible for a 10-30 Hz fin whale note, while F at the envelope peak stays
    inside 19.0-22.9 Hz (cv 0.05) over the same 12 clusters. A raw extreme over a 30-sample
    interval is a single-sample statistic, and at this SNR the Hilbert phase produces
    single-sample excursions wherever the envelope dips.

    The slope is returned WITH ITS ERROR, because measured over the 12 clusters it usually
    is not a measurement. The block bootstrap below gives |t| = |slope| / SE between 0.6 and
    2.1 for the median stack and 0.3 and 1.9 for the mean, in all 24 cases: none of them
    reaches the |t| = 3 that would make the sweep real. The sign is not stable either -
    cluster 7 gives +138 Hz/s from the median stack and -135 Hz/s from the mean, for the
    same note. |slope| also correlates with 1 / interval length at r = 0.899, which is what
    fitting a fixed noise amplitude over a short lever arm produces. Reporting the slope
    without its error would present noise as a note descriptor.

    Parameters
    ----------
    freq_inst : np.ndarray
        Instantaneous frequency [Hz].
    signal_t : np.ndarray
        Time axis [s].
    i_from, i_to : int
        Interval bounds, typically the decay-threshold crossings.
    fs : float
        Sampling rate [Hz].
    window_s : float
        Length of the smoothed curve [s]. Keeps the note's own sweep: a 2 Hz/s downsweep
        moves 0.1 Hz across a 50 ms window, so this does not hide it.
    bootstrap_resamples : int
        Number of block-bootstrap resamples used to error-bar the slope.
    seed : int
        Seed for the bootstrap, so the reported error is reproducible.

    Returns
    -------
    dict
        ``f_center`` (mean of the smoothed curve over the interval), ``f_start`` and
        ``f_end`` (means over the first and last third of the interval), ``slope_hz_s``
        (least-squares slope of the smoothed curve, Hz/s), ``slope_se_hz_s`` (its block
        bootstrap standard error) and ``slope_t`` (``|slope| / SE``: below ~3 the sweep is
        not distinguishable from the noise of the instantaneous frequency).
    """
    from scipy import signal as _signal

    f = np.asarray(freq_inst[i_from:i_to + 1], dtype=float)
    t = np.asarray(signal_t[i_from:i_to + 1], dtype=float)
    if len(f) < 3:
        return dict(f_center=float("nan"), f_start=float("nan"),
                    f_end=float("nan"), slope_hz_s=float("nan"),
                    slope_se_hz_s=float("nan"), slope_t=float("nan"))
    win = max(int(round(window_s * fs)), 3)
    if win % 2 == 0:
        win += 1
    upper = len(f) if len(f) % 2 else len(f) - 1
    win = min(win, upper)
    smooth = (_signal.savgol_filter(f, window_length=win, polyorder=2)
              if win >= 5 else f.copy())
    third = max(len(f) // 3, 1)
    slope = float(np.polyfit(t, smooth, 1)[0])

    # Block bootstrap of the slope. Blocks of 3 samples are resampled whole, so the
    # autocorrelation the Savitzky-Golay smoothing introduces is preserved; resampling
    # single samples would understate the error, which is the opposite of the point.
    # The blocks are permuted, not drawn with replacement over indices, so each resample
    # keeps the same multiset of values and only their arrangement along t changes: what
    # is being tested is whether the ordering of the observed values supports the fitted
    # trend better than chance.
    rng = np.random.default_rng(seed)
    n = len(smooth)
    block = 3
    n_blocks = int(np.ceil(n / block))
    blocks = [np.arange(b * block, min((b + 1) * block, n))
              for b in range(n_blocks)]
    slopes = np.empty(bootstrap_resamples, dtype=float)
    for k in range(bootstrap_resamples):
        order = rng.permutation(n_blocks)
        idx = np.concatenate([blocks[b] for b in order])[:n]
        if len(idx) < 3:
            slopes[k] = np.nan
            continue
        slopes[k] = np.polyfit(t, smooth[idx], 1)[0]
    se = float(np.nanstd(slopes, ddof=1))
    t_stat = abs(slope) / se if se > 0 else float("inf")
    return dict(
        f_center=float(smooth.mean()),
        f_start=float(smooth[:third].mean()),
        f_end=float(smooth[-third:].mean()),
        slope_hz_s=slope,
        slope_se_hz_s=se,
        slope_t=float(t_stat),
    )


def note_attributes(pilots, signal_t, fs, note_centre, max_delay, decay_th, hold_s,
                    min_duration_s, methods=STACK_METHODS):
    """Measure the note's time and frequency descriptors on every stack.

    Parameters
    ----------
    pilots : dict
        Stacked pilots by estimator name.
    signal_t : np.ndarray
        Time axis of the traces [s].
    fs : float
        Sampling rate [Hz].
    note_centre : float
        Time [s] of the note, from ``note_window``. Every estimator is measured around it.
    max_delay : float
        Half-width of the peak search around `note_centre` [s], and the largest arrival-time
        disagreement the pipeline admits between a trace and the pilot.
    decay_th : float
        Normalised envelope level marking the note's onset and offset.
    hold_s : float
        Duration the level must stay below `decay_th` to count as a crossing [s].
    min_duration_s : float
        Floor on the marker interval [s].
    methods : tuple of str
        Estimators to measure.

    Returns
    -------
    dict
        One entry per estimator, each with ``t_rise``, ``t_decay``, ``t_peak``, ``f_rise``,
        ``f_peak``, ``f_decay``, ``d_f``, ``d_f_semitones``, ``d_f_relative``, ``kind``,
        ``fmin``, ``fmax``, the edge flags, ``contrast`` and the ``robust_note_frequency`` keys.

    Notes
    -----
    The decay level is an ENERGY criterion, not a duration. It marks where the note's power
    has halved, so the interval it defines says nothing reliable about how long the note is.
    What the two cuts are for is the FREQUENCY PAIR read at them: ``d_f``, ``d_f_semitones``,
    ``d_f_relative``. Those need no time normalisation and are therefore not affected by the
    short-interval problem that makes the slope unmeasurable.

    The semitone form is what makes the two cuts comparable between clusters: 1 Hz at 20 Hz is
    88 cents, the same 1 Hz at 15 Hz is 115 cents, so a raw Hz difference is not a constant
    physical step.
    """
    stats = {}
    for name, trace in pilots.items():
        if name not in methods:
            continue
        envelope, freq_inst = instantaneous_attributes(trace, fs, smooth_samples=11)
        (t_rise, t_decay, i_rise, i_decay,
         rise_is_edge, decay_is_edge) = envelope_threshold_times(
            signal_t, envelope, float(decay_th), hold_s, fs,
            anchor_t=note_centre, search_half_s=max_delay,
        )
        # Recompute the peak the same way the crossings were found, so t_peak is consistent
        # with the interval rather than being the global maximum of the envelope.
        half = int(round(max_delay * fs))
        i_anchor = int(np.argmin(np.abs(signal_t - note_centre)))
        lo = max(i_anchor - half, 0)
        hi = min(i_anchor + half + 1, len(envelope))
        i_peak = lo + int(np.argmax(envelope[lo:hi]))

        # Guarantee the interval can be measured at all.
        if i_decay - i_rise < int(round(min_duration_s * fs)):
            i_rise, i_decay = enforce_min_duration(
                signal_t, i_rise, i_decay, i_peak, min_duration_s, fs
            )
            t_rise = float(signal_t[i_rise])
            t_decay = float(signal_t[i_decay])
            rise_is_edge = rise_is_edge or i_rise == 0
            decay_is_edge = decay_is_edge or i_decay == len(signal_t) - 1

        # F at the markers is averaged over neighbouring samples: the Hilbert phase derivative
        # is noisy point by point, and 30 ms is under one period at 20 Hz.
        span = max(int(round(0.015 * fs)), 1)

        def f_at(i):
            return float(np.mean(freq_inst[max(i - span, 0): i + span + 1]))

        f_rise, f_peak, f_decay = f_at(i_rise), f_at(i_peak), f_at(i_decay)
        d_f = f_decay - f_rise
        kind = "downsweep" if d_f < 0 else "upsweep"
        centre = robust_note_frequency(freq_inst, signal_t, i_rise, i_decay, fs)
        f_lo, f_hi = min(f_rise, f_decay), max(f_rise, f_decay)
        d_f_semitones = (12.0 * float(np.log2(f_hi / f_lo))
                         if f_lo > 0 and f_hi > 0 else float("nan"))
        d_f_relative = (abs(d_f) / centre["f_center"]
                        if centre["f_center"] and np.isfinite(centre["f_center"])
                        else float("nan"))

        # Contrast between the note interval and the rest of the window. It is the quantity
        # that says whether the interval the markers define is actually isolating a note, and
        # it is the only one that exposes an estimator whose maximum is not the note: measured
        # over the 12 clusters at -3 dB, the median stack gives 4.9-15.5 and the mean 2.2-6.3,
        # while a stack anchored on a coherent-noise patch reports a high peak over a low
        # background and looks clean on every other metric.
        outside = np.ones(len(envelope), dtype=bool)
        outside[i_rise:i_decay + 1] = False
        background = float(np.median(envelope[outside])) if outside.any() else np.nan
        contrast = (float(envelope[i_peak]) / background
                    if background and background > 0 else np.inf)

        stats[name] = dict(
            t_rise=t_rise, t_decay=t_decay, t_peak=float(signal_t[i_peak]),
            f_rise=f_rise, f_peak=f_peak, f_decay=f_decay,
            t_decay_s=t_decay - float(signal_t[i_peak]), d_f=d_f, kind=kind,
            d_f_semitones=d_f_semitones, d_f_relative=d_f_relative,
            fmin=float(freq_inst[i_rise: i_decay + 1].min()),
            fmax=float(freq_inst[i_rise: i_decay + 1].max()),
            rise_is_edge=rise_is_edge, decay_is_edge=decay_is_edge,
            contrast=contrast,
            **centre,
        )
    return stats


# %% STACK QUALITY
def stack_quality(pilots, n_before, methods=STACK_METHODS):
    """Peak and SNR of every stack, referenced to its own pre-event noise.

    Parameters
    ----------
    pilots : dict
        Stacked pilots by estimator name.
    n_before : int
        Samples before the pick, used as the reference noise window.
    methods : tuple of str
        Estimators to measure.

    Returns
    -------
    dict
        One entry per estimator: ``peak``, ``mad_pre``, ``max_pre``, ``peak_mad_units``,
        ``snr_db``, ``peak_over_max_pre``.

    Notes
    -----
    The stack is built from traces divided by their own pre-event MAD, so its amplitude is
    already a signal-to-noise ratio rather than a strain. Expressing the peak in MAD units
    makes it dimensionless and comparable across clusters, which a.u. would not be. The MAD is
    measured over the pre-event window of the STACK, i.e. over the same samples the traces were
    normalised on; this is the definition used by
    2_Note_characterization_features_demo_v1.py (note_Amax / signal_mad).

    ``peak_over_max_pre`` is reported alongside it because the MAD is NOT a robust denominator
    for the phase-weighted stack. Measured on cluster 2 (140 traces)::

                    peak     MAD_pre   max_pre   peak/MAD   peak/max_pre
        mean      0.7647     0.0449    0.2257       17.0           3.4
        median    2.0962     0.0784    0.4278       26.7           4.9
        pws       0.0132     0.0002    0.0031       90.0           4.3

    The pws ratio looks three times better than the median's, but the peak-to-largest-
    background-sample ratio says the three are the same. PWS raises the coherent sum to a
    power, so the low-amplitude background is suppressed by many more orders of magnitude than
    the peak is: the MAD of its pre-event window collapses faster than the peak does, and the
    ratio inflates by itself. A pws stack is not three times cleaner than a median stack, it
    has a different amplitude law. Use ``peak_over_max_pre`` when the stacks have to be
    compared to each other.
    """
    pre_window = slice(0, n_before)
    stats = {}
    for name, trace in pilots.items():
        if name not in methods:
            continue
        peak = float(np.max(np.abs(trace)))
        pre_samples = trace[pre_window]
        mad_pre = float(np.median(np.abs(pre_samples - np.median(pre_samples))))
        max_pre = float(np.max(np.abs(pre_samples)))
        stats[name] = dict(
            peak=peak,
            mad_pre=mad_pre,
            max_pre=max_pre,
            peak_mad_units=peak / mad_pre if mad_pre > 0 else np.inf,
            snr_db=20.0 * np.log10(peak / mad_pre) if mad_pre > 0 else np.inf,
            peak_over_max_pre=peak / max_pre if max_pre > 0 else np.inf,
        )
    return stats


# %% TABLES
def make_tables(cluster_id, stack_channels, stack_picks, snr_single, cc_values, delays,
                polarity, selected, stack_stats, decay_stats, cc_pair_median, max_delay,
                cc_threshold, fmin_filt, fmax_filt):
    """Assemble the per-channel and per-stack output tables.

    Parameters
    ----------
    cluster_id : int
        Cluster the rows belong to.
    stack_channels : np.ndarray
        Channel number per noise-normalised trace.
    stack_picks : pandas.DataFrame
        Picks aligned to those traces; needs "concat_sample" and "t_concat_rel".
    snr_single : np.ndarray
        Per-trace single-trace SNR (peak over pre-event MAD, not dB).
    cc_values : np.ndarray
        Per-trace correlation coefficient against the final pilot.
    delays : np.ndarray
        Per-trace cross-correlation delay [s].
    polarity : np.ndarray
        Per-trace polarity applied by the alignment: -1 where the trace was inverted because
        its signed cc against the pilot was negative, +1 elsewhere.
    selected : np.ndarray
        Boolean selection mask.
    stack_stats : dict
        Output of ``stack_quality``.
    decay_stats : dict
        Output of ``note_attributes``.
    cc_pair_median : float
        Median pairwise cc among the selected traces.
    max_delay : float
        Delay window used by the alignment [s].
    cc_threshold : float
        Selection threshold that produced `selected`.
    fmin_filt, fmax_filt : float
        Analysis band [Hz], used to flag impossible raw frequency extremes.

    Returns
    -------
    tuple
        ``(stacking_table, summary_table)`` as DataFrames. The first has one row per channel
        that contributed a window; the second one row per (cluster x stack).

    Notes
    -----
    They are two tables because they are two granularities. ``polarity`` IS exported: with
    allow_polarity_flip True, about 45% of the selected traces are inverted, so the column
    carries real information and it is the only way to reconstruct which traces were flipped
    without re-running the alignment.

    ``fmin`` / ``fmax`` are the raw extremes of the instantaneous frequency over the note
    interval and they are exported WITH a flag, not silently. They are physically impossible on
    some clusters: -32.5 Hz on cluster 7, 5.1 Hz on cluster 3. The cause is the analytic signal
    passing through zero amplitude inside the interval, where the phase wraps by +-fs/2. The
    robust descriptors are ``f_center`` and the ``d_f_*`` family.

    ``slope_hz_s`` is exported together with its error, on purpose. On its own it looks like a
    note descriptor; with SE and |t| attached, every reader can see that it is not measurable
    here.
    """
    stacking_table = pd.DataFrame({
        "cluster_id": cluster_id,
        "channel": stack_channels,
        "concat_sample": stack_picks["concat_sample"].to_numpy(),
        "t_concat_rel": stack_picks["t_concat_rel"].to_numpy(),
        "snr_single": snr_single,
        "cc": cc_values,
        "delay_s": delays,
        "polarity": polarity,
        "selected": selected,
    })

    summary_rows = []
    for name, stats in stack_stats.items():
        note = decay_stats[name]
        duration = note["t_decay"] - note["t_rise"]
        summary_rows.append({
            "cluster_id": cluster_id,
            "stack": name,
            "n_used": int(np.asarray(selected, dtype=bool).sum()),
            "n_rejected": int((~np.asarray(selected, dtype=bool)).sum()),
            "cc_threshold": cc_threshold,
            "cc_selected_median": float(np.median(np.abs(np.asarray(cc_values)[
                np.asarray(selected, dtype=bool)]))),
            "cc_pairwise_median": cc_pair_median,
            # n_inverted is counted over the SELECTED traces: those are the ones that enter
            # the stack, so this is the number that explains the stack amplitude.
            "n_inverted": int((np.asarray(polarity)[
                np.asarray(selected, dtype=bool)] < 0).sum()),
            "max_delay_s": float(max_delay),
            "peak": stats["peak"],
            "peak_mad_units": stats["peak_mad_units"],
            "snr_stack_dB": stats["snr_db"],
            "peak_over_max_pre": stats["peak_over_max_pre"],
            "t_rise": note["t_rise"],
            "t_decay": note["t_decay"],
            "note_duration_s": duration,
            "f_ini": note["f_rise"],
            "f_end": note["f_decay"],
            "f_peak": note["f_peak"],
            "f_center": note["f_center"],
            "d_f_hz": note["d_f"],
            "d_f_semitones": note["d_f_semitones"],
            "d_f_relative": note["d_f_relative"],
            "sweep_kind": note["kind"],
            "slope_hz_s": note["slope_hz_s"],
            "slope_se_hz_s": note["slope_se_hz_s"],
            "slope_t": note["slope_t"],
            "note_contrast": note["contrast"],
            "fmin": note["fmin"],
            "fmax": note["fmax"],
            "bandwidth_hz": note["fmax"] - note["fmin"],
            "fminmax_artefact": bool(
                note["fmin"] < fmin_filt or note["fmax"] > fmax_filt
            ),
            "rise_at_array_edge": bool(note["rise_is_edge"]),
            "decay_at_array_edge": bool(note["decay_is_edge"]),
        })
    return stacking_table, pd.DataFrame(summary_rows)
