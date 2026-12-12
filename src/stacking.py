# %% Libs:
import numpy as np
import scipy as scp

# %% trace_noise_scale function:
def trace_noise_scale(matrix, n_pre):
    '''
    Estimates the per-trace noise scale from the pre-event part of each window.

    The scale is the MAD (Median Absolute Deviation) of the first n_pre samples of
    every trace, rescaled by 1.4826 so that it is a consistent estimator of the
    standard deviation for Gaussian noise. This scale is used to give every trace
    the same noise level before cross-correlation, which is required because the
    correlation coefficient of a low-SNR trace is dominated by its own noise floor.

    Normalizing by the noise scale (instead of by the trace peak) preserves the
    relative signal amplitude between traces, i.e. the geometrical attenuation and
    the DAS cos^2(theta) directivity pattern are not destroyed.

    Parameters:
    - matrix (numpy.ndarray): Matrix of trace windows, shape (n_traces, n_samples) [a.u.].
    - n_pre (int): Number of leading samples used as the pre-event noise window.

    Raises:
    - ValueError: If n_pre is not a positive integer or exceeds the trace length.

    Returns:
    - scale (numpy.ndarray): Noise scale of each trace [same units as matrix].

    Application:
    scale = trace_noise_scale(signal_matrix, n_before)

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    if not isinstance(n_pre, (int, np.integer)) or n_pre < 1:
        raise ValueError("n_pre must be a positive integer.")
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2-dimensional (n_traces, n_samples).")
    if n_pre > matrix.shape[1]:
        raise ValueError("n_pre exceeds the trace length.")

    pre = matrix[:, :n_pre]
    median = np.median(pre, axis=1, keepdims=True)
    mad = np.median(np.abs(pre - median), axis=1)
    scale = 1.4826 * mad

    # Guard against silent (dead) traces, which would blow up on division.
    floor = np.finfo(float).tiny
    scale = np.where(scale > floor, scale, np.nan)

    return scale

# %% xcorr_delay function:
def xcorr_delay(signal1, signal2, fs, max_delay=0.3, mode='normal', plotter=False,
                FontSize=12, plot_path=None):
    '''
    Normalized cross-correlation between two equal-length signals, with sub-sample delay.

    This is the stacking-oriented counterpart of MyFunctions.SigCorr_delay. It keeps the
    same mode semantics ('normal' keeps the sign of the correlation peak, 'abs' ignores
    it), but it changes two things that matter when the result feeds a threshold and a
    stack:

    1. Correct overlap handling and per-lag normalization. Every lag is normalized by
       the geometric mean of the two overlapping window energies, so the peak is a true
       correlation coefficient in [-1, 1] and a single threshold is comparable across
       traces. Truncating the wrong side of the overlap makes the coefficient decorrelate
       the pulse of one trace against the noise of the other, which makes an iterative
       align-and-stack diverge instead of converge.
    2. Parabolic interpolation of the correlation peak. At fs = 100 Hz an integer lag
       step is 10 ms, which is ~72 degrees of phase at 20 Hz and enough to blur the
       instantaneous frequency of the stack.

    Sign convention:
    delay is defined by   signal1(t) ~= signal2(t - delay),
    i.e. delay > 0 means signal1 is signal2 taken LATER, so signal1 LAGS signal2.
    This is the convention of MyFunctions.SigCorr_delay ("if less than zero, signal1
    leads signal2") and of scipy.signal.correlate, and it is the convention shift_traces
    expects: the alignment is obtained by resampling signal1 at t - delay.

    Parameters:
    - signal1 (numpy.ndarray): First signal (the trace being aligned).
    - signal2 (numpy.ndarray): Second signal (the reference/pilot), same length as signal1.
    - fs (float): Sampling frequency [Hz].
    - max_delay (float, optional): Maximum |delay| searched [s]. Defaults to 0.3.
    - mode (str, optional): 'normal' to keep the correlation sign, 'abs' to use its
      magnitude (i.e. to disable polarity flips). Defaults to 'normal'.
    - plotter (bool, optional): Flag to draw the correlation and its peak. The figure is
      saved to plot_path and CLOSED; it is never shown, because this is a library and a
      window here cannot be suppressed by the caller. Default is False.
    - FontSize (int, optional): Font size for plot labels and ticks (default=12).
    - plot_path (str or None, optional): Where to save the figure when plotter is True.
      Defaults to None, which draws the figure and closes it without writing anything.

    Raises:
    - ValueError: If the signals have different lengths or are not 1-dimensional.
    - ValueError: If mode is not 'normal' or 'abs'.

    Returns:
    - corr (numpy.ndarray): Normalized cross-correlation over the searched delays [a.u., -1..1].
    - delay_axis (numpy.ndarray): Delay axis of corr [s].
    - cc (float): Correlation coefficient at the peak [a.u., -1..1]. Signed if mode='normal'.
    - delay (float): Delay of signal1 with respect to signal2 [s]. Negative: signal1 leads.

    Application:
    corr, delay_axis, cc, delay = xcorr_delay(trace, pilot, fs, max_delay=0.3, mode='normal')

    Note:
    - Traces with zero energy in every overlapping window return cc = 0 and delay = 0,
      so they are rejected by any positive threshold instead of producing a spurious peak.

    Created/Last modified: 2026-12-12
    '''
    signal1 = np.asarray(signal1, dtype=float)
    signal2 = np.asarray(signal2, dtype=float)
    if signal1.ndim != 1 or signal2.ndim != 1:
        raise ValueError("signal1 and signal2 must be 1-dimensional.")
    if signal1.shape != signal2.shape:
        raise ValueError("signal1 and signal2 must have the same length.")
    if mode not in ('normal', 'abs'):
        raise ValueError("mode must be 'normal' or 'abs'.")

    n = signal1.size
    max_delay = float(max_delay)
    max_lag = int(np.floor(max_delay * fs))
    max_lag = int(np.clip(max_lag, 0, n - 1))
    lags = np.arange(-max_lag, max_lag + 1)

    # signal2(t - L) ~= signal1(t), so the overlap pairs are
    # (signal1[L:], signal2[:n - L]) for L >= 0 and (signal1[:n + L], signal2[-L:]) for L < 0.
    corr = np.zeros(lags.size, dtype=float)
    for k, lag in enumerate(lags):
        if lag >= 0:
            a = signal1[lag:]
            b = signal2[:n - lag]
        else:
            a = signal1[:n + lag]
            b = signal2[-lag:]
        denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
        if denom > 0.0:
            corr[k] = np.dot(a, b) / denom

    # The peak is searched on the MAGNITUDE in both modes. Searching corr itself in
    # 'normal' mode would miss an inverted trace entirely: its best alignment is the
    # MINIMUM of corr, so argmax would report a spurious lag on the noise. The modes
    # differ only in what is reported, not in where the peak is looked for.
    magnitude = np.abs(corr)
    peak = int(np.argmax(magnitude))
    # 'abs' mode ignores polarity, so its coefficient is forced to the positive branch.
    # 'normal' mode keeps the sign: a negative cc is what tells the caller to flip the
    # trace before stacking it.
    cc = float(abs(corr[peak]) if mode == 'abs' else corr[peak])

    # Parabolic interpolation of the magnitude peak for sub-sample resolution.
    # The vertex offset is measured in axis-index units, which grow with the delay, so
    # it must be ADDED to the integer lag. Negating it here would refine the sub-sample
    # position in the wrong direction and cap the resolution at half a sample.
    delay = float(lags[peak])
    if 0 < peak < lags.size - 1:
        y_m = magnitude[peak - 1]
        y_0 = magnitude[peak]
        y_p = magnitude[peak + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if denom != 0.0:
            shift = 0.5 * (y_m - y_p) / denom
            if abs(shift) <= 1.0:
                delay += shift
    delay = float(delay) / fs

    delay_axis = lags.astype(float) / fs
    if plotter:
        # Debugging aid, but it does NOT open a window. This module is imported by the note
        # driver and by the tests, and a bare plt.show() here meant a figure window appeared on
        # the user's desktop from inside a calculation library, with no way to suppress it short
        # of editing the library. The figure is saved to plot_path instead and closed, so nothing
        # is left open and the caller still gets to look at it.
        import matplotlib.pyplot as plt
        figure = plt.figure(figsize=(8, 5))
        ax = figure.add_subplot(111)
        ax.plot(delay_axis, corr, color='blue', linewidth=1.0, label='XNCC')
        ax.axvline(delay, color='red', linestyle='--', label=f'delay = {delay*1e3:.2f} ms')
        ax.plot(delay, cc, 'x', color='red', label=f'cc = {cc:.3f}')
        ax.axvspan(-max_delay, max_delay, color='grey', alpha=0.15,
                   label=f'search window = +/-{max_delay*1e3:.0f} ms')
        ax.set_xlabel('Delay [s]', fontsize=FontSize - 2)
        ax.set_ylabel('Correlation coeff. [a.u.]', fontsize=FontSize - 2)
        ax.set_title(f'xcorr_delay()\nmode: {mode}  |  max_delay: {max_delay:.2f} s',
                     fontsize=FontSize)
        ax.set_xlim(delay_axis[0], delay_axis[-1])
        ax.set_ylim(-1.05, 1.05)
        ax.legend(fontsize=FontSize - 3)
        ax.grid(True, linewidth=0.3, alpha=0.6)
        ax.tick_params(axis='both', labelsize=FontSize - 2)
        figure.tight_layout()
        if plot_path:
            figure.savefig(plot_path, dpi=120)
        plt.close(figure)

    return corr, delay_axis, cc, delay

# %% pairwise_cc_matrix function:
def pairwise_cc_matrix(matrix, max_delay=0.3, mode='normal'):
    '''
    Computes the trace-trace correlation-coefficient matrix (quality control).

    Each entry is the peak normalized cross-correlation between two traces within the
    +-max_delay search window. It is a diagnostic only: the alignment pipeline uses a
    single evolving pilot, not pairwise delays, because pairwise lags are not directly
    stackable and would require a tomographic inversion to become absolute shifts.

    Parameters:
    - matrix (numpy.ndarray): Matrix of aligned trace windows, shape (n_traces, n_samples).
    - max_delay (float, optional): Maximum |delay| searched [s]. Defaults to 0.3.
    - mode (str, optional): 'normal' or 'abs', as in xcorr_delay. Defaults to 'normal'.

    Returns:
    - cc_matrix (numpy.ndarray): Square matrix of correlation coefficients [a.u., -1..1].

    Application:
    cc_matrix = pairwise_cc_matrix(aligned_matrix, max_delay=0.3)

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    n_traces = matrix.shape[0]
    cc_matrix = np.zeros((n_traces, n_traces), dtype=float)
    for i in range(n_traces):
        for j in range(i + 1, n_traces):
            _, _, cc, _ = xcorr_delay(matrix[i], matrix[j], 1.0,
                                      max_delay=float(max_delay), mode=mode)
            cc_matrix[i, j] = cc
            cc_matrix[j, i] = cc
    np.fill_diagonal(cc_matrix, 1.0)

    return cc_matrix

# %% mean_stack function:
def mean_stack(matrix, weights=None):
    '''
    Computes the (optionally weighted) arithmetic mean stack of a set of traces.

    Parameters:
    - matrix (numpy.ndarray): Matrix of aligned traces, shape (n_traces, n_samples).
    - weights (numpy.ndarray, optional): Per-trace weights, shape (n_traces,).
      Defaults to uniform weights.

    Raises:
    - ValueError: If matrix is not 2-dimensional or weights have the wrong shape.

    Returns:
    - stack (numpy.ndarray): Stacked trace, shape (n_samples,).

    Application:
    pilot = mean_stack(aligned_matrix)

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2-dimensional (n_traces, n_samples).")

    if weights is None:
        return matrix.mean(axis=0)

    weights = np.asarray(weights, dtype=float)
    if weights.shape != (matrix.shape[0],):
        raise ValueError("weights must have shape (n_traces,).")
    total = weights.sum()
    if total == 0.0:
        return np.zeros(matrix.shape[1], dtype=float)

    return (weights[:, None] * matrix).sum(axis=0) / total

# %% median_stack function:
def median_stack(matrix):
    '''
    Computes the median stack of a set of traces.

    The median is robust to individual traces whose pick is wrong or whose window is
    contaminated by an unrelated event, at the price of a higher variance than the mean
    when the noise is Gaussian.

    Parameters:
    - matrix (numpy.ndarray): Matrix of aligned traces, shape (n_traces, n_samples).

    Raises:
    - ValueError: If matrix is not 2-dimensional.

    Returns:
    - stack (numpy.ndarray): Stacked trace, shape (n_samples,).

    Application:
    pilot = median_stack(aligned_matrix)

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2-dimensional (n_traces, n_samples).")

    return np.median(matrix, axis=0)

# %% phase_weighted_stack function:
def phase_weighted_stack(matrix, fs, fmin=None, fmax=None, p=2):
    '''
    Computes the Phase Weighted Stack (PWS) of a set of aligned traces.

    Implements Schimmel, M. & Paulssen, H., 1997, GJI 131, 497-512. For every sample
    the analytic signal of each trace is formed, normalized to unit amplitude, and the
    magnitude of their vector mean is taken as a local coherence measure:

        coherence(t) = | (1/N) * sum_i exp(j*angle(hilbert(x_i(t)))) |

    The coherence is raised to the power p and used as the weight of a linear stack.
    Samples where the traces agree in phase get coherence ~1 and pass through; samples
    where they disagree are suppressed. The result is a stack that preserves sharp,
    coherent onsets better than a plain mean.

    Parameters:
    - matrix (numpy.ndarray): Matrix of aligned traces, shape (n_traces, n_samples).
    - fs (float): Sampling frequency [Hz].
    - fmin (float, optional): Lower band for the analytic coherence [Hz]. Defaults to None.
    - fmax (float, optional): Upper band for the analytic coherence [Hz]. Defaults to None.
    - p (int, optional): Coherence exponent. Higher p is more selective. Defaults to 2.

    Raises:
    - ValueError: If matrix is not 2-dimensional.

    Returns:
    - stack (numpy.ndarray): Stacked trace, shape (n_samples,).
    - coherence (numpy.ndarray): Local phase coherence in [0, 1], shape (n_samples,).

    Application:
    pilot, coh = phase_weighted_stack(aligned_matrix, fs, fmin=10.0, fmax=30.0)

    Note:
    - The band selection is optional and only affects the coherence estimate; the
      stacked amplitudes come from the input traces unchanged.

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2-dimensional (n_traces, n_samples).")

    data = matrix
    if fmin is not None or fmax is not None:
        lo = fmin if fmin is not None else 0.0
        hi = fmax if fmax is not None else fs / 2.0
        spec = np.fft.rfft(data, axis=1)
        freqs = np.fft.rfftfreq(data.shape[1], d=1.0 / fs)
        band = (freqs >= lo) & (freqs <= hi)
        spec = spec * band[None, :]
        data = np.fft.irfft(spec, n=data.shape[1], axis=1)

    analytic = scp.signal.hilbert(data, axis=1)
    amplitude = np.abs(analytic)
    # Unit-amplitude phase vectors; silent samples contribute no direction.
    with np.errstate(divide='ignore', invalid='ignore'):
        phases = np.where(amplitude > 0.0, analytic / amplitude, 0.0 + 0.0j)
    coherence = np.abs(phases.mean(axis=0)) ** int(p)

    stack = (coherence[None, :] * data).mean(axis=0)

    return stack, coherence

# %% build_pilot function:
def build_pilot(matrix, method='mean', weights=None, fs=None, fmin=None, fmax=None):
    '''
    Builds a stacked pilot trace with the selected estimator.

    Parameters:
    - matrix (numpy.ndarray): Matrix of aligned traces, shape (n_traces, n_samples).
    - method (str, optional): 'mean', 'median' or 'pws'. Defaults to 'mean'.
    - weights (numpy.ndarray, optional): Per-trace weights, used by 'mean'. Defaults to None.
    - fs (float, optional): Sampling frequency [Hz], required by 'pws'. Defaults to None.
    - fmin (float, optional): Lower band for 'pws' [Hz]. Defaults to None.
    - fmax (float, optional): Upper band for 'pws' [Hz]. Defaults to None.

    Raises:
    - ValueError: If method is unknown, or if method='pws' and fs is not given.
    - ValueError: If matrix has no traces.

    Returns:
    - pilot (numpy.ndarray): Stacked pilot trace, shape (n_samples,).
    - coherence (numpy.ndarray or None): Phase coherence for 'pws', None otherwise.

    Application:
    pilot, _ = build_pilot(aligned_matrix, method='median')

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("matrix must be a non-empty 2-dimensional array.")

    if method == 'mean':
        return mean_stack(matrix, weights=weights), None
    if method == 'median':
        return median_stack(matrix), None
    if method == 'pws':
        if fs is None:
            raise ValueError("fs is required for method='pws'.")
        return phase_weighted_stack(matrix, fs, fmin=fmin, fmax=fmax)

    raise ValueError("method must be 'mean', 'median' or 'pws'.")

# %% shift_traces function:
def shift_traces(matrix, delays, fs):
    '''
    Applies fractional-sample time shifts to traces by linear interpolation.

    The sign convention matches xcorr_delay, where delay > 0 means the trace LAGS the
    reference by that amount, i.e.

        trace(t) ~= pilot(t - delay)

    Resolving the pilot from the trace therefore requires evaluating it at a LATER time:

        trace(t + delay) ~= pilot(t)

    so the resampling positions are t + delay. Applying the shift with the opposite sign
    doubles the misalignment instead of removing it, which makes an iterative
    align-and-stack diverge instead of converge.

    Parameters:
    - matrix (numpy.ndarray): Matrix of traces, shape (n_traces, n_samples).
    - delays (numpy.ndarray): Per-trace delay measured by xcorr_delay [s], shape (n_traces,).
    - fs (float): Sampling frequency [Hz].

    Raises:
    - ValueError: If delays has the wrong shape.

    Returns:
    - shifted (numpy.ndarray): Traces aligned to the reference, shape (n_traces, n_samples).
      Samples requested outside the original window are filled with the trace's own first or
      last value, never with zeros.

    Application:
    aligned = shift_traces(signal_matrix, delays, fs)

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    delays = np.asarray(delays, dtype=float)
    if delays.shape != (matrix.shape[0],):
        raise ValueError("delays must have shape (n_traces,).")

    n_samples = matrix.shape[1]
    base = np.arange(n_samples, dtype=float)
    shifted = np.empty_like(matrix)
    for i in range(matrix.shape[0]):
        # trace(t + delay) ~= pilot(t)
        positions = base + float(delays[i]) * fs
        valid = (positions >= 0.0) & (positions <= n_samples - 1)
        shifted[i, valid] = np.interp(positions[valid], base, matrix[i])
        # Edge-value padding instead of zeros: a zero ramp at the window edge is a
        # broadband artefact that the next correlation pass would read as structure.
        #
        # The padded span must be located from the valid mask itself. Testing valid[0]
        # and valid[-1], as an earlier version did, guards the wrong condition: valid[0]
        # is False exactly when the delay is negative, which is when the head needs
        # padding, so the padding never ran and the head stayed at the zeros_like value.
        # Measured on cluster 2 that injected a zero ramp into 132 of 151 selected traces
        # and drove the median pilot's pre-event MAD to exactly 0.0.
        if not valid.any():
            # The whole window falls outside the trace: nothing can be interpolated.
            shifted[i, :] = matrix[i, 0]
            continue
        first_valid = int(np.argmax(valid))
        last_valid = int(n_samples - 1 - np.argmax(valid[::-1]))
        shifted[i, :first_valid] = matrix[i, 0]
        shifted[i, last_valid + 1:] = matrix[i, -1]

    return shifted

# %% correlate_and_stack function:
def correlate_and_stack(matrix, fs, pilot_seeds, cc_threshold=0.5, max_delay=0.3,
                        n_iterations=10, method='mean', allow_polarity_flip=True,
                        fmin=None, fmax=None, printter=False):
    '''
    Iterative cross-correlation alignment and selective stacking (robust pilot build-up).

    Follows the procedure of Horne et al. (2025), Front. Mar. Sci. 12:1603541, sec. 2.2:
    correlate every trace against a pilot, keep only the traces whose correlation
    coefficient exceeds a threshold, align them and stack them to obtain a better pilot,
    and repeat. Each iteration therefore uses a better pilot and can grow or shrink the
    contributing set.

    Per iteration and trace i:
        cc_i, delay_i = XNCC(trace_i, pilot)
        polarity_i    = sign(cc_i)          (only if allow_polarity_flip)
        selected_i    = |cc_i| >= cc_threshold
        pilot         = stack(polarity_i * shift(trace_i, delay_i))

    Parameters:
    - matrix (numpy.ndarray): Matrix of trace windows, shape (n_traces, n_samples).
    - fs (float): Sampling frequency [Hz].
    - pilot_seeds (numpy.ndarray): Boolean mask or integer indices selecting the traces
      used to build the initial pilot.
    - cc_threshold (float, optional): Minimum |cc| to contribute to the stack. Defaults to 0.5.
    - max_delay (float, optional): Maximum |delay| searched [s]. Defaults to 0.3.
    - n_iterations (int, optional): Number of correlation/stack iterations. Defaults to 10.
    - method (str, optional): Pilot estimator, see build_pilot. Defaults to 'mean'.
    - allow_polarity_flip (bool, optional): If True, traces with cc < 0 are inverted
      instead of being discarded, and mode='normal' is used. If False, mode='abs' is
      used and no trace is inverted. Defaults to True.
    - fmin (float, optional): Lower band for the PWS coherence [Hz]. Defaults to None.
    - fmax (float, optional): Upper band for the PWS coherence [Hz]. Defaults to None.
    - printter (bool, optional): Flag to print the progress of each iteration. Default is False.

    Raises:
    - ValueError: If no trace is selected in the first iteration.

    Returns:
    - result (dict): Dictionary with:
        'pilot' (numpy.ndarray): final stacked pilot [a.u.];
        'coherence' (numpy.ndarray or None): PWS coherence, None unless method='pws';
        'cc' (numpy.ndarray): correlation coefficient of each trace in the last iteration [a.u.];
        'delays' (numpy.ndarray): delay of each trace in the last iteration [s];
        'polarity' (numpy.ndarray): +1/-1 applied to each trace in the last iteration;
        'selected' (numpy.ndarray): boolean mask of traces in the stack (last iteration);
        'aligned' (numpy.ndarray): polarity-flipped and time-shifted traces [a.u.];
        'n_selected' (list of int): traces in the stack per iteration;
        'pilot_history' (list of numpy.ndarray): pilot per iteration;
        'best_iteration' (int): iteration whose snapshot is returned (0-based);
        'best_score' (float): mean |cc| over the selected traces at that iteration.

    Note:
    The returned arrays are the snapshot of the BEST iteration, not of the last one. The
    loop oscillates on real data (median |cc| and selection size alternate), so the last
    iteration is not reliably the best one.

    Application:
    result = correlate_and_stack(signal_matrix, fs, seeds, cc_threshold=0.5, method='pws')

    Created/Last modified: 2026-12-12
    '''
    matrix = np.asarray(matrix, dtype=float)
    n_traces, n_samples = matrix.shape

    if np.asarray(pilot_seeds).dtype == bool:
        seeds = np.asarray(pilot_seeds, dtype=bool)
    else:
        seeds = np.zeros(n_traces, dtype=bool)
        seeds[np.asarray(pilot_seeds, dtype=int)] = True
    if not seeds.any():
        raise ValueError("pilot_seeds selects no trace.")

    mode = 'normal' if allow_polarity_flip else 'abs'

    # Initial pilot (bootstrap). A plain median of the seed traces is useless whenever
    # their arrival-time spread is comparable to the signal duration: median-averaging
    # pulses that are offset by +-0.14 s cancels the pulse and keeps the noise, leaving a
    # flat pilot whose correlation with every trace stays below any sane threshold, so the
    # iteration cannot even start. The seeds are therefore aligned against their own
    # median in a few passes, each pass re-stacking and re-correlating, which converges
    # because the median improves as the seeds line up.
    #
    # The bootstrap search window is deliberately narrower than max_delay: it only has to
    # remove the seed spread, and a wide window lets noisy seeds latch onto large
    # spurious lags that a single pass cannot undo.
    seed_traces = matrix[seeds]
    bootstrap_delay = min(float(max_delay), 0.15)
    pilot = np.median(seed_traces, axis=0)
    seed_delays = np.zeros(seed_traces.shape[0], dtype=float)
    for _ in range(3):
        for i in range(seed_traces.shape[0]):
            _, _, _, seed_delays[i] = xcorr_delay(
                seed_traces[i], pilot, fs, max_delay=bootstrap_delay, mode='abs'
            )
        pilot = median_stack(shift_traces(seed_traces, seed_delays, fs))

    coherence = None

    cc = np.zeros(n_traces, dtype=float)
    delays = np.zeros(n_traces, dtype=float)
    polarity = np.ones(n_traces, dtype=float)
    selected = seeds.copy()
    aligned = matrix.copy()

    n_selected = []
    pilot_history = []
    # Best-iteration tracker, see the snapshot inside the loop.
    best_score = -np.inf
    best = None

    # Polarity anchor.
    # The stack carries no absolute polarity of its own: it is built from the seed traces
    # and inherits their majority sign, so noise in that majority can flip the whole
    # pilot. Measured on synthetic data: pilot correlation -0.87 against the true
    # waveform while the fitted delays were still correct (r = 0.996), so nothing else in
    # the pipeline flagged it, and the inverted solution was self-sustaining - the anchor
    # fixed it at iteration 0 and the next stack flipped it back.
    #
    # Anchoring must therefore be done on the ALIGNED trace and with the SIGNED
    # coefficient. Two cheaper variants were tried and measured to fail:
    #   * median projection of the raw traces onto the pilot: dominated by noise, it
    #     returned +1.0 (no flip) while the pilot was anti-correlated at -0.87;
    #   * highest-amplitude trace: its peak is often noise, and on the failing cases that
    #     trace correlated -0.77 and -0.28 with the truth, anchoring the stack to a
    #     polarity set by a noise transient.
    # The reference is the trace with the best signed correlation with the pilot after
    # alignment, which is the same quantity the pipeline optimises everywhere else.
    def _signed_best_against_pilot(matrix_, pilot_):
        """Return (index, signed cc, delay) of the trace best matching the pilot."""
        best_cc, best = -np.inf, (0, 0.0, 0.0)
        for j in range(matrix_.shape[0]):
            _, _, cc_j, delay_j = xcorr_delay(matrix_[j], pilot_, fs,
                                              max_delay=max_delay, mode="normal")
            if cc_j > best_cc:
                best_cc, best = cc_j, (j, cc_j, delay_j)
        return best

    for iteration in range(int(n_iterations)):
        for i in range(n_traces):
            _, _, cc_i, delay_i = xcorr_delay(matrix[i], pilot, fs,
                                              max_delay=max_delay, mode=mode)
            cc[i] = cc_i
            delays[i] = delay_i
            if allow_polarity_flip:
                polarity[i] = -1.0 if cc_i < 0.0 else 1.0
            else:
                polarity[i] = 1.0
        selected = np.abs(cc) >= float(cc_threshold)

        if not selected.any():
            # An empty selection is not fatal. It happens when the pilot of the previous
            # iteration is momentarily poor (for example right after a polarity flip) and
            # every coefficient drops below the threshold. Keeping the best-coherence
            # traces lets the next iteration recover instead of aborting a run that was
            # converging. The floor is the larger of the seed set and 10% of the traces,
            # so the pilot can never be rebuilt from a single trace.
            floor = max(int(seeds.sum()), int(np.ceil(0.1 * n_traces)), 1)
            floor = min(floor, n_traces)
            order = np.argsort(-np.abs(cc))
            selected = np.zeros(n_traces, dtype=bool)
            selected[order[:floor]] = True
            if printter:
                print(
                    f"  iter {iteration + 1:2d}: no trace reached cc_threshold="
                    f"{cc_threshold}, falling back to the {floor} best-coherence traces"
                )

        aligned = polarity[:, None] * shift_traces(matrix, delays, fs)
        pilot, coherence = build_pilot(aligned[selected], method=method,
                                       fs=fs, fmin=fmin, fmax=fmax)

        # Re-anchor after the stack is rebuilt. The reference must be the RAW traces: if
        # the aligned ones are used, they were built with the current pilot and are by
        # construction positively correlated with it, so the test is tautological and the
        # inverted solution can never be detected. That tautology is why three earlier
        # anchor variants produced byte-identical results.
        _, best_cc, _ = _signed_best_against_pilot(matrix, pilot)
        if best_cc < 0.0:
            pilot = -pilot

        n_selected.append(int(selected.sum()))
        pilot_history.append(pilot.copy())

        # Snapshot of the best iteration so far. The loop does not converge monotonically:
        # measured on cluster 2 the median |cc| went 0.684, 0.545, 0.613, 0.665, 0.687,
        # 0.670, 0.560, 0.608, 0.567, 0.659 and the selection size oscillated between 118
        # and 157 traces. Returning the LAST iteration would therefore report whichever
        # state the loop happened to stop on. The quality score is the mean coherence of
        # the stack, mean|cc| over the selected traces, which rewards both a strong and a
        # broad stack; the number of traces alone would prefer a loose threshold.
        score = float(np.mean(np.abs(cc[selected])))
        if score > best_score:
            best_score = score
            best = {
                "iteration": iteration,
                "pilot": pilot.copy(),
                "coherence": None if coherence is None else coherence.copy(),
                "cc": cc.copy(),
                "delays": delays.copy(),
                "polarity": polarity.copy(),
                "selected": selected.copy(),
                "aligned": aligned.copy(),
                "score": score,
            }

        if printter:
            print(
                f"  iter {iteration + 1:2d}: selected {selected.sum():4d}/{n_traces}"
                f"  median|cc| = {np.median(np.abs(cc)):.3f}"
                f"  median|delay| = {np.median(np.abs(delays)) * 1e3:.1f} ms"
            )

    return {
        "pilot": best["pilot"],
        "coherence": best["coherence"],
        "cc": best["cc"],
        "delays": best["delays"],
        "polarity": best["polarity"],
        "selected": best["selected"],
        "aligned": best["aligned"],
        "n_selected": n_selected,
        "pilot_history": pilot_history,
        "best_iteration": best["iteration"],
        "best_score": best["score"],
    }

# %% instantaneous_attributes function:
def instantaneous_attributes(trace, fs, smooth_samples=None):
    '''
    Computes the analytic envelope and the instantaneous frequency of a trace.

    This is the attribute pair of Horne et al. (2025), Fig. 7: the Hilbert envelope
    and the instantaneous frequency

        f_i(t) = (1 / 2*pi) * d/dt angle(hilbert(x(t)))

    computed via the discrete phase difference between consecutive samples, which is
    immune to the 2*pi wraps that a plain np.gradient of the unwrapped phase amplifies
    at the edges.

    Parameters:
    - trace (numpy.ndarray): Input trace [a.u.].
    - fs (float): Sampling frequency [Hz].
    - smooth_samples (int, optional): If given, a Savitzky-Golay smoothing of this
      length is applied to f_i to suppress the residual spikes of low-SNR segments.
      Defaults to None (no smoothing).

    Raises:
    - ValueError: If trace is not 1-dimensional or shorter than 3 samples.

    Returns:
    - envelope (numpy.ndarray): Analytic envelope, same length as trace [same units].
    - freq_inst (numpy.ndarray): Instantaneous frequency [Hz], same length as trace.
      Set to NaN where the envelope is zero.

    Application:
    env, freq_inst = instantaneous_attributes(pilot, fs, smooth_samples=11)

    Note:
    - The instantaneous frequency of a single low-SNR trace is dominated by noise: the
      phase is not monotonic in the envelope minima, so f_i oscillates wildly around the
      true value. It becomes meaningful on a stacked trace.

    Created/Last modified: 2026-12-12
    '''
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 1 or trace.size < 3:
        raise ValueError("trace must be a 1-dimensional array with at least 3 samples.")

    analytic = scp.signal.hilbert(trace)
    envelope = np.abs(analytic)

    phase = np.unwrap(np.angle(analytic))
    freq_inst = np.full(trace.size, np.nan, dtype=float)
    freq_inst[1:] = np.diff(phase) * fs / (2.0 * np.pi)
    freq_inst[0] = freq_inst[1]

    freq_inst[envelope <= 0.0] = np.nan

    if smooth_samples is not None and int(smooth_samples) >= 3:
        window = int(smooth_samples)
        if window % 2 == 0:
            window += 1
        valid = ~np.isnan(freq_inst)
        if valid.sum() > window:
            filled = np.interp(np.arange(trace.size),
                               np.arange(trace.size)[valid], freq_inst[valid])
            smoothed = scp.signal.savgol_filter(filled, window_length=window, polyorder=3)
            freq_inst = np.where(valid, smoothed, np.nan)

    return envelope, freq_inst
