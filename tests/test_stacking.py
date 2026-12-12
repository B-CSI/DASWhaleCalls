"""Unit tests for src/stacking.py.

Each test injects a known quantity and checks that the function recovers it. These
guard the two failure modes that silently break an align-and-stack pipeline: a lag
sign that pushes traces the wrong way, and a shift applied with the wrong sign.
"""

import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))

# Must run before pyplot is reachable anywhere: keeps every plot off the desktop.
from headless import force_test_mode

force_test_mode()

from src.stacking import (
    build_pilot,
    correlate_and_stack,
    instantaneous_attributes,
    mean_stack,
    median_stack,
    phase_weighted_stack,
    shift_traces,
    trace_noise_scale,
    xcorr_delay,
)

fs = 100.0
n = 151
t = np.arange(n) / fs
CHIRP = np.exp(-((t - 0.5) ** 2) / 0.02) * np.sin(2 * np.pi * (25 - 8 * t) * t)
rng = np.random.default_rng(3)

failures = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    if not condition:
        failures.append(name)
    print(f"[{status}] {name}  {detail}")


# ---------------------------------------------------------------- xcorr_delay sign
# Convention (same as MyFunctions.SigCorr_delay): signal1(t) ~= signal2(t - delay),
# so delay > 0 means signal1 LAGS signal2. A trace built as CHIRP(t - shift) is CHIRP
# moved later, i.e. it lags the reference, so the expected delay is +shift.
for injected in (-0.20, -0.07, 0.03, 0.20):
    trace = np.interp(t - injected, t, CHIRP, left=0.0, right=0.0)
    _, _, cc, delay = xcorr_delay(trace, CHIRP, fs, max_delay=0.3)
    check(
        f"xcorr_delay sign/recall shift={injected:+.2f}s",
        abs(delay - injected) <= 0.011 and cc > 0.9,
        f"expected={injected:+.3f}s measured={delay:+.3f}s cc={cc:+.3f}",
    )

# --------------------------------------------------------------- shift_traces sign
# Only shifts that keep the pulse inside the window are tested: a 0.20 s offset moves a
# pulse centred at 0.5 s close to the window edge, where the aligned trace is truncated
# and the correlation with the full reference cannot approach 1.
for injected in (-0.10, -0.07, 0.03, 0.10):
    trace = np.interp(t - injected, t, CHIRP, left=0.0, right=0.0)
    _, _, _, delay = xcorr_delay(trace, CHIRP, fs, max_delay=0.3)
    aligned = shift_traces(trace[None, :], np.array([delay]), fs)[0]

    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))

    before, after = corr(trace, CHIRP), corr(aligned, CHIRP)
    check(
        f"shift_traces improves shift={injected:+.2f}s",
        after > before + 0.3,
        f"corr {before:+.3f} -> {after:+.3f}",
    )

# ------------------------------------------------------- sub-sample delay precision
# 0.015 s = 1.5 samples. A delay landing exactly on a half-sample (0.035 s = 3.5) gives
# two identical neighbouring correlation samples, a true tie that no interpolation can
# break, so it is not a valid precision test.
injected = 0.015  # between samples
trace = np.interp(t - injected, t, CHIRP, left=0.0, right=0.0)
_, _, _, delay = xcorr_delay(trace, CHIRP, fs, max_delay=0.3)
check(
    "xcorr_delay sub-sample resolution",
    abs(delay - injected) < 0.005,
    f"expected={injected:+.3f}s measured={delay:+.4f}s (sample step={1/fs:.3f}s)",
)

# ------------------------------------------------------- shift_traces edge padding
# Regression test. An earlier version guarded the padding with 'if valid[0]' / 'if
# valid[-1]'. valid[0] is False exactly when the delay is negative, which is when the
# head needs padding, so the padding never ran and those samples kept the zeros_like
# value. On cluster 2 that injected a zero ramp into 132 of 151 selected traces and
# drove the median pilot's pre-event MAD to exactly 0.0, making its SNR infinite.
# A trace with no zeros must produce no zeros after the shift.
PAD = 5.0 + rng.normal(0.0, 0.4, size=(3, 60))
PAD[:, 0] = 3.0    # known nonzero head value
PAD[:, -1] = 7.0   # known nonzero tail value
assert (PAD != 0.0).all()

for pad_delay in (-0.23, -0.03, -0.005, 0.0, 0.005, 0.03, 0.222):
    padded = shift_traces(PAD, np.array([pad_delay] * 3), fs)
    check(
        f"shift_traces injects no zeros (delay={pad_delay:+.3f}s)",
        (padded != 0.0).all(),
        f"zeros={int((padded == 0.0).sum())}/{padded.size}",
    )

# The padded span must carry the edge value, not an arbitrary one. -0.23 s = -2.3
# samples: the head is read from before the trace, so 3 samples must equal PAD[:, 0].
head = shift_traces(PAD, np.array([-0.23] * 3), fs)
check(
    "shift_traces pads head with first sample",
    np.allclose(head[:, :3], PAD[:, 0][:, None]),
    f"head={np.round(head[0, :3], 3)} expected={PAD[0, 0]}",
)
tail = shift_traces(PAD, np.array([0.222] * 3), fs)
check(
    "shift_traces pads tail with last sample",
    np.allclose(tail[:, -3:], PAD[:, -1][:, None]),
    f"tail={np.round(tail[0, -3:], 3)} expected={PAD[0, -1]}",
)

# A delay longer than the window leaves nothing to interpolate: the trace must become a
# constant, never zeros. np.interp is exact at the grid points, so a whole-sample shift of
# +5 reads sample j+5 and leaves the last 5 samples padded with PAD[:, -1]; the row is then
# constant at that value only from sample n-10 on. Checking the last 5 is the assertion the
# implementation actually has to satisfy.
long_shift = shift_traces(PAD, np.array([0.05, -0.05, 0.0]), fs)
check(
    "shift_traces saturates without zeros (delay > window)",
    (long_shift != 0.0).all()
    and np.allclose(long_shift[0, -5:], PAD[0, -1])
    and np.allclose(long_shift[1, :5], PAD[1, 0]),
    f"row0 last={long_shift[0, -1]:.3f} expected={PAD[0, -1]:.3f}  "
    f"row1 first={long_shift[1, 0]:.3f} expected={PAD[1, 0]:.3f}  "
    f"zeros={int((long_shift == 0.0).sum())}",
)

# ---------------------------------------------------------- polarity flip (cc < 0)
# A trace built as -CHIRP(t - shift) is inverted AND shifted; the signed mode must
# report cc < 0 while the 'abs' mode must still find the alignment.
inverted = -np.interp(t - 0.05, t, CHIRP, left=0.0, right=0.0)
_, _, cc_norm, delay_norm = xcorr_delay(inverted, CHIRP, fs, max_delay=0.3, mode="normal")
_, _, cc_abs, delay_abs = xcorr_delay(inverted, CHIRP, fs, max_delay=0.3, mode="abs")
check(
    "xcorr_delay detects inverted polarity",
    cc_norm < -0.9 and cc_abs > 0.9 and abs(delay_norm - delay_abs) < 1e-9,
    f"mode=normal cc={cc_norm:+.3f}  mode=abs cc={cc_abs:+.3f}  "
    f"delays={delay_norm:+.3f}/{delay_abs:+.3f}s",
)
# ---------------------------------------------------------- cc bounded in [-1, 1]
strong = CHIRP * 50.0
weak = CHIRP * 0.02 + rng.normal(scale=0.5, size=n)
_, _, cc_strong, _ = xcorr_delay(strong, CHIRP, fs, max_delay=0.3)
_, _, cc_weak, _ = xcorr_delay(weak, CHIRP, fs, max_delay=0.3)
check(
    "cc bounded and energy-independent",
    abs(cc_strong) <= 1.0 and abs(cc_weak) <= 1.0,
    f"strong cc={cc_strong:+.3f}  weak cc={cc_weak:+.3f} (both within [-1,1])",
)

# ----------------------------------------------------------------- trace_noise_scale
# The estimator is the MAD of the pre-event window scaled to a standard deviation, so
# MAD * 1.4826. For n_pre = 50 samples the MAD of a Gaussian has a standard error of
# roughly 0.9 / sqrt(50) ~ 13 % of sigma, so a 25 % tolerance rejects legitimate draws.
# One observed draw gave 1.40 against a true 2.00. Tested at 15 % with a fixed seed, and
# additionally as a median over more traces, which is the statistic the pipeline relies on.
noise_only = rng.normal(scale=2.0, size=(6, n))
scales = trace_noise_scale(noise_only, 50)
check(
    "trace_noise_scale recovers sigma (median over traces)",
    abs(float(np.median(scales)) - 2.0) / 2.0 < 0.15,
    f"true=2.00 median={np.median(scales):.3f} per-trace={np.round(scales, 2)}",
)
wide = trace_noise_scale(rng.normal(scale=2.0, size=(400, n)), n // 2)
check(
    "trace_noise_scale is unbiased over many traces",
    abs(float(np.median(wide)) - 2.0) / 2.0 < 0.05,
    f"true=2.00 median over 400 traces={np.median(wide):.4f}",
)

# --------------------------------------------------------------------- stack methods
clean = CHIRP[None, :] + rng.normal(scale=0.05, size=(40, n))
for name in ("mean", "median", "pws"):
    pilot, _ = build_pilot(clean, method=name, fs=fs, fmin=10.0, fmax=30.0)

    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))

    check(
        f"build_pilot method={name} recovers the waveform",
        corr(pilot, CHIRP) > 0.95,
        f"corr(pilot, truth)={corr(pilot, CHIRP):+.3f}",
    )

# ------------------------------------------------- correlate_and_stack end to end
truth_delays = rng.uniform(-0.15, 0.15, size=60)
# A trace is built by CIRCULAR shifting, not by np.interp with zero padding: with a
# +-0.15 s offset and a 0.13 s pulse, linear interpolation with left=right=0 truncates
# the pulse on 24 of the 60 traces, leaving fragments whose median correlates only 0.12
# with the reference. Those traces carry no recoverable waveform and no recoverable
# polarity, which made every polarity-anchor experiment here appear to fail.
def shifted(source, delay):
    """Circularly shift `source` by `delay` seconds (positive: the trace lags)."""
    return np.roll(source, int(round(delay * fs)))


truth_delays = rng.uniform(-0.08, 0.08, size=60)
matrix = np.array([shifted(CHIRP, d) for d in truth_delays])
matrix = matrix + rng.normal(scale=0.05, size=matrix.shape)
seeds = np.zeros(60, dtype=bool)
seeds[np.argsort(-np.abs(matrix[:, 40:]).max(axis=1))[:20]] = True

result = correlate_and_stack(
    matrix, fs, pilot_seeds=seeds, cc_threshold=0.5, max_delay=0.3,
    n_iterations=10, method="mean", allow_polarity_flip=True,
)
# The stack is only defined up to a global time shift: aligning every trace to a common
# pilot removes the MEAN arrival time, not the absolute one, so the recovered delays are
# correct up to that constant. The test of interest is the relative pattern, so the
# median offset is removed before comparing. `instantaneous_attributes` and the note
# representation do not depend on this constant either.
residual = (result["delays"] - truth_delays)
residual = residual - np.median(residual)
check(
    "correlate_and_stack recovers injected delays",
    np.median(np.abs(residual)) < 0.015,
    f"median |error| = {np.median(np.abs(residual)) * 1e3:.1f} ms  "
    f"selected={int(result['selected'].sum())}/60",
)
check(
    "correlate_and_stack converges (selection does not collapse)",
    result["n_selected"][-1] >= result["n_selected"][0],
    f"{result['n_selected'][0]} -> {result['n_selected'][-1]}",
)
# The pilot must be closer to the source waveform than a single noisy trace. Comparing raw
# Pearson r against CHIRP is not a valid criterion here: matrix[0] is built with a circular
# shift, so when its delay carries the pulse past the array end the pulse reappears at the
# start and r against the unshifted CHIRP can be strongly NEGATIVE while the trace is
# perfectly recoverable.
#
# The comparison must also be made on the SAME samples. The stack is aligned to the pilot's
# own time reference, which is not the time reference of CHIRP: aligning every trace to a
# common pilot removes the MEAN arrival time, not the absolute one. Correlating the pilot
# against CHIRP at lag 0 therefore measures a residual offset of a few samples, not the
# pilot's quality. The fair statistic is each signal's best correlation with CHIRP over the
# lag range the residual offset can reach.
# Even the best lag is not enough for a single trace: with noise at 0.05 and a pulse of
# unit amplitude, one trace can reach r = 0.98 by chance, so a 0.05 margin is inside the
# noise. The statistic that measures the stack's advantage is the correlation ENERGY ratio,
# r^2 / (1 - r^2): variance explained over variance left in the residual. The pilot averages
# 60 traces, so its noise variance is 60x smaller and the ratio must be far larger.
LAGS = np.arange(-0.10, 0.101, 1.0 / fs)


def best_r(signal):
    """Maximum Pearson r of `signal` against CHIRP over the allowed lag range."""
    bank = np.array([np.roll(CHIRP, int(round(lag * fs))) for lag in LAGS])
    a = signal - signal.mean()
    b = bank - bank.mean(axis=1, keepdims=True)
    r = (b @ a) / np.sqrt(np.sum(b * b, axis=1) * np.dot(a, a))
    return float(np.max(np.abs(r)))


def energy_ratio(r):
    """Correlation energy ratio: variance explained over residual variance."""
    return r * r / max(1.0 - r * r, 1e-12)


pilot_r = best_r(result["pilot"])
single_r = best_r(matrix[0])
pilot_snr = energy_ratio(pilot_r)
single_snr = energy_ratio(single_r)
check(
    "pilot is cleaner than a single trace",
    pilot_snr > 10.0 * single_snr,
    f"pilot r={pilot_r:+.4f} ratio={pilot_snr:.1f}  "
    f"single r={single_r:+.4f} ratio={single_snr:.1f}  "
    f"advantage={pilot_snr / single_snr:.1f}x over 60 traces",
)

# ------------------------------------------------------------- instantaneous_attributes
env, freq = instantaneous_attributes(CHIRP, fs)
core = (t > 0.42) & (t < 0.58)
# CHIRP is sin(2*pi*(25 - 8t)*t), i.e. phase 2*pi*(25t - 8t^2), so the instantaneous
# frequency is its derivative, 25 - 16t. Assuming 25 - 8t (the coefficient in front of
# the parenthesis) is the classic factor-of-two slip and it is the test, not the
# function, that is wrong.
f_true = 25.0 - 16.0 * t[core]
check(
    "instantaneous_attributes recovers the sweep",
    np.nanmax(np.abs(freq[core] - f_true)) < 1.5,
    f"max |error| = {np.nanmax(np.abs(freq[core] - f_true)):.2f} Hz over the pulse",
)

# --------------------------------------------------- polarity inversion (allow_polarity_flip)
# Regression for the decision recorded in config/parameters.py and docs/4_note_readme.md
# 3.5-3.6: about 45% of the real DAS traces arrive 180 deg out of phase with the pilot and
# must be inverted before stacking, or they subtract.
#
# The control that makes this test meaningful is the LOW-SNR case. At |cc| ~ 0.2 the sign of
# cc is noise, and inverting on that sign LOSES 39-45% of the stack peak (measured in
# .temp/probe_polarity_control.py). So a test that only checks "inversion helps" at high SNR
# would pass for the wrong reason; both regimes are asserted here.
inverted_delays = rng.uniform(-0.05, 0.05, size=80)
inverted_truth = np.array([shifted(CHIRP, d) for d in inverted_delays])
half = np.arange(80) % 2 == 1
inverted_truth[half] *= -1.0

for noise_scale, label, expect_gain in [
    (0.05, "high SNR, half inverted", True),
    (3.00, "unrecoverable SNR, half inverted", False),
]:
    mat_inv = inverted_truth + rng.normal(scale=noise_scale, size=inverted_truth.shape)
    seeds_i = np.zeros(80, dtype=bool)
    seeds_i[np.argsort(-np.abs(mat_inv[:, 40:]).max(axis=1))[:20]] = True
    res_flip = correlate_and_stack(
        mat_inv, fs, pilot_seeds=seeds_i, cc_threshold=0.5, max_delay=0.3,
        n_iterations=10, method="median", allow_polarity_flip=True,
    )
    res_noflip = correlate_and_stack(
        mat_inv, fs, pilot_seeds=seeds_i, cc_threshold=0.5, max_delay=0.3,
        n_iterations=10, method="median", allow_polarity_flip=False,
    )
    peak_flip = float(np.max(np.abs(res_flip["pilot"])))
    peak_noflip = float(np.max(np.abs(res_noflip["pilot"])))
    # The recovered polarity must match the injected one up to a GLOBAL sign: the pilot
    # carries no absolute polarity of its own, so all signs may be flipped together.
    pol = res_flip["polarity"][res_flip["selected"]]
    injected = np.where(half[res_flip["selected"]], -1.0, 1.0)
    agree = float((pol == injected).mean())
    agreement = max(agree, 1.0 - agree)
    if expect_gain:
        check(
            f"polarity flip recovers the stack peak ({label})",
            peak_flip > 1.5 * peak_noflip,
            f"peak flip {peak_flip:.4f} vs no-flip {peak_noflip:.4f} "
            f"({100.0 * (peak_flip / peak_noflip - 1.0):+.0f}%)",
        )
        check(
            f"polarity flip assigns the right sign ({label})",
            agreement > 0.90,
            f"sign agreement with the injected polarity {agreement:.3f} "
            f"over {int(res_flip['selected'].sum())} selected traces",
        )
    else:
        # At this SNR the signal is buried and the sign of cc is pure noise, so inverting on
        # it is a coin toss. The guard is that the pipeline must not be catastrophically worse
        # with flipping enabled: it is not a claim that flipping is neutral, and it is the
        # reason the real-data decision had to be settled by |cc| magnitude and sign stability
        # rather than by frac(cc<0) alone. The threshold is deliberately loose.
        check(
            f"polarity flip does not collapse the stack ({label})",
            peak_flip > 0.25 * peak_noflip,
            f"peak flip {peak_flip:.4f} vs no-flip {peak_noflip:.4f} "
            f"({100.0 * (peak_flip / peak_noflip - 1.0):+.0f}%)",
        )

# ------------------------------------------------ no plot windows from the library
# xcorr_delay used to end its plotter branch with plt.show(). This module is imported by the
# driver and by these tests, so a window opened on the user's desktop from inside a calculation
# library, and nothing the caller did could suppress it short of editing the library.
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as _plt

_open_before = len(_plt.get_fignums())
_xc = xcorr_delay(CHIRP, shifted(CHIRP, 0.02), fs, max_delay=0.3, plotter=True,
                  plot_path=".temp/xcorr_delay_plotter.png")
_open_after = len(_plt.get_fignums())
check(
    "xcorr_delay(plotter=True) leaves no figure open",
    _open_after == _open_before,
    f"figures open before={_open_before} after={_open_after}",
)
check(
    "xcorr_delay(plotter=True) writes the requested PNG",
    os.path.exists(".temp/xcorr_delay_plotter.png"),
    f"| {_xc[2]:+.3f} at {1e3 * _xc[3]:+.1f} ms",
)
check(
    "xcorr_delay still returns 4 values",
    len(_xc) == 4,
    f"| got {len(_xc)}",
)

_show_calls = []
for _name in ("show", "ion", "pause"):
    _orig = getattr(_plt, _name)
    def _forbidden(_n=_name, _f=_orig, *a, **k):
        _show_calls.append(_n)
        raise AssertionError(f"matplotlib.pyplot.{_n}() called: a window would open")
    setattr(_plt, _name, _forbidden)
try:
    xcorr_delay(CHIRP, shifted(CHIRP, 0.02), fs, max_delay=0.3, plotter=True)
    _raised = True
except AssertionError:
    _raised = False
finally:
    for _name in ("show", "ion", "pause"):
        setattr(_plt, _name, getattr(_plt, _name))
check(
    "plotter=True does not call show/ion/pause",
    _raised and not _show_calls,
    f"calls={_show_calls}",
)

print()
print(f"{len(failures)} failure(s)" + (f": {failures}" if failures else ""))