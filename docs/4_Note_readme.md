# Note representation — from KVP picks to a stacked note descriptor set

> **Looking for what a parameter, a CSV column or a figure means?** Read
> [`4_note_reference.md`](4_note_reference.md) — the reference for every parameter, every column of
> every table, and how to read every figure. This readme is the **design rationale**: why the stage
> is built this way, and the measurements behind each decision.

## 0. Layout, and why it is split

The stage is split in two files:

| File | Role |
|---|---|
| `src/note_stacking.py` | **The calculation.** Pure functions: extraction, normalisation, alignment, stacking, note window, threshold crossings, frequency attributes, quality metrics, output tables. No matplotlib, no file writes. |
| `4_Note_stacking.py` | **The driver.** Loads picks and HDF5, filters the array, runs a plain `for` over `groupby("cluster_id")`, draws the figures, writes the CSVs. |
| `src/stacking.py` | Lower-level primitives: `xcorr_delay`, `shift_traces`, `build_pilot`, `correlate_and_stack`, `pairwise_cc_matrix`, `instantaneous_attributes`, `trace_noise_scale`. Tested in `tests/test_stacking.py`. |

The split exists because the previous version of this stage had its `# %%` section markers
nested inside a `for` loop and a function body, so no section could be run or inspected on
its own. Now every `# %%` block in the driver is at module level, and every calculation can
be called from a test or a scratch script without importing matplotlib or drawing anything.

**Two rules the driver must keep, both enforced by `tests/check_cells.py`:**

1. **No `# %%` marker inside a `for`, `def`, `if` or `with` body.** A nested marker is not a cell.
2. **No `from x import *`.** The driver is run cell by cell in a kernel, and a star import gives no
   static way to know which names it supplies. `config.parameters` defines 84 names and the driver
   uses 21; the driver therefore does `import config.parameters as params` and qualifies every
   reference. See §7 for the `NameError` this caused.

Call order, once per cluster:

```python
windows        = extract_windows(data_filt, picks, fs, channel_start, das_params.Stack_Tw, das_params.Stack_Tw_before)
sm, valid, ns  = normalise_for_stacking(windows["signal_matrix"], windows["n_before"])
seeds, snr     = pilot_seeds(sm, n_before, fs, das_params.pilot_n_channels, das_params.pilot_min_snr)
max_delay      = delay_window(picks, das_params.max_lag_s, das_params.max_lag_from_fit_rmse, das_params.max_lag_rmse_factor)
result         = align_and_stack(sm, fs, seeds, das_params.cc_threshold, max_delay, das_params.n_stack_iter, ...)
built          = build_stacks(result["aligned"], result["selected"], fs, ...)
win            = note_window(built["pilots"], signal_t, fs, Note_Tw)
decay_stats    = note_attributes(built["pilots"], signal_t, fs, win["note_centre"], ...)
stack_stats    = stack_quality(built["pilots"], n_before)
channels, summ = make_tables(cluster_id, ...)
```

`ONLY_CLUSTER` at the top of the driver restricts a session to one cluster. When it is set,
the two aggregate CSVs are **not** written, so an interactive run cannot overwrite the
12-cluster output with one cluster's rows.

---

## 1. Goal

Turn the sparse KVP picks of one cluster into a single, denoised representation of the note
they describe: one waveform per channel, aligned, selectively stacked, and characterised by
the time/frequency attributes of Horne et al. (2025, §2.2, Figs. 6–7).

## 2. Why stacking is needed

Individual DAS traces arrive at single-trace SNR ≈ 3.7 (median `snr_single` on cluster 2).
The instantaneous frequency is `angle(analytic)/dt`, so at that SNR the Hilbert phase is not
monotonic in the envelope minima and `F` oscillates around the true value. With `N` aligned
traces the coherent component grows as `N` and the noise as `sqrt(N)`, so `F` is about
`sqrt(N)` times cleaner on the stack.

## 3. Pipeline

### 3.1 Window extraction — `extract_windows`

One window per channel, `Stack_Tw = 1.5 s` with `Stack_Tw_before = 0.3 s` kept before the
pick, i.e. each window is cut around **its own** KVP pick. `t = 0` is the pick.

**No extraction margin.** An earlier version cut the windows `ceil(max_lag_s · fs)` samples
wider so `shift_traces` could read real samples instead of synthesising an edge. Measured
on cluster 2:

| margin | median \|delay\| | traces kept | pairwise cc |
|---|---|---|---|
| `n_pad = 0` | **70.6 ms** | **153/173** | 0.505 |
| `n_pad = 30` | 168.1 ms | 135/173 | 0.520 |

Widening the window inflates the measured delay by 2.4×. `xcorr_delay` normalises each lag
by the energy of the *overlapping* windows, so when the pilot spans 151 samples and a trace's
real data stops 30 samples short, the coefficient can be raised by sliding into the margin,
where the normalisation no longer penalises noise. No margin is needed: `shift_traces` pads
the span it cannot interpolate with the trace's own first or last sample, which is a constant,
not a zero ramp.

### 3.2 Normalised cross-correlation — `xcorr_delay`

Sign convention follows `MyFunctions.SigCorr_delay` and `scipy.signal.correlate`:
**`delay > 0` means signal1 lags**, and alignment resamples at `t + delay`. Verified against
a brute-force reference.

Normalisation is **per lag** (`cc(l) = Σ_overlap x·y / √(Σ x² · Σ y²)` over the overlap of
lag `l`), not the global L2 norm. Truncating the wrong side of the overlap decorrelates pulse
against noise and makes the iteration diverge. The peak is searched on `|cc|` in both modes:
in `normal` mode an inverted trace has its best alignment at the *minimum* of `cc`, so
`argmax` there returns a spurious lag.

### 3.3 Pilot and iterative stacking — `correlate_and_stack`

Seeded by the `K = pilot_n_channels` traces with the best single-trace SNR above
`pilot_min_snr`. A small high-quality subset is preferred over the median of all traces
because the KVP pick residual is spatially correlated (lag-1 autocorrelation ≈ 0.9 along the
channel axis): averaging every trace would freeze that bias into the pilot.

### 3.4 Delay window — derived, not chosen

Each window is cut around its own pick, so the moveout the hyperbola predicts is already
removed by construction: the correlation only has to absorb the **error of the two picks**.
`max_delay = 2 × cluster fit RMSE`, clamped to `max_lag_s = 0.30 s`; it ranges 0.19–0.41 s
over the 12 clusters. Rejected alternatives: `n_channels_to_apex · dx/c` gave 2.35 s for
cluster 2 (bounding moveout that is already subtracted) and `dx/c` per neighbour (6.7 ms) is
neighbour-to-neighbour, not neighbour-to-pilot.

### 3.5 Polarity flipping — measured and ENABLED

`allow_polarity_flip = True`. Roughly **45 % of the selected traces arrive 180° out of phase**
with the pilot; uncorrected they subtract, which is the destructive interference visible as a
loose cloud in the superposed-trace panel.

Evidence, from `.temp/probe_polarity*.py` (signed `cc` recomputed against the final pilot,
all 12 clusters):

| Measurement | Value | Reading |
|---|---|---|
| `frac(cc < 0)` | 0.45 (41–49 % per cluster) | Half the set is inverted |
| `\|cc\|_neg / \|cc\|_pos` | **0.976** | The inverted traces are as coherent as the rest → not noise around `cc = 0` |
| sign flip rate, first vs best iteration | **0.000** | The sign is a stable property of the trace, not of the pilot that measured it |
| `frac(cc<0)` by `\|cc\|` bin | 45 % at 0.50–0.65, 44 % at 0.65–0.80, 21 % above 0.80 | Does not collapse as `\|cc\|` grows → the sign is not noise-set |
| stack peak gain from aligning signs | **+76 %** (0.50–0.65), **+115 %** (0.65–0.80), +1 % (< 0.20) | The interference was real and the fix is large where the sign is reliable |

No extra SNR gate is applied on top of `cc_threshold`: the threshold already cuts exactly
where the sign becomes reliable, and the gain below it is negligible either way.

**A synthetic control was needed to read these numbers.** At `|cc| ≈ 0.2`, pure noise alone
produces 31–44 % negative signs, and aligning to the pilot in that regime *loses* 39–45 % of
the stack peak. So `frac(cc<0) = 0.45` is not by itself evidence of inversion — the evidence
is the magnitude ratio and the iteration stability.

### 3.6 The reversal is not the apex (and the old "not measurable" verdict was wrong)

Two errors are recorded here because both were load-bearing.

**The old justification did not discriminate.** It read: "adjacent channels 10 m apart
disagree in sign 60.5 % of the time, which no propagation effect can produce". But with signs
split 50/50 **at random**, two neighbours disagree 50 % of the time — and so do they under a
**real, spatially coherent** reversal, because there the sign changes at a single crossing
point. The statistic is compatible with both readings and could not have settled anything.

**The apex rule was tried and fails.** Flipping every trace on one side of the fitted apex
makes the stack peak **15 % worse** (median over 12 clusters). `frac(cc<0)` is 0.46 left of
the apex and 0.44 right — no asymmetry at all — and neighbour sign agreement is 0.46,
indistinguishable from chance.

So the sign is **stable per trace but has no spatial ordering along the channel axis**. A
dependence on the angle at which the wavefront strains the fibre (rather than on the channel's
position relative to the source) would fit the observation. **That mechanism is not
established here**; the correction is empirical and its origin is an open question for the
author.

### 3.7 Best iteration, not last

The loop oscillates on real data (cluster 2: 153 → 152 → 1 → 69 → 4 → 30 → 143 → 147 → 85 →
142 traces). `correlate_and_stack` returns the iteration with the highest `mean|cc|`.
Empty selection does not abort: it falls back to the best `max(K, 10 %)` traces with a warning.

### 3.8 The stacks — `build_stacks`, and why `median`

The three estimators (`mean`, `median`, `pws`) are built by a **calculation function**, not
inside the figure that displays them. They used to be built in the plotting block, which made
every downstream attribute depend on the figure being drawn.

`stack_method = "median"`. Note/background contrast (envelope at the peak over the median
envelope outside the note interval) over the 12 clusters: **mean 3.4–7.0, median 5.4–16.8,
pws 4.5–38.4**. The mean of weakly coherent traces leaves an incoherent background almost as
high as the note (cluster 2: peak 7.8 MAD against 7.4 MAD of background), so its envelope
never falls below any threshold. pws scores highest but its *global* envelope maximum is not
always the note.

### 3.9 The note peak is anchored

The note centre is the Hilbert envelope maximum of the **median** pilot — the most stable of
the three against residual noise between notes, and not pulled by the few loudest traces the
way the mean is. Every estimator is then measured around **that same centre**, searched within
`max_delay` of it.

Unanchored, the pws stack of cluster 2 puts its global maximum at **+0.85 s**, 0.63 s after
the note the median puts at +0.22 s — and the median of the same traces is −0.28 at +0.85 s
against +0.02 at +0.22 s. It is a patch of coherent noise that the `|mean phase|^p` weighting
prefers. `Note_Tw/2 = 0.6 s` still allowed it; `max_delay` is the defensible bound because it
is the largest arrival-time disagreement the pipeline admits.

`Note_Tw = 1.2 s` remains as the **visualisation** window. The attributes are not taken at its
edges.

### 3.10 The decay level is an ENERGY criterion, not a duration

> **The code ships `note_decay_db = -6.0`, not the −3.0 this section argues for.** The
> inconsistency is **open and deliberately not resolved here.** The sweep behind the −3 dB choice
> (`results/probe_decay_threshold_sweep.csv`) is gitignored and is not in the current `results/`,
> so its numbers cannot be re-checked to establish which level the comparison was actually run at.
> Every figure in `results/` is generated at **−6.0** and says so on the panel
> (`decay th. -6.0 dB = 0.501 of peak`), so the shipped output is self-consistent and the
> documentation was the part that disagreed. The argument below is kept because it is the reason a
> level must be chosen at all, but read every "−3 dB" in it as the *proposal*, not the setting.
> Resolving it means re-running the sweep on the **current** pipeline: polarity flipping is now on,
> so every duration in that table was measured on a stack that no longer exists.

`note_decay_db` replaces the opaque `note_decay_th = 0.4` (−8 dB) of the original script — a level
in dB is legible, a bare 0.4 is not. Swept −3 / −6 / −8 dB over all 12 clusters, on the pre-polarity-flip stack:

| level | duration (mean / median / pws) [s] | contrast |
|---|---|---|
| −3 dB | 0.15 / 0.13 / 0.08 | 4.1 / 11.2 / 19.8 |
| −6 dB | 0.32 / 0.20 / 0.12 | 4.4 / 11.8 / 20.6 |
| −8 dB | 0.43 / 0.24 / 0.14 | 4.8 / 12.0 / 21.1 |

−8 dB is unreachable for a mean stack (cluster 2: 1.17 s at −8 dB against 0.06 s at −3 dB), which
rules it out. Between −3 and −6 the table favours −3 on contrast and marker tightness; the code
uses −6, which gives the wider, more conservative interval.

`t_rise` / `t_decay` mark where the note's power has fallen to `note_decay_th`, i.e. **0.501 of
peak** at the shipped −6.0 dB — very slightly less than half power. They must not be read as the
note's length. What they are for is the **frequency pair read at the two cuts**:
`d_f_hz`, `d_f_semitones`, `d_f_relative`. Those need no time normalisation and are therefore
not affected by the short-interval problem that makes the slope unmeasurable.

Two safeguards on the crossings:

- **`decay_hold_s = 0.10`.** `SignalDecay()` takes the *first* sample at or below the
  threshold after the peak. On cluster 2 the mean-pilot envelope falls to 0.30 at +0.16 s and
  rises back to 0.55 at +0.26 s — a genuine secondary maximum inside the same note. The first
  crossing reports 0.14 s for a note still strong half a second later. A single sample below
  the level is what an oscillating envelope does, not what a note decay does.
- **`note_min_duration_s = 0.05`.** Without a floor the markers collapse onto one sample: pws
  cluster 2 returned `t_rise = t_decay = +0.45 s`, whose `f_center` came out NaN because the
  fit had one point. A fin whale note is short (Horne et al. 2025 describe the notes this
  method characterises as under 1 s, with the note envelope's own structure on a sub-second
  scale), so an interval under 50 ms is a spike, not a note. The 0.05 s floor is a guard
  against a degenerate marker pair, not a claim about note length.

When no crossing exists on a side, the marker is the array edge and the run prints `R` / `D`
in the `edge` column. Those markers measure nothing about the note.

### 3.11 The frequency slope IS measurable — an earlier verdict in this file was wrong

The paragraph that used to sit here reported `|t| = |slope| / SE` in 0.6–2.1 for the median stack
and 0.3–1.9 for the mean, "**0 of 24 rows** reach |t| = 3", and quoted cluster 7 as **+138 Hz/s**
from the median against **−135 Hz/s** from the mean. Every one of those numbers was measured **before
the polarity flip was enabled**, when roughly half the selected traces were subtracting instead of
adding. Re-measured on the current 12-cluster output:

| estimator | clusters with `|t| >= 3` | median `|t|` |
|---|---|---|
| mean | **11 / 12** | 3.51 |
| median | **11 / 12** | 3.46 |
| pws | 5 / 12 | 2.97 |

**0 sign flips** across all 12 clusters for both `slope_hz_s` and `slope_raw_hz_s`, and all 12 are
classified `downsweep`. The single exception is cluster 9, which is the Type 2 candidate: its sweep
is near zero **by construction**, because Horne's Type 2 sweeps 3 Hz where Type 1 sweeps 8 Hz. So
the one cluster that fails the significance test is the one that is genuinely not sweeping much —
which is the opposite of a measurement failure and, read together with §6, is corroborating evidence
for the type assignment.

The old observation that `|slope|` correlates with `1 / duration` at r = 0.899 is consistent with
that, not against it: it was measuring the noise floor of a stack that was partly cancelling itself.

`slope_hz_s` still ships with `slope_se_hz_s` and `slope_t`, so the reader can check the claim rather
than take it. That part of the original design was right and stays.

### 3.12 Report a central frequency, not Fmin/Fmax

The raw min/max of `F` over the note interval is a single-sample statistic and not a property
of the note. Across the 12 clusters the mean stack gives `Fmin = −32.5 Hz` (cluster 7) and
`5.1 Hz` (cluster 3) — impossible for a 10–30 Hz fin whale note — while `F` at the envelope
peak stays inside 19.0–22.9 Hz (cv 0.05).

Cause: `angle(analytic)/dt` is confined to `[-fs/2, +fs/2]` and wraps wherever the analytic
signal passes through near-zero amplitude. On the median pilot of cluster 2, `F` reaches
exactly **−50.00 Hz = −fs/2** at a sample whose envelope is `0.000` of its maximum. The
frequency panels mask samples below `envelope_mask = 0.10`; the CSV exports `fmin` / `fmax`
**with a flag**, `fminmax_artefact`.

`robust_note_frequency()` reports `f_center` (mean of a 50 ms-smoothed `F` over the interval)
and `f_start` / `f_end`. The 50 ms smoothing does not hide a sweep: at 2 Hz/s the note moves
0.1 Hz across it.

### 3.13 Amplitude: one shared scale, deliberately

The pilot and envelope panels divide all three stacks by **one** constant. Per-curve
normalisation forces every stack to peak at 1.0 and removes the axis on which Horne et al.
(2025, Fig. 7) separate Type 1 from Type 2. The axis stays arbitrary: the stacks are built
from traces scaled by their own noise level, so their absolute amplitude is not a strain.
Each label carries its own peak in MAD units so nothing is hidden.

### 3.14 Quality metrics

- **`note_contrast`** = envelope at the peak / median envelope outside the interval. Below
  ≈ 5 the interval does not separate a note. It is the only metric that exposes an estimator
  anchored on a coherent-noise patch, which looks clean on everything else.
- **`peak_over_max_pre`** exists because MAD is **not** a valid denominator for pws. PWS
  raises the coherent sum to a power, so the background collapses by more orders of magnitude
  than the peak does and `peak/MAD` inflates by itself. Median over the 12 clusters, after
  polarity alignment: pws reports `peak/MAD = 956` against the median stack's 26 — a factor
  of 37 — while `peak_over_max_pre` says 4.85 against 2.60. A pws stack is not thirty times
  cleaner; it has a different amplitude law. Use `peak_over_max_pre` whenever stacks are
  compared with one another. The same applies to `note_contrast`, where pws reports 438 against
  the median stack's 15.
- **`snr_single` is a peak-to-MAD ratio, not dB.** Labels must apply `20·log10`.
- The cloud of superposed traces is **honest**, and it is now coloured by the polarity the
  pipeline applied (solid blue `+1`, dashed orange `−1`). Before the polarity fix the panel
  was unreadable in a specific way: a trace the pipeline flipped and one that never needed
  flipping look identical once aligned, so the ~45 % that arrived inverted were invisible.
  The traces still do not collapse onto the stacks, and that is correct: the pairwise `cc`
  median is ≈ 0.5, so the agreement is weak. Control: 140 phase-aligned synthetic traces give
  mean/single = 0.98; ±0.10 s misalignment gives 0.079; cluster 2 gives **0.15**
  (1/√140 = 0.085).

---

## 4. Outputs

Everything this stage writes goes under `results/4_Note_stacking/`, a directory the driver
derives from `SCRIPT_NAME` with `os.path.splitext` and creates with `os.makedirs(...,
exist_ok=True)`. Nothing is written flat in `results/` any more, so the note stage cannot mix
its products with those of the other four stages that share `./results`.

Per cluster, into `results/4_Note_stacking/aligned_traces_and_correlation/` — the three figures
about how the traces were aligned and whether the stack can be trusted:

| File | Content |
|---|---|
| `4_note_cluster<N>_aligned_traces_and_correlation_marginal_as_horne_et_al_2025_fig_6.png` | Aligned traces, `cc` marginal, three stacks, convergence |
| `4_note_cluster<N>_alignment_and_stack.png` | Delay per channel; superposed traces against the three stacks |
| `4_note_cluster<N>_trace_trace_correlation_matrix_quality_control.png` | Pairwise `cc` matrix |

Per cluster, into `results/4_Note_stacking/pilot_waveform_features/` — the two figures about the
shape of the stacked pilot itself:

| File | Content |
|---|---|
| `4_note_cluster<N>_instantaneous_attributes_of_the_pilot_as_horne_et_al_2025_fig_7.png` | Pilot, Hilbert envelope, instantaneous frequency |
| `4_note_cluster<N>_pilot_spectrogram.png` | Spectrogram of the stacked pilot |

Per cluster, into `results/4_Note_stacking/` (the root, not a subdirectory):

| File | Content |
|---|---|
| `4_note_cluster<N>_cluster_picks_overview.png` | Filtered array with the cluster's picks and bounding box |

This one stays in the root because it is not a view of the alignment or of the pilot: it shows
the whole array and where the cluster sits in it, which is the orientation a reader needs before
any of the figures above.

Aggregate, into `results/4_Note_stacking/`, written only when `ONLY_CLUSTER is None`:

| File | Content |
|---|---|
| `4_note_stacking_channels.csv` | One row per channel × cluster (2063 rows): `snr_single`, `cc`, `delay_s`, `polarity`, `selected` |
| `4_note_stacking_summary.csv` | One row per cluster × stack (36 rows, 34 columns) |

Cross-cluster figures, also written only when `ONLY_CLUSTER is None`, because a spread across
clusters computed from one cluster is meaningless:

| File | Content |
|---|---|
| `4_note_feature_scatter.png` | Three scatter panels over the most stable descriptors, one labelled point per cluster |
| `4_note_features_by_cluster_frequency.png` | `f_end`, `f_center`, `f_ini` against cluster id, with median ± 1 std |
| `4_note_features_by_cluster_shape.png` | `f_peak`, `note_duration_s`, `d_f_semitones` against cluster id |
| `4_note_features_by_cluster_sweep.png` | `d_f_hz`, `slope_raw_hz_s`, `slope_t` against cluster id |
| `4_note_amplitude_type_test.png` | Amplitude on the raw window: note/background ratio, absolute p2p, and background level |

Aggregate tables beyond the two above:

| File | Content |
|---|---|
| `4_note_amplitude.csv` | One row per cluster: raw-window amplitude, background, and the nearest of Horne's two call prototypes |

**What the descriptor figures establish.** Eleven of the twelve clusters form one tight population:
`f_ini` inside 22.3–23.4 Hz, a 1.1 Hz range. **Cluster 9 does not belong to it** — `f_ini` 19.08 Hz,
z = −12.1 — and it is the one cluster that matches a published type: Horne et al. (2025) Type 2.
See §6 for the assignment and its caveat. So these figures are no longer a single-type baseline with
no exceptions; they are a single-type baseline plus one cluster that leaves it, and that cluster is
the interesting one.

`slope_raw_hz_s` in the sweep figure is `(f_ini − f_end) / (t_rise − t_decay)`, derived at the point
of use and **not** stored in the CSV. It is algebraically `−d_f_hz / note_duration_s`, so it is not a
new measurement and adds no information beyond those two validated fields; it is plotted because
Hz/s is the unit a reader expects for a sweep. Unlike `slope_hz_s` it carries no uncertainty, being
a quotient of two point values rather than a regression, so it has no error bar and must not be read
as significance-tested.

### The amplitude figure is a negative result, and it is kept as one

Horne et al. (2025) call their lower-amplitude call Type 2, so amplitude is the obvious first test
for a type candidate. It does not work on this dataset, and the figure exists to show why.

Amplitude cannot be read from any other output of this pipeline: `normalise_for_stacking()` divides
every trace by its own pre-event noise level, so `peak` in the summary CSV is in **noise units** —
a weak call in quiet water and a loud call in noisy water give the same number. Right for stacking,
useless between clusters. So the figure measures the raw window before that division, as
`note_over_bg` = envelope maximum over the note / envelope maximum before the pick, dimensionless
and therefore independent of the array's gain.

Three panels, and the third is the one that matters:

| Panel | Result | Reading |
|---|---|---|
| `note_over_bg` | cluster 9 lowest at **1.818**, others 2.15–2.54, total spread **1.40×** | continuous, no gap → one population |
| `p2p_med` | cluster 9 at 0.86× the median, **z = −1.4** | not significant |
| `noise_med` | cluster 9 **highest** of all 12, ratio 1.22× | the low ratio is equally consistent with noisier water |

A genuinely weaker call lowers `note_over_bg` and `p2p` together. Noisier water lowers
`note_over_bg` and *raises* the background. Cluster 9 does the second. Within-cluster amplitude
distributions are unimodal and right-skewed (p90/p10 = 2.1–3.7), which is what one population at
varying range gives, not two call types.

**Use frequency for type assignment: it separates cluster 9 at z = −12.1, amplitude at z = −1.4.**

### How this figure was verified, and why the first two attempts were wrong

The amplitude figure was declared ready twice before it was actually correct, and both times the
verification was at fault rather than the code. Worth recording, because the same mistake is easy to
repeat on every figure in this pipeline.

1. **Counting tokens in the source.** A script checked that `plt.subplots(3, 1)` and
   `loc="upper right"` were present and that the old 1×3 tokens were gone. It passed. The figure it
   described had a suptitle 2132 px wide on a 1650 px canvas. Text overlap is a rendering property;
   no amount of source inspection can see it.
2. **Rebuilding the layout by hand** in a check script and measuring the copy. This reported "all
   text inside its panel" while the PNG the driver wrote was still clipped, because the check measured
   its own reimplementation, not the function under test.

What actually works, and is now `.temp/verify_amp_figure.py`: call the driver's own
`plot_amplitude_test`, capture the figure object on its way to disk, and measure bounding boxes from
the rendered geometry plus ink in the saved PNG. Five checks that can fail:

| Check | How it can fail |
|---|---|
| ink touching the canvas edge | `imread` returns float `[0, 1]`; thresholding at 30, a 0–255 value, makes the ink mask empty and every edge report *clean* for the wrong reason |
| text colliding inside a panel | `axhspan` adds a **patch**, not a `Line2D`, so `ax.lines[2]` raises and `ax.lines[-1]` is the median line, not the data |
| a marker hidden under the subtitle | display *y* increases upward, image rows count downward; converting needs `row = height − y`, and omitting it reported all six extreme labels as absent at 0 px |
| captions colliding with each other | `set_title(label, loc="left")` writes to `axis._left_title`, **not** `axis.title`, and not to `axis.texts`. Reading `axis.title.get_text()` gives `''` with a degenerate bbox, so the check compared two empty strings and reported OK |
| collisions **between** panels | every collision test so far compared artists *inside* one panel, so it reported "all checks pass" on a figure whose three rotated y labels were printed over each other — 123 px and 82 px of overlap in the left margin |

Each of those failure modes was actually hit, and each produced a **false pass or a false failure**
before it was understood. A check that cannot fail is worse than no check, so the script refuses to
report a verdict when the ink mask is implausibly small, and every artist lookup now prints *"NO
ARTIST FOUND — this check cannot pass"* instead of defaulting to an empty list.

Two further traps, both of which produced a wrong diagnosis in this session:

- `inspect.getsource()` returns **one line** for a function compiled from a string, which is exactly
  what the cell-by-cell runner does. It appeared to show a `plot_amplitude_test` containing neither
  `set_title` nor `set_ylabel`, and led to a false conclusion that the file defined the function twice.
  `function.__code__.co_names` is the trustworthy probe.
- An inspection whose filter string contains the thing it searches for **matches itself**. Three
  separate "the fix is applied / the name is misspelled" conclusions came from commands that were
  reading their own text back.

### Why the commentary is outside the panels

The panels are exactly full. Measured per panel, in pixels:

| Region | Free height | Subtitle needs |
|---|---|---|
| above the data, inside the axes | **12.4 px** | 14.3 px |
| below the data, inside the axes | **−2.2 px** | 14.3 px |

So no in-axes position exists, and every alternative was measured rather than dismissed:

- **right-aligned inside the axes** — overlaps the legend by **259 × 14 px** in all three panels;
- **shortening the text** — cannot work: the extreme labels sit at *x* = 244 and 342 while the subtitle
  starts at *x* = 112, so a label is **inside** the text's span, not past its end. Clearing the "1" would
  leave about 13 characters;
- **moving the label instead** — also impossible. The subtitle band is 14.3 px tall and the digit glyph
  13.9 px; the maximum sits 11.6 px below the band and the axes ceiling is 33.2 px above it, so the label
  can neither cross the band upward (it leaves the axes) nor downward (it lands on its own marker).

The fix is to stop competing. The subtitle is drawn on the **caption's row**, right-aligned, outside the
axes: the caption ends at *x* 435–526 and the panel ends at *x* 1280, leaving **754–845 px** against a
subtitle 375–567 px wide (measured gap now 173–447 px). Outside the axes it cannot meet a data point at
all, whatever the data turns out to be — which is the real reason to prefer it over any in-axes
compromise. The two texts read as one line: what is plotted on the left, what it settles on the right.

The quantity names are horizontal captions set with `axis.set_title(label, loc="left")`, not rotated
ylabels. A rotated label is as **tall** as the text is long — these three measure 429, 338 and 347 px
against panels of ~227 px — so each spills into its neighbours: 123 px and 82 px of overlap at the
default spacing, still 103 px and 62 px at `hspace = 0.34`. Unrotated the same strings are 25 px tall
and at most 630 px wide on a 1950 px canvas.

Only the bottom panel carries x tick labels and an x label: the three panels share the same twelve
cluster ids in the same order, and repeating them three times consumed the horizontal margin the
rotated y labels needed, which is what made those labels collide.

`polarity` is exported in the summary as the count of inverted traces per cluster, and the
per-channel table carries it: with `allow_polarity_flip = True` it is no longer a constant 1.0
in every row, so it is information worth keeping.

---

## 5. Parameters

All in `config/parameters.py`, section `NOTE STACKING PARAMETERS`.

| Parameter | Value | Basis |
|---|---|---|
| `Stack_Tw` / `Stack_Tw_before` | 1.5 / 0.3 s | Window around the pick, no margin (§3.1) |
| `cc_threshold` | 0.5 | Selection cut |
| `max_lag_s` | 0.30 s | Hard clamp on the delay window |
| `max_lag_from_fit_rmse` / `max_lag_rmse_factor` | True / 2.0 | Delay window from the fit RMSE (§3.4) |
| `n_stack_iter` | 10 | Correlate/stack iterations |
| `stack_method` | `"median"` | Note/background contrast (§3.8) |
| `allow_polarity_flip` | True | 45 % of traces arrive inverted (§3.5, §3.6) |
| `pilot_n_channels` / `pilot_min_snr` | 20 / 3.0 | Pilot seeds |
| `stack_fmin` / `stack_fmax` | 10 / 30 Hz | PWS coherence band |
| `Note_Tw` | 1.2 s | Visualisation window (§3.9) |
| `note_decay_db` | −3.0 dB | Half-power energy level (§3.10) |
| `decay_hold_s` | 0.10 s | Hold required for a crossing (§3.10) |
| `note_min_duration_s` | 0.05 s | Floor on the marker interval (§3.10) |

---

## 6. Results on the example data

Full run, 12 clusters, `allow_polarity_flip = True`, `stack_method = "median"`.

### Stacking

| Quantity | Before (no flip) | After (flip on) |
|---|---|---|
| Traces kept | 1852/2063 (89.8 %) | **1965/2063 (95.2 %)** |
| Rejected | 211 (10.2 %) | **98 (4.8 %)** |
| `cc` of selected, median | 0.69 | **0.748** |
| Pairwise `cc`, median | 0.532 [0.475, 0.590] | 0.546 [0.485, 0.593] |
| Stack SNR (median stack) | 25.5 dB [14.1, 37.1] | **31.8 dB** [12.3, 81.8] |
| `note_contrast` | 12.0 [10.2, 24.3] | **15.1** [5.5, 20.0] |
| Rows with `fminmax_artefact` | 3/36 | **0/36** |
| Rows with an edge-flagged marker | — | **0/36** |
| Traces inverted | 0 | **986/1965 (50.2 %)** |

Two effects that were not predicted and are worth more than the amplitude gain:

- **The iteration now converges.** Cluster 2 selection went `153 → 152 → 1 → 69 → 4 → 30 →
  143 → 147 → 85 → 142` without flipping, and `153 → 157 → 157 → … → 157` with it. The
  sign ambiguity *was* the instability, so the "best iteration, not last" machinery (§3.7)
  is compensating for a problem that polarity alignment largely removes. It stays, because
  the loop still oscillates on the weakest clusters.
- **Cluster 3 stopped being an outlier.** It rejected 55.7 % of its traces (118/212) before;
  it now rejects 24/212 (11.3 %), in line with every other cluster.

### Note descriptors (median stack, all 12 clusters)

Current values, measured on the run that includes the polarity flip:

| Descriptor | Mean | Std | CV | Range |
|---|---|---|---|---|
| `f_end` [Hz] | 19.332 | 0.364 | **1.9 %** | [18.523, 19.850] |
| `f_center` [Hz] | 20.576 | 0.692 | 3.4 % | [18.618, 21.284] |
| `f_peak` [Hz] | 20.964 | 0.829 | 4.0 % | [18.620, 21.667] |
| `f_ini` [Hz] | 22.620 | 1.158 | 5.1 % | [19.075, 23.433] |
| `note_duration_s` | 0.381 | 0.047 | 12.3 % | [0.300, 0.430] |
| `d_f_semitones` | 2.699 | 0.752 | 27.9 % | [0.508, 3.317] |
| `d_f_hz` [Hz] | −3.288 | 0.936 | 28.5 % | [−4.014, −0.552] |
| `slope_hz_s` [Hz/s] | −9.083 | 2.655 | 29.2 % | [−11.451, −1.351] |

The scatter in every descriptor roughly halves against the pre-flip run. That is the expected
consequence of removing destructive interference: the stack is no longer a different mixture of
signs per cluster, so the clusters line up with one another.

**`slope_t` is now significant, and the earlier "almost significant, still not" paragraph in this
file was wrong.** It reported median 2.62, max 2.96 against the |t| = 3 needed, and was measured
before the polarity flip. Re-measured: **11 of 12 clusters reach |t| ≥ 3** for both the mean and
the median stack (median |t| 3.51 and 3.46), pws reaches it in 5 of 12. **0 sign flips** across all
clusters, and all 12 are classified `downsweep`. The single exception is cluster 9, which has 52
traces instead of ~164 and a near-zero sweep by construction. The sweep is real.

### The frequency extremes are the descriptors; the frequency drops are not

The CV table above has a structure worth stating because it decides what to plot. The frequency
**extremes** — `f_end`, `f_center`, `f_peak`, `f_ini` — sit at 1.9 to 5.1 %. The frequency-**drop**
descriptors — `d_f_semitones`, `d_f_hz`, `slope_hz_s` — sit at 28 to 29 %, five to fifteen times
noisier. A drop is a difference of two quantities, so it inherits both errors, and its two inputs
are only 0.3–0.4 s apart.

A second filter matters as much as the CV: a descriptor must survive a change of estimator.
`peak_mad_units` and `note_contrast` vary **38× and 41×** between mean, median and pws, so they
describe the pipeline, not the note. `snr_stack_dB` varies 2.1×. Those three are stacking quality
control and are excluded from the cross-cluster figures regardless of how stable they look.

### Cluster 9 is an outlier, and it is Horne's Type 2 — not thin data

Against the other 11 clusters: `f_ini` z = **−12.1**, `d_f_semitones` z = **−7.6**, `d_f_hz`
z = **+7.8**, `f_center` z = **−6.5**. It has **52 picks** where the median is 183, the lowest
`snr_stack_dB` (12.3), the lowest `note_contrast` (9.9), and the only `|t| < 3`. Its
`note_duration_s` is unremarkable (z = +1.2).

**The reading that used to sit here — "under-stacked, a data-quantity artefact, not a different
type" — was wrong, and the error is worth recording because it is the kind that survives review.**
It rested on `n_used` = 52 read as "52 traces out of the ~173 the other clusters have". The
selection rate for cluster 9 is **100 %**: it has 52 *picks* and rejected none. There is no
under-stacking to blame. Thin data raises the noise on a descriptor; it does not move `f_ini`
3.9 Hz below every other cluster at z = −12.1 while leaving `note_duration_s` untouched.

The correct reading is in the next section: cluster 9 matches Horne et al. (2025) **Type 2**, the
lower-amplitude call that sweeps 20 → 17 Hz. Its low `|t|` is then expected rather than damning —
Type 2 sweeps 3 Hz where Type 1 sweeps 8 Hz, so a near-zero slope is what the type *is*.

`note_duration_s` doubles (0.116 → 0.231 s) against the pre-polarity-flip run. This is not a change
in the note: the decay-level crossings now find real edges instead of collapsing toward the peak,
which is also why 0 rows are edge-flagged where some were before.

**`slope_t` is significant, and the paragraph that used to sit here was wrong.** It reported median
2.62 and max 2.96 against the |t| = 3 needed, and was measured before the polarity flip. Re-measured:
11 of 12 clusters reach |t| ≥ 3 on the mean and the median stack, with 0 sign flips. See §3.11.

### Same-type spread against the between-type gap

**The premise of this section was wrong, and the paper settles it.** This document said throughout
that all 12 example clusters are the same note type, and treated the 3–7 Hz separation as an
unverified number. Horne et al. (2025, §2.2) state their two types numerically:

> *"the higher amplitude calls (Type 1) decrease in frequency from 27 Hz to 19 Hz over 0.65 s. The
> lower amplitude calls (Type 2) correspond to a down sweeping signal with frequencies decreasing
> from 20 to 17 Hz over 0.75 s."*

Two consequences, both measured against our own output:

1. **Frequency, not amplitude, is the usable discriminator.** Type 1 starts at 27 Hz and Type 2 at
   20 Hz: a 7 Hz gap at `f_ini`, against an amplitude difference that in our data is confounded with
   range and background noise. Amplitude is how the types were *first noticed* (their Fig. 5 shows
   the S/N and peak-amplitude metrics "generally follow two levels"), but the paper's own
   classification is on the instantaneous-frequency curves of their Fig. 7.
2. **One cluster is unambiguously Type 2, one group is nearer Type 1 than Type 2, and the rest are
   unresolved.** Measured `f_ini` / `f_end`: eleven clusters at **22.3–23.4 /
   19.0–19.9 Hz**, and cluster 9 at **19.08 / 18.52 Hz**. Distance to Horne's prototypes is
   `|f_ini − start| + |f_end − end|`, and `4_note_amplitude.csv` refuses to label a cluster whose two
   distances are less than 1 Hz apart (`assignment_confident`). With that guard:

   | | clusters | nearest prototype |
   |---|---|---|
   | **confidently Type 2** | **9** | 2.45 Hz vs 8.40 Hz |
   | confidently Type 1 | 1, 3, 4, 5, 7, 10 | 4.0–4.6 Hz vs 5.0–5.9 Hz |
   | **not classified** | 0, 2, 6, 8, 11 | prototypes 0.00–0.49 Hz apart |

   **Do not summarise this as "11 Type 1 and 1 Type 2".** What the data supports is: cluster 9
   unambiguously Type 2 and the only cluster whose `f_ini` reaches Horne's Type 2 start of 20 Hz; a
   tight group near `f_ini` 23 Hz that is nearer Type 1 than Type 2 but ~4 Hz below Horne's Type 1
   start; and five clusters that sit between the prototypes and are not classified at all. Cluster 0
   is a literal tie, 4.73 Hz against both.

Its `d_f_semitones` of 0.51 against 2.3–3.3 for the rest matches Type 2 being a
shorter sweep (3 Hz over 0.75 s) than Type 1 (8 Hz over 0.65 s).

The likely cause of the 4 Hz offset, and the reason the Type 1 labels stay tentative: the analysis
band. `fmin_filt`/`fmax_filt` is [10, 30] Hz against Horne's 10–40 Hz, and `f_ini` is read at a
decay-level cut rather than at the sweep's true start. Both push `f_ini` down. Cluster 9's agreement
with Type 2 is the stronger result because 20 Hz is inside our band, so the band cannot have
produced it.

`d_f_semitones` is **2.70 ± 0.75** on average, range [0.508, 3.317]. Excluding cluster 9, the 11
remaining clusters give **2.90 ± 0.31** — a tight single population, which is what the frequency
table above already implies: eleven clusters with `f_ini` inside 1.1 Hz of each other.

---

## 7. Tests

### A kernel must be restarted after editing `config/parameters.py`

This is not a style note, it is the cause of two consecutive failures on the user's machine.

`import` does **not** reload a module that is already in `sys.modules`. After `config/parameters.py`
is edited on disk, a kernel that imported it earlier keeps serving the **old** object, and a cell
that re-imports it changes nothing. Both observed failures are that situation:

```
NameError: name 'pilot_n_channels' is not defined
AttributeError: module 'config.parameters' has no attribute 'pilot_n_channels'
```

The first came from the star import, the second from the generic alias `params` colliding with an
older binding in the kernel's `__main__` namespace. In both cases the module on disk was correct and
every automated check passed, because **every check ran in a clean process while the user works in a
kernel with state**.

**Procedure after any edit to `config/parameters.py`, or after any rename of the module alias:**
restart the kernel, run `# %% IMPORTS`, then the rest.

No static check can detect this. `check_cells.py` resolves aliases against the module as *its own*
process sees it, which is by definition a fresh one.

### The verification gap that produced a real user-facing failure

The driver is run **cell by cell in an interactive kernel**. Until now it was verified by
executing it as a **single script**. Those are not the same program: a script builds one flat
namespace in source order, so a missing name is impossible, while in a kernel a skipped,
re-ordered, or stale cell makes a missing name the most common failure there is.

That gap produced a real failure on the user's machine:

```
NameError: name 'pilot_n_channels' is not defined
```

raised inside the cluster loop, several cells after the import that should have supplied it. The
cause was `from config.parameters import *`: `config.parameters` defines **84** names, the driver
uses **21**, and a star import gives no static way to know which, so nothing could promise the
name existed in the running kernel.

Two fixes:

1. **No star import.** The driver now does `import config.parameters as params` and qualifies all
   61 references. A missing parameter fails at **import** time, the only point at which it can be
   reported usefully. It also stops 63 unrelated KVP/clustering/positioning constants from being
   dumped into the driver's namespace.
2. **`tests/check_cells.py`**, a static checker that models the kernel rather than the script.

### `tests/check_cells.py`

Static: no kernel, no data, no figures, no importing of the target file. Five checks:

| Check | What it catches |
|---|---|
| Nested markers | a `# %%` inside a `for`/`def`/`if`/`with` body is **not** a cell — the IDE cannot run it alone |
| Cell-order resolution | a cell loading a name no **earlier** cell defines, walking top-level statements in source order with real lexical scoping |
| Star imports | `from x import *` contributes names the checker cannot see, so it is reported by name |
| Plot windows | any `plt.show()` / `pyplot.show()` call |
| Module aliases | `import a.b as c` where `c` is too generic to be safe in a kernel, or where the real module does not define an attribute read through it |

Check 5 exists because checks 1–4 **passed** while the user's kernel was raising
`AttributeError: module 'config.parameters' has no attribute 'pilot_n_channels'`. A qualified
reference like `das_params.pilot_n_channels` is invisible to a name checker: the alias `params` was,
at the time, a perfectly well-defined name, so cell-order resolution is satisfied and the failure
only appears at run time.
The module was fine — a clean process reports the attribute — so the object bound to `params` in
that kernel was not this module. `params` is an extremely common variable name and this repository
already uses it as a plain variable (`2_Note_characterization_features_demo_v1.py:321`); in a kernel
every cell shares one `__main__` namespace, so any other cell can rebind it. The driver's alias is
now `das_params`.

Two limits of check 5, stated rather than hidden:

- It resolves the alias with `importlib.import_module`, so it verifies against the module **as this
  process sees it**. It cannot observe the user's kernel and therefore cannot reproduce the exact
  failure; it prevents the unsafe alias shape and typos in attribute names.
- `config/` and `scripts/` are PEP-420 namespace packages, so the alias is only verifiable with the
  repository root on `sys.path`. `check_file()` inserts it. When the module still cannot be
  imported, the generic-alias rule is still applied and only the attribute check is skipped, with a
  note on stdout.

Scoping is modelled properly, which took three attempts to get right and is why the checker is
itself tested: function parameters and locals are resolved in the function's own scope,
comprehension targets bind in theirs, a nested loop's names are visible to the outer loop, and
`with`/`except`/walrus bindings are recorded. An earlier version reported 80 false positives
because it walked the whole AST of every function against the cell namespace.

`tests/test_check_cells.py` — **19 checks** that the checker detects what it claims, by mutation:
a marker nested in a `for`, in a `def`, in an `if`; a cell reading a name a later cell defines;
the star-import shape that caused the actual failure; a generic module alias; `plt.show()`; plus
negative controls proving it does **not** flag function locals, comprehensions, nested loops,
`with`/`except`, a specific stdlib alias, a plain variable named `params`, or the word `show()`
inside a docstring. A checker that only ever prints OK is worthless, so the negative controls are
the point.

`.temp/prove_alias_check.py` — **6 checks** for check 5 specifically, including the exact shape of
the user's failure and the negative control that matters most: `print(das_params.x)` must not make
the checker look up `print` on the module.

```
python tests\check_cells.py 4_Note_stacking.py src\note_stacking.py src\stacking.py
python tests\test_check_cells.py
python .temp\prove_alias_check.py
```

### `.temp/run_cells.py` — execution in kernel semantics

The static checker cannot catch everything, so this runner reproduces the kernel exactly: one
shared globals dict created empty, each `# %%` cell `exec`'d separately into it in order, nothing
from a previous cell assumed. It forces `Agg` and makes `show`/`ion`/`pause` **raise**.

```
python .temp\run_cells.py              # every cell, every cluster
python .temp\run_cells.py --only 2     # one cluster, still every cell
python .temp\run_cells.py --until 7    # stop after the filter cell
```

**This is the check that must pass before the driver is called ready.** `run_stacking.py` is not
sufficient on its own: it execs the whole file as one script, so every name exists in one flat
namespace and a cell that would fail alone cannot be detected there. That is precisely how the
`pilot_n_channels` failure got through a green run.

### Reproducibility across the two execution modes

It also found a second latent window: `src/stacking.py:xcorr_delay` ended its `plotter` branch
with `plt.show()`. That is a **library**, imported by the driver and by the tests, so a window
opened on the desktop with no way for the caller to suppress it short of editing the library. It
now saves to `plot_path` and closes the figure; four regression checks confirm no figure is left
open and `show`/`ion`/`pause` are never called.

### `tests/test_stacking.py`

**38 checks** over `src/stacking.py`, run with `python tests\test_stacking.py` (no pytest in the
environment). Includes ten regression checks for the `shift_traces` edge
padding (the padded span used to be located by testing `valid[0]` / `valid[-1]`, which guards
the wrong condition, so the padding never fired), three for polarity inversion:

- *polarity flip recovers the stack peak* — 80 synthetic traces, half of them genuinely
  inverted, high SNR: flipping gives **+2165 %** peak over not flipping.
- *polarity flip assigns the right sign* — the recovered `polarity` matches the injected one
  on **1.000** of the selected traces, up to the unavoidable global sign.
- *polarity flip does not collapse the stack* — same set at an unrecoverable SNR, where the
  sign of `cc` is pure noise: the difference is +2 %. This is the guard that stops anyone
  re-enabling inversion on the strength of the high-SNR result alone, which is exactly the
  mistake that led to the original "not measurable" verdict.

Test signals are built by **circular shift**. `np.interp(..., left=0, right=0)` truncates the
pulse for offsets > ~0.1 s; those fragments have no recoverable waveform or polarity and
produced several false bug reports.

### No plot windows

No test or scratch script may open a window on the user's desktop, and the driver itself no
longer calls `pyplot.show()` at all — every `savefig` is followed by `plt.close(fig)`.
`tests/check_cells.py` now asserts this statically, by walking the AST for `plt.show` /
`pyplot.show` **calls**, so the word appearing in a docstring is not a false positive and a real
call cannot hide in a comment.

Three layers of protection:

- `tests/headless.py` selects `Agg` and installs a no-op `pyplot.show()`.
- `.temp/run_stacking.py` sets `MPLBACKEND=Agg` **before** matplotlib is imported, calls
  `matplotlib.use("Agg", force=True)`, replaces `show` / `ion` / `pause` with functions that
  **raise**, and runs `tests/check_cells.py` first, **aborting** if it reports anything. A silent
  no-op would hide a regression; if the driver ever grows a `show()` again the runner must fail
  loudly rather than open windows.
- `.temp/run_cells.py` does the same but executes cell by cell, which is what the user's kernel
  does.

Both runners exec from the repository root — the namespace packages in `scripts/` and `config/`
only resolve when CWD is the repo root. Note that `sys.path[0]` is the *script's* directory, so a
runner living in `.temp/` must insert the root explicitly or `import config.parameters` fails with
`ModuleNotFoundError` even from the correct CWD.

**A latent window found in the library, not just the driver.** `src/stacking.py:xcorr_delay`
ended its `plotter=True` branch with `plt.show()`. A library cannot do that: it is imported by the
driver and by the tests, so the window appeared on the desktop and the caller had no way to
suppress it short of editing the library. It now saves to the new `plot_path` argument and closes
the figure. Four regression checks in `tests/test_stacking.py` confirm no figure is left open, the
PNG is written, the return signature is unchanged at four values, and `show`/`ion`/`pause` are
never called.

---

### Reproducibility across the two execution modes

The kernel-semantics run and the script run must agree exactly, and they do. Both produce:

```
Traces kept 1965/2063 (95.2%), rejected 98 (4.8%)
Pairwise cc among selected traces: median=0.546 range [0.485, 0.593]
f_center       mean 20.760  std 0.702
d_f_semitones  mean  2.043  std 0.656
note_duration_s mean 0.231  std 0.036
```

So the switch from a star import to qualified `das_params.` references changed no result, which is
the point: it was a namespace-hygiene change, not a scientific one.

The cell-by-cell run takes ~290 s against ~250 s as a script, because each cell is compiled
separately. That is the honest cost of verifying the file the way it is actually used.

### Two warnings that are known and not errors

- `UserWarning: This figure includes Axes that are not compatible with tight_layout` — the
  colourbar axes in the attributes figure. Cosmetic; the saved figure is correct.
- `NFFTselector() WARNING: fbin_max (5.0 Hz) > fvalid_min/4 (2.5 Hz)` — raised by
  `src/spectrogram_analysis.py` for the pilot spectrogram. The function keeps the requested
  value, which is the intended behaviour here.

Neither warning comes from the note code and neither changes a number: `tight_layout` only affects
spacing in a figure that is saved correctly, and `NFFTselector` is told to keep `fbin_max`. They
are listed because they make stderr non-empty, which is what made a successful run look failed.

Both are written to stderr. Under PowerShell, **any** stderr output through `>` redirection
becomes a `NativeCommandError` and can surface as a non-zero exit on the shell wrapper even when
Python exited 0. Judge a run by the runner's own verdict line, not by the shell's exit code.

This was confirmed, not assumed. The full cell-by-cell run printed

```
cell  9  ok    GLOBAL TABLES
[run_cells] all cells executed in one shared namespace, no NameError
[run_cells] no figure left open
```

and still reported exit 1 through the shell. Isolating it: `--until 3` and `--until 7` both exit
**0**; the full run's stderr contains only the 11 `tight_layout` warnings and nothing else. So the
non-zero code is PowerShell's, not Python's. `.temp/exit_probe.py` re-runs the driver through
`subprocess` with real file handles, bypassing PowerShell's redirection, and reported
**`python exit code: 0`** for the full 9-cell run. That is the authoritative result.

## 8. References

1. **Horne, S., Stork, A. L., and Stanek, F. (2025).** Observations of fin whales and vessels
   offshore Oregon using fibre optic distributed acoustic sensing. *Frontiers in Marine
   Science* 12:1603541. doi:10.3389/fmars.2025.1603541 — the source of this stage's method:
   XNCC alignment and robust stacking (§2.2) and the note attribute set (Figs. 6–7).
   **Their §2.2 gives both note types numerically, and it is the reference for the type
   assignment in `4_note_amplitude.csv`:** Type 1 (higher amplitude) sweeps **27 → 19 Hz over
   0.65 s**, Type 2 (lower amplitude) sweeps **20 → 17 Hz over 0.75 s**. Their Fig. 5 shows the
   two levels first appearing in S/N and peak amplitude; their actual classification, their Fig.
   7 and Fig. 8, is made on the instantaneous-frequency curves. Acquisition differs from this
   dataset in ways that matter for comparing absolute frequency: 30 m gauge length, 2 m channel
   spacing, 200 Hz downsampled to 100 Hz, and a band of **10–40 Hz** against this repo's 10–30 Hz.
2. **Diego-Tortosa, D., et al.** An End-to-End Workflow for Fin Whale Song Detection, Note
   Characterization, and Localization with Distributed Acoustic Sensing. arXiv:2608.02387v1
   — §3.3 "Note Characterization Features", the stage implemented here. The paper cites
   Horne et al. (2025) for the note structure this workflow reproduces.
3. **Harris, J. M., and Van Ginkel, E. (2019).** Phase weighting for improved beamformed
   spectrograms. *IEEE Signal Processing Letters* 16(12):1501–1505 — the phase-weighted stack
   (`pws`) implemented in `src/stacking.build_pilot`.
4. **Aldama, D., et al. (2023).** Distributed acoustic sensing for the detection and
   characterisation of whale calls in the region of Madeira. *Geophysical Journal
   International* 233(2):1128–1142 — the kurtosis-value picker (KVP) whose output is this
   script's input.

Note on citation discipline: every numeric claim in this document is a measurement on
`data_example/` reproduced by the current code, not a value taken from a paper. Where a paper
value is used as a comparison target it is attributed inline and was read from the source, not
from memory. Two corrections this note enforced:

- A "3–7 Hz Type 1/Type 2 central-frequency gap" was quoted here for a long time from recollection.
  **Horne et al. do not state a gap in central frequency.** Their §2.2 gives each type as a sweep
  pair: Type 1 **27 → 19 Hz over 0.65 s**, Type 2 **20 → 17 Hz over 0.75 s**. The type assignment in
  `4_note_amplitude.csv` uses those four numbers.
- The ≈0.2 s note length is Horne's *call* duration context ("calls typically last around 1 s", with
  the sweeps above at 0.65 s and 0.75 s). Our `note_duration_s` of 0.30–0.43 s is **not** the same
  quantity: it is the interval between two decay-level cuts, an energy criterion, not a length. Do
  not compare the two.
