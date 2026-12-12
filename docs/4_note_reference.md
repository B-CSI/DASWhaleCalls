# Note stacking — parameter and figure reference

Companion to [`4_note_readme.md`](4_note_readme.md). That file explains **why** the stage is built
the way it is and records the decisions with their evidence. This file is the **reference**: what
every parameter means, what every column of every table means, and how to read every figure.

Units are SI unless stated. "Stack" always means one of the three estimators in §1.3. "Trace" means
one band-passed, noise-normalised channel window.

Every value quoted here was read from the file named beside it, not from memory. `.temp/check_docs_
consistency.py` re-verifies the filenames and `.temp/check_reference_numbers.py` every number in §4.

Contents — [1. Parameters](#1-parameters) · [2. Tables](#2-tables) · [3. Figures](#3-figures) ·
[4. Which numbers to trust](#4-which-numbers-to-trust)

---

## 1. Parameters

Live in [`config/parameters.py`](../config/parameters.py) unless marked *driver-local* (defined at
the top of [`4_Note_stacking.py`](../4_Note_stacking.py)). The driver reads the config through
`import config.parameters as das_params`; there is no star import.

### 1.1. Analysis band

| Parameter | Value | Meaning |
|---|---|---|
| `fmin_filt` | `10.0` Hz | Lower edge of the band the whole stage works in. |
| `fmax_filt` | `30.0` Hz | Upper edge. |
| `nfilt` | `4` | **Filter order** passed to `filter_array`, which band-passes and applies common-mode rejection. Not a band count. |
| `stack_fmin`, `stack_fmax` | `10.0`, `30.0` Hz | Band the pilot spectrogram is drawn over. |

`filter_array(data, fs, nfilt, fmin, fmax)` is zero-phase and is applied to the **concatenated**
array, never file by file: a filter has a transient at each end of the signal it processes, so
filtering per file would put one at every seam, and a cluster whose window straddles a seam would be
measured on filter artefacts. No measurement in this stage contains energy outside [10, 30] Hz.

**Why it matters for reading the numbers.** The band is not neutral: it sets what `fmin`/`fmax` can
even report, and it is the most likely reason the measured note start frequency sits ~4 Hz below the
27 Hz of Horne et al. (2025) Type 1 notes, whose analysis reached 40 Hz. Any comparison against
external frequency ranges must state this band.

### 1.2. Note window

| Parameter | Value | Meaning |
|---|---|---|
| `Note_Tw` | `1.2` s | Length of the note interval used for characterisation. |
| `Stack_Tw` | `1.5` s *driver-local* | Length of each extracted trace. |
| `Stack_Tw_before` | `0.3` s *driver-local* | Kept **before** the KVP pick, so the pre-event noise is available for the noise estimate and for `peak_over_max_pre`. |

Two other window constants in the config, `Note_Tw_before = 0.6` and `Note_Tw_after = Note_Tw_before`,
belong to the earlier characterisation stage, not to this one. Do not confuse them with `Stack_Tw_before`.

**On the extraction margin.** An earlier attempt cut the windows `ceil(max_lag_s · fs)` samples wider
to give `shift_traces` real samples. It **inflated** the measured delay 2.4× — median `abs(delay)`
70.6 → 168.1 ms, selection 153/173 → 135/173, pairwise cc 0.505 → 0.520 on cluster 2. Cause:
`xcorr_delay` normalises each lag by the overlapping window energy, so when the pilot is longer than
the trace's real data the coefficient can be raised by sliding into the margin, where the
normalisation no longer penalises noise. No margin is needed once the edge padding inside
`shift_traces` works, and it is not used.

### 1.3. Alignment

Cross-correlation alignment of every trace onto an iteratively refined pilot. Implementation:
[`src/stacking.py`](../src/stacking.py), driven from the `# %% STACKING` cell.

| Parameter | Value | Meaning |
|---|---|---|
| `stack_method` | `"median"` | The estimator the pipeline ships. One of `"mean"`, `"median"`, `"pws"`. Chosen on measured note/background contrast, not taste: mean 3.4–7.0, **median 5.4–16.8**, pws 4.5–38.4. The mean of weakly coherent traces leaves a background almost as high as the note, so its envelope never falls below any threshold. pws scores highest but its global maximum is not always the note. |
| `STACK_METHODS` | `("mean","median","pws")` | In `src/note_stacking.py`. All three are always computed and written to the summary table, so a comparison costs nothing. |
| `cc_threshold` | `0.5` | A trace joins the stack only if its correlation with the pilot reaches this. Applied to **`abs(cc)`**, so an inverted trace is not rejected for being inverted. |
| `max_lag_from_fit_rmse` | `True` | Derive the delay search window from the cluster's hyperbolic fit RMSE instead of using a fixed value. |
| `max_lag_rmse_factor` | `2.0` | `max_delay = 2 × RMSE`. The windows are cut on their own pick, so the moveout is already removed and the correlation only has to absorb **pick error**, not propagation. Rejected alternatives: `n_channels_to_apex · dx/c` gave 2.35 s (bounding moveout, not error); `dx/c` per neighbour gave 6.7 ms (neighbour-to-neighbour, not neighbour-to-pilot). |
| `max_lag_s` | `0.30` s | Hard ceiling on the above. |
| `n_stack_iter` | `10` | Maximum pilot-refinement passes. Returns the **best** iteration by `mean abs(cc)`, not the last: the loop genuinely oscillates (median `abs(cc)` 0.684 → 0.544 → 0.692 → 0.678). |
| `pilot_n_channels` | `20` | Nearest channels to the cluster apex build the first pilot. |
| `pilot_min_snr` | `3.0` | Minimum single-trace SNR for a trace to be eligible to seed the pilot. |
| `allow_polarity_flip` | `True` | Flip a trace whose correlation with the pilot is negative. **50.0 % of traces arrive 180° out of phase** (1032 of 2063; 50.2 % of the 1965 selected) and, uncorrected, they subtract from the stack. Full evidence in `4_note_readme.md` §3. The physical origin is **not established** — it is not the apex, and it has no spatial ordering along the channel axis. |

If nothing reaches `cc_threshold` the pipeline does not abort. It falls back to the traces above a
floor of `max(n_seeds, ceil(0.1 · n_traces), 1)` and warns, rather than losing the cluster
(`src/stacking.py:635`).

### 1.4. Note measurement

| Parameter | Value | Meaning |
|---|---|---|
| `note_decay_db` | `-6.0` dB | The envelope level, relative to the peak, that marks the note's onset and offset. **An energy criterion, not a duration**: at −6.0 dB the note's power has fallen to 0.501 of peak. `t_rise`/`t_decay` must not be read as the note's length. |
| `note_decay_th` | `10 ** (note_decay_db / 20)` = `0.501` | The same level as a linear amplitude ratio, derived from `note_decay_db` so the two cannot drift apart. It replaces the older hardcoded `0.4` (−8 dB). |
| `decay_hold_s` | `0.10` s | How long the envelope must **stay** below the level for the crossing to count. Without it, a single noise dip inside the note would end it. |
| `note_min_duration_s` | `0.05` s | Floor on the marker interval. Without it the two markers can collapse onto one sample (pws on cluster 2 returned `t_rise = t_decay = +0.45 s`, a one-sample "note" whose `f_center` came out NaN). |

**Open inconsistency, do not silently "fix" either side.** The code ships `-6.0` dB; the sweep
argument in `4_note_readme.md` favours `-3.0` dB. The sweep table was measured **before** the polarity
flip was enabled, so every duration in it belongs to a stack that no longer exists. Re-measure before
changing either value. Every figure states the level it used (`decay th. -6.0 dB = 0.501 of peak`), so
output and code agree.

### 1.5. Plotting

`config.parameters.PlotConfig` is a frozen dataclass over module-level constants:

| Field | Value | Meaning |
|---|---|---|
| `title_size` | `FontSize` = 16 | Panel titles. The cross-cluster suptitle uses `max(14, title_size - 2)`: at 16 its second line is 2132 px and overflows a 1950 px canvas. |
| `label_size` | `FontSize - 4` = 12 | Axis labels. |
| `tick_size` | `label_size - 1` = 11 | Tick labels. |
| `legend_size` | `label_size - 2` = 10 | Legends. |
| `linewidth` | `2.0` | Trace line weight. |
| `grid_width` / `grid_alpha` | `0.3` / `0.6` | Grid line weight and transparency. |
| `output_results` | `"./results"` | Output directory. `config/parameters.py` runs `os.makedirs` **at import time** — a side effect to be aware of. |

### 1.6. Figure layout: why rotated ylabels are not used

Every cross-cluster figure uses **short rotated axis labels plus a horizontal caption carrying the
full name and its CV** (see §3.2 and §3.3 for what each figure actually shows). This is not a style choice, it is forced by arithmetic: **a rotated label is as tall
as the text is long.**

Measured at the files' own `dpi=150`:

| Figure | Canvas height | Long rotated ylabel | Fits? |
|---|---|---|---|
| `4_note_feature_scatter.png` | 750 px (16.0 × 5.0 in) | 668 / 708 / 708 px | **89–94 % of the canvas — no** |
| `4_note_features_by_cluster_*.png` | 690 px (16.0 × 4.6 in) | up to 716 px | **over the canvas — no** |

`tight_layout` cannot fix this. It can only *place* what fits; it cannot shrink a label. The previous
version of both figures used the long labels and shipped with the y-axis cut: 42–58 ink px on the last
pixel row, and the ytick labels pushed to `cols 0.0 .. 1.0`, i.e. off-canvas.

Unrotated, the same strings are ~25 px tall. So the full descriptor name, CV included, is printed as a
horizontal caption (`set_title`) above each panel, and the rotated label keeps only a short form
(`Freq. at 2nd cut [Hz]`). Nothing is lost: the CV is still on the figure, just horizontal.

The amplitude figure goes one step further and puts its quantity names as horizontal **left captions**
with no rotated label at all, for the same reason plus a documented set of rejected alternatives — see
`4_note_readme.md`.

**How this was measured, because the obvious way to measure it is wrong.** Artist bounding boxes must be
read at the **same dpi as the saved file**. `savefig(dpi=150)` writes a 2400×750 PNG but leaves the
figure at `rcParams` dpi=100, so reading bounding boxes afterwards reports a 1600×500 canvas and every
margin comes out 1.5× too generous. That is exactly what happened here: the artists said the text sat
440 px clear of the bottom edge while the PNG said it was on it. Both measurements were correct — on
different canvases.


---

## 2. Tables

Four CSVs in `results/`. Three are produced by this stage; the fourth is an orphan from a probe.

### 2.1. `4_note_stacking_channels.csv` — one row per trace

2063 rows × 9 columns, written by
[`make_tables`](../src/note_stacking.py). This is the audit trail: every pick that entered the
stacking stage, whether it was kept, and what the alignment measured for it.

| Column | Unit | Meaning |
|---|---|---|
| `cluster_id` | — | Cluster the pick belongs to. |
| `channel` | — | DAS channel number. |
| `concat_sample` | samples | Sample index of the pick in the concatenated section. |
| `t_concat_rel` | s | Pick time relative to the start of the analysed record. |
| `snr_single` | ratio | **Single-trace SNR**: envelope maximum of the trace over its own pre-event MAD. Not in dB. Computed after band-pass, before normalisation. |
| `cc` | — | Correlation coefficient of the trace against the **final** pilot, after the last alignment iteration. Signed: negative means the trace was flipped. Bounded in [−1, 1] by per-lag normalisation. |
| `delay_s` | s | Cross-correlation delay applied to the trace. `delay > 0` means the trace **lags** the pilot, and alignment resamples it at `t + delay`. |
| `polarity` | ±1 | `+1` kept as-is, `−1` flipped. Only meaningful with `allow_polarity_flip = True`. In the current run: **1031 kept, 1032 flipped**. Written as a float, so the CSV reads `1.0` / `-1.0` — parse it, do not string-compare against `"-1"`. |
| `selected` | bool | Whether the trace entered the stack (`abs(cc) >= cc_threshold`). |

**How to read it.** `n(selected) / n(rows)` per cluster is the selection rate. A cluster with a low
rate is not automatically bad — but a low rate combined with a low `cc_selected_median` in the summary
means the cluster does not contain one coherent waveform.

**Row count is not the same as `signal_matrix` rows.** `selected` has fewer entries than the extracted
matrix, because traces without a usable noise scale are dropped earlier. Code that needs to line the
two up does it with `amplitude_valid = valid_scale.copy(); amplitude_valid[valid_scale] = selected`.

### 2.2. `4_note_stacking_summary.csv` — one row per cluster × estimator

36 rows × 34 columns: 12 clusters × 3 estimators. The main product of the stage.

**Identification and stack quality**

| Column | Unit | Meaning |
|---|---|---|
| `cluster_id` | — | Cluster. |
| `stack` | — | Estimator: `mean`, `median` or `pws`. |
| `n_used` | — | Traces in the stack. |
| `n_rejected` | — | Traces cut by `cc_threshold`. |
| `cc_threshold` | — | The threshold in force for this row. |
| `cc_selected_median` | — | Median `abs(cc)` of the **selected** traces. How well they match the pilot. |
| `cc_pairwise_median` | — | Median of the trace↔trace correlation matrix. Independent of the pilot, so it is the honest coherence measure: a high `cc_selected_median` with a low `cc_pairwise_median` means the pilot is fitting itself, not the data. |
| `n_inverted` | — | How many traces had their polarity flipped. |
| `max_delay_s` | s | The delay bound actually used for this cluster: `2 × fit RMSE`, capped at 0.30 s. |

**Amplitude**

| Column | Unit | Meaning |
|---|---|---|
| `peak` | noise MADs | Envelope maximum of the stack, **in units of the median single-trace noise MAD**. Because every trace is divided by its own noise before stacking, this is *not* physical amplitude and **cannot be compared between clusters**. For cross-cluster amplitude use `4_note_amplitude.csv`. |
| `peak_mad_units` | MAD | Same peak expressed against the MAD of the pre-event part of the stack itself. |
| `snr_stack_dB` | dB | `20 log10(peak / pre-event MAD of the stack)`. |
| `peak_over_max_pre` | ratio | Stack peak over the **largest** pre-event amplitude. This exists because MAD is not a valid denominator for pws: cluster 2 gave peak/MAD 17.0 / 26.7 / **90.0** but peak/max_pre 3.4 / 4.9 / **4.3**. The pws 39 dB is an artefact of its amplitude power law, not a better stack. |

**Time descriptors**

| Column | Unit | Meaning |
|---|---|---|
| `t_rise` | s | First time before the peak where the envelope crosses `note_decay_db` and **stays** below it for `decay_hold_s`. |
| `t_decay` | s | Same, after the peak. |
| `note_duration_s` | s | `t_decay − t_rise`. Measured at a level, so it is a **level-crossing interval**, not a physical note length. |
| `rise_at_array_edge` | bool | `t_rise` sits on the window edge → the note is longer than the window, the value is a bound, not a measurement. |
| `decay_at_array_edge` | bool | Same for `t_decay`. |

**Frequency descriptors**

| Column | Unit | Meaning |
|---|---|---|
| `f_ini` | Hz | Dominant frequency in a short window around `t_rise`. |
| `f_end` | Hz | Same around `t_decay`. |
| `f_peak` | Hz | Dominant frequency at the envelope peak. |
| `f_center` | Hz | Peak of the mean spectrum over the note interval. |
| `d_f_hz` | Hz | `f_ini − f_end`. Positive for a downsweep. |
| `d_f_semitones` | st | `12 log2(f_ini / f_end)`. The musically meaningful drop. |
| `d_f_relative` | ratio | `d_f_hz / f_center`. |
| `sweep_kind` | — | `downsweep` / `upsweep` / `flat`, from `d_f_semitones`. **All 12 clusters are `downsweep` under `mean` and `median`.** The 36-row table contains one `upsweep`: cluster 9 under **pws**, at `d_f_semitones = 0.06` with `slope_t = 0.32`. That is a "rise" of six hundredths of a semitone with no statistical support — a coin flip on a note that has no sweep, not an upsweeping note. |
| `slope_hz_s` | Hz/s | **Least-squares slope of the instantaneous frequency over the whole note interval**, with its own uncertainty. This is the regression, not a two-point difference. |
| `slope_se_hz_s` | Hz/s | Standard error of that slope. |
| `slope_t` | — | `abs(slope_hz_s / slope_se_hz_s)`. `>= 3` is the threshold used here for "significant". Measured: **11 of 12 clusters** reach it for mean and median, with **0 sign flips**. The exception is cluster 9 (`slope_t` 2.12 on the median), the near-zero-sweep Type 2 note. |
| `note_contrast` | ratio | Envelope at the peak over the **median** envelope outside the note interval. Below ~5 the interval does not separate a note. |

**Spectral extent**

| Column | Unit | Meaning |
|---|---|---|
| `fmin`, `fmax` | Hz | Lowest and highest significant spectral peak over the note interval. |
| `bandwidth_hz` | Hz | `fmax − fmin`. |
| `fminmax_artefact` | bool | `fmin < fmin_filt` or `fmax > fmax_filt`: the estimate is sitting on the analysis-band edge, so it is the filter, not the note. **Rows like this are dropped before the cross-cluster figures are drawn.** |

**Note on `slope_raw_hz_s`.** It appears in the cross-cluster sweep figure but is **not** a CSV column.
It is derived at plot time as `(f_ini − f_end) / (t_rise − t_decay)`, which is algebraically
`−d_f_hz / note_duration_s`. It adds no information beyond two already-validated fields and carries no
uncertainty of its own — it is a quotient of point values, not a regression, so it cannot carry an
error bar. Measured CV 30.1 % against 29.2 % for `slope_hz_s`; the error-propagation prediction was
31.0 %, which confirms the identity.

### 2.3. `4_note_amplitude.csv` — the amplitude/type test

12 rows × 13 columns. Built in the driver's cross-cluster cell. Amplitude is measured on the **raw**
window, before the per-trace noise normalisation, precisely because that normalisation destroys
comparable amplitude.

| Column | Unit | Meaning |
|---|---|---|
| `cluster_id` | — | Cluster. |
| `n_traces` | — | Picks in the cluster. |
| `n_kept` | — | Traces with a usable noise scale. |
| `note_over_bg` | ratio | Envelope maximum **inside** the note interval over the envelope maximum **before** the pick. The one amplitude statistic that is not a raw level: it is a local contrast. |
| `p2p_med` | counts | Median trace-to-trace peak-to-peak. |
| `env_note_med` | counts | Median trace envelope maximum inside the note. |
| `noise_med` | counts | Median trace envelope maximum before the pick — the **background level**. |
| `f_ini`, `f_end` | Hz | Copied from the summary for the shipped estimator, so the type test can be read without a join. |
| `dist_type1_hz` | Hz | Distance in the (`f_ini`, `f_end`) plane to Horne Type 1 (27.0, 19.0). |
| `dist_type2_hz` | Hz | Distance to Type 2 (20.0, 17.0). |
| `nearest_type` | — | The closer prototype. |
| `assignment_confident` | bool | Only `True` when the two distances differ by **≥ 1 Hz**. Deliberately conservative: without it, five clusters would be labelled on a coin flip. |

**Result, and it is a negative one.** Amplitude does **not** separate the types here. `note_over_bg`
spans only **1.40×** (1.818 to 2.542) and continuously, with no gap: one population. Cluster 9 is the
lowest at 1.818 — but its background is also the **highest**, so a low ratio is equally consistent with
noisier water as with a weaker note. Absolute `p2p` gives z = −1.4, not significant. **Frequency
separates cluster 9 at z = −12.1; amplitude separates it at z = −1.4.** Use frequency.

### 2.4. `probe_cluster_amplitude.csv` — orphan

11 columns, a superset of an earlier amplitude probe (`rms_med`, `env_pre_med`, `stack_peak`,
`snr_stack_dB`, `f_center`). It is **not written by the current driver**. Keep or delete at the
author's discretion; it is not part of the pipeline output.

---

## 3. Figures

77 PNGs. **72 per-cluster** (6 families × 12 clusters) and **5 cross-cluster**. Filenames carry the
cluster id and, for the two figures modelled on the literature, the reference figure.

### 3.1. Per-cluster families

| Filename suffix | Producer | What it shows |
|---|---|---|
| `_cluster_picks_overview.png` | `plot_cluster_overview` | Time–distance view of the filtered array with the cluster's picks. |
| `_aligned_traces_and_correlation_marginal_as_horne_et_al_2025_fig_6.png` | `plot_alignment_selection` | Aligned traces + `cc` marginal + convergence. |
| `_alignment_and_stack.png` | `plot_delay_and_stack` | CC delay per channel + the three stacks. |
| `_instantaneous_attributes_of_the_pilot_as_horne_et_al_2025_fig_7.png` | `plot_instantaneous_attributes` | Waveform + Hilbert envelope + instantaneous frequency. |
| `_trace_trace_correlation_matrix_quality_control.png` | `plot_cc_matrix` | Pairwise correlation matrix. |
| `_pilot_spectrogram.png` | `plot_pilot_spectrogram` | Spectrogram of the pilot. |

**Picks overview** (`plot_cluster_overview`). Time–distance view of the band-passed array with the
cluster's picks overlaid: **Distance along the cable [km]** against **Time from first HDF5 of chunk
[s]**, with the pick count in the title. Read it for geometry — the picks should trace a hyperbola,
the NMO moveout stage 3 fitted. A cluster whose picks do not look like one hyperbola is a clustering
artefact, and no stacking result from it should be trusted. Axes are kept at the full temporal and
spatial extent of the analysed section, so clusters can be compared position-to-position.

**Aligned traces and correlation marginal** (`plot_alignment_selection`; Horne et al. 2025, Fig. 6
layout). Three views of the same selection:
- the aligned traces, **DAS channel** against **Time relative to KVP pick [s]**, amplitude in unit
  peak. Grey = rejected, coloured = selected. The grey cloud is **honest**: 140 phase-aligned
  synthetic traces give mean/single = 0.98, ±0.10 s misalignment gives 0.079, and cluster 2 gives
  **0.15**. A faint cloud means the traces genuinely disagree, not that the plot is mis-scaled.
- the correlation marginal: the **cc [a.u.]** histogram against the pilot, which is where
  `cc_threshold` visibly bites.
- the convergence panel: **Traces in stack** per **Iteration**. This is where you see the oscillation
  that makes "return the best iteration" necessary.

**Alignment and stack** (`plot_delay_and_stack`). Two stacked rows. Top: **CC delay [ms]** per **DAS
channel**, so you can see whether the `max_delay_s` bound is comfortable or clipping, and whether the
delay varies smoothly along the cable. Bottom: the polarity-corrected selected traces against the
**three** stacks together. Divergence between the estimators is a warning — the median is the shipped
estimator, so a stack that only looks good under pws is not good.

**Instantaneous attributes** (`plot_instantaneous_attributes`; Horne et al. 2025, Fig. 7 layout).
Three stacked rows over the same time axis: the **pilot waveforms** (all stacks, shared scale), the
**Hilbert envelope**, and the **instantaneous frequency** of the stacked pilots. The measured markers
sit on these axes: the decay-level line and `t_rise`/`t_decay` on the envelope, the regression on the
frequency panel. **This is the figure to read the note from** — it shows the level at which the
markers were placed, so you can judge whether they sit on the note or on noise around it. Every figure
prints the level it used, e.g. `decay th. -6.0 dB = 0.501 of peak`.

**Trace-trace correlation matrix** (`plot_cc_matrix`). Coherence between every pair of selected
traces, both axes **DAS channel**. Read the block structure: a coherent note gives a broad
high-correlation block. A matrix that is high only along the diagonal means the "stack" is averaging
near-independent noise. Quality control only — no descriptor comes from it.

**Pilot spectrogram** (`plot_pilot_spectrogram`). Time–frequency of the stacked pilot, **Frequency
[Hz]** against **Time relative to KVP pick [s]**. The driver itself flags this one as **secondary**:
the pilot is only ~`Stack_Tw` long, so the frequency resolution is poor. Use it to sanity-check whether
`fmin`/`fmax` are real peaks or band-edge artefacts, cross-checking against `fminmax_artefact` — not to
measure anything.

### 3.2. `4_note_feature_scatter.png` — cross-cluster scatter

Three panels pairing the descriptors with the **least within-type scatter**, chosen by measured
coefficient of variation, not preference:

```
f_end 1.9 %   fmin 2.2 %   cc_selected_median 3.3 %   f_center 3.4 %   f_peak 4.0 %   f_ini 5.1 %
cc_pairwise_median 6.3 %   note_duration_s 12.3 %   d_f_semitones 27.9 %   d_f_hz 28.5 %   slope_raw 30.1 %
```

The frequency **extremes** are by far the most stable descriptors; the frequency-**drop** descriptors
are five to fifteen times noisier. A second filter matters as much: a descriptor must also survive a
change of estimator, which excludes `peak_mad_units` and `note_contrast` (they vary **38× and 41×**
between mean, median and pws — they describe the pipeline, not the note).

The three panels, taken from the driver's own `panels` tuple, pair the three most stable quantities
against each other:

| Panel | x | y |
|---|---|---|
| 1 | `f_center` (CV 3.4 %) | `f_ini` (5.1 %) |
| 2 | `f_center` (3.4 %) | `f_end` (1.9 %) |
| 3 | `f_ini` (5.1 %) | `f_end` (1.9 %) |

Each axis label is short and rotated; the **full descriptor name with its CV is printed as a caption
above the panel** (`y: Frequency at the second decay-level cut [Hz]  (CV 1.9%)` / `x: ...`). That split
exists because the long rotated labels measured 668–708 px on a 750 px canvas — see §1.6.

Rows with `fminmax_artefact` are dropped first, and the suptitle reports how many clusters survive, so
a missing cluster is visible rather than silent.

Points are clusters, annotated with their id. **What leaving the cloud means**: all 12 example
clusters are the **same** note type, so every spread shown is within-type variability. A cluster off
the cloud is an outlier against a single-type baseline — which is **not** the same as being another
type. That is the honest reading, and the figure prints it: *"all clusters are the SAME note type:
this is the within-type floor, not an A/B separation"*.

### 3.3. `4_note_features_by_cluster_{frequency,shape,sweep}.png`

Descriptor versus cluster id, three panels per figure, with the median as a reference line and a
shaded band of ±1 std of the same-type distribution. The scatter shows *whether* clusters form a
group; these show **which** cluster is the odd one out and by how much — the form needed when a
specific cluster has to be investigated.

Groups are ordered by measured CV, most stable first. Each panel's **full descriptor name with its CV
is the caption above the panel**; the rotated axis label keeps only a short form (`Duration [s]`,
`Freq. drop [Hz]`), for the reason measured in §1.6. The three groups, taken from the driver's own
`groups` tuple:

| Figure | Panels, left to right |
|---|---|
| `frequency` | `f_end` (CV 1.9 %), `f_center` (3.4 %), `f_ini` (5.1 %) |
| `shape` | `f_peak` (4.0 %), `note_duration_s` (12.3 %), `d_f_semitones` (27.9 %) |
| `sweep` | `d_f_hz` (28.5 %), `slope_raw_hz_s` (30.1 %), `slope_t` |

Two notes the figure prints itself: `slope_raw_hz_s` gets **no error bar** — it is a quotient of two
point values, not a regression — and `slope_t` is the significance test, with `|t| >= 3` as the
threshold used here.

Rows with `fminmax_artefact` are **dropped before plotting**, so a cluster whose frequency estimate
sits on the analysis-band edge does not appear in these three figures. Check the CSV if a cluster
seems to be missing.

`note_contrast` and `peak_over_max_pre` were in an earlier version and are deliberately gone: 41× and
1.9× variation between estimators makes them stacking QC, not descriptors.

### 3.4. `4_note_amplitude_type_test.png` — the negative result, kept on purpose

Three panels over the 12 clusters: `note_over_bg`, `env_note_med`, and `noise_med`.

This figure **does not support** the hypothesis it was built to test, and it is kept for exactly that
reason. Horne et al. (2025) say the Type 2 call is the weaker one, so amplitude was the obvious
discriminator. It is not: the spread is 1.40×, continuous, with no gap.

**The third panel is the one that makes the negative result informative.** Cluster 9 has the lowest
note/background ratio *and* the highest background, so the low ratio is explained by noisier water
without needing a weaker note. Without that panel the figure would look like weak evidence for a real
amplitude difference; with it, the amplitude explanation is closed.

**Layout, because it is not guessable.** `3×1`, `figsize (13.0, 10.0)`,
`subplots_adjust(hspace=0.42, top=0.86, bottom=0.06, left=0.075, right=0.985)`, no `tight_layout`.
Quantity names are **horizontal captions** via `axis.set_title(label, loc="left")`, not rotated
ylabels — a rotated label is as tall as the text is long (429, 338 and 347 px against ~227 px panels)
and no `hspace` fixes that. The per-panel commentary lives **outside** the axes on the caption's row,
right-aligned, because the panels are exactly full: the free band above the data is 12.4 px and the
text needs 14.3 px; below the data it is −2.2 px. Full rejected-alternatives table in
`4_note_readme.md`.

---

## 4. Which numbers to trust

Ranked by measured CV over the 12 clusters. **Definition, so these are reproducible:** CV =
`stdev(vals) / abs(mean(vals))` over the 12 clusters of the **median** stack, using the **sample**
standard deviation (n−1), which is the right estimator for 12 clusters. `.temp/feature_spread.py`
produced them; `.temp/check_reference_numbers.py` re-derives every one from the CSV and refuses to
agree if a number drifts. Using the population stdev instead lowers all of them by ~4 % relative —
enough to make a correct table look wrong, so state the estimator when quoting a CV.

| Descriptor | CV | Verdict |
|---|---|---|
| `f_end` | 1.9 % | Stable. A deviation means something. |
| `fmin` | 2.2 % | Stable. |
| `cc_selected_median` | 3.3 % | Stable. |
| `f_center` | 3.4 % | Stable. |
| `f_peak` | 4.0 % | Stable. |
| `f_ini` | 5.1 % | Stable. |
| `cc_pairwise_median` | 6.3 % | Stable. |
| `peak` | 8.7 % | Within-cluster only (noise units). |
| `note_duration_s` | 12.3 % | Usable with care. |
| `d_f_semitones` | 27.9 % | Noisy — needs the error bar. |
| `d_f_hz` | 28.5 % | Noisy. |
| `slope_hz_s` | 29.2 % | Noisy, but **significant** in 11/12 clusters by `slope_t`. |

**Never use as descriptors**, regardless of CV: `peak_mad_units`, `note_contrast`,
`peak_over_max_pre`. They vary 38×, 41× and 1.9× between estimators, so they measure the pipeline.
They exist for stacking quality control, and that is their only use.

**Known pathology to check before interpreting a row**: `rise_at_array_edge`,
`decay_at_array_edge`, `fminmax_artefact`. Any of these `True` means the corresponding number is a
bound or a filter artefact, not a measurement.

**The one genuine outlier.** Cluster 9: `f_ini` z = −12.1, `d_f_semitones` z = −7.6, `f_center`
z = −6.5. It is the only cluster that leaves the cloud in every figure, and the frequency values
(19.07 / 18.52 Hz against 22.3–23.4 / 19.0–19.9 for the other 11) match Horne et al. (2025) **Type
2** (20 → 17 Hz). Its type assignment is the only confident one in the set: **6 clusters confidently
Type 1** (1, 3, 4, 5, 7, 10), **cluster 9 confidently Type 2** (2.45 Hz against 8.40 Hz, by far the
largest margin in the set), and **5 unclassified** (0, 2, 6, 8, 11 — prototypes 0.00–0.77 Hz apart,
cluster 0 an exact tie at 4.73 / 4.73). Do not summarise this as "11 Type 1 and 1 Type 2".
