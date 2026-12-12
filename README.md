# DAS Whale Calls — Workflow

This repository provides a reproducible, end-to-end workflow for **fin whale song
detection, note characterization, and localization with Distributed Acoustic Sensing
(DAS)**, as described in:

> Diego-Tortosa, D.; Romagosa, M.; Ugalde, A.; Latorre, H.; Ventosa, S.; García, J.E.;
> Villaseñor, A. (2026). **An End-to-End Workflow for Fin Whale Song Detection, Note
> Characterization, and Localization with Distributed Acoustic Sensing.**
> [arXiv:2608.02387](https://doi.org/10.48550/arXiv.2608.02387)

If you use this repository in your research, a citation to the manuscript would be
appreciated (see [`CITATION.cff`](CITATION.cff)).

---


## Repository branches

This repository currently maintains two main development branches:

- **`main`**: Contains the implementation and analyses associated with the scientific manuscript.
- **`develop`**: Dedicated to the development and testing of additional features, analyses, and improvements that extend the original implementation.

New developments are initially implemented and tested in `develop`. Once validated, relevant changes may be merged into `main`, particularly if they contribute to improving or extending the scientific results presented in the manuscript.


## Workflow

The complete workflow is **exemplified end to end in the notebook
[`DASWhaleCalls_example.ipynb`](DASWhaleCalls_example.ipynb)**, which follows the paper's
pipeline stage by stage. Each stage is also available as a standalone script. The notebook
is currently a first version that embeds the analysis code inline; the scripts implement the
same logic and can be run independently.

| Stage | Paper | Notebook section | Standalone script | Output |
|-------|-------|------------------|-------------------|--------|
| **0** | §3.1 KVP detection | Stage 0 | [`0_KVP_application_demo_v1.py`](0_KVP_application_demo_v1.py) | `data_example/…_example.csv` (raw KVP picks) |
| **1** | §3.2 Clustering + hyperbolic fit | Stage 1 | [`1_KVP_clustering_fitting_demo.py`](1_KVP_clustering_fitting_demo.py) | `data_example/…_selectedKVPpicks.csv` |
| **2** | §3.3 Note characterization | Stage 2 | [`2_Note_characterization_features_demo_v1.py`](2_Note_characterization_features_demo_v1.py) | `results/…_NoteFeatures.csv` |
| **3** | §3.4 Localization | Stage 3 | [`3_Note_localization_demo.py`](3_Note_localization_demo.py) | `results/…_NoteLoc_clusterN.csv` |

**Data flow.** Stage 0 → Stage 1 → { Stage 2, Stage 3 }. Stages **2** and **3** are
**parallel branches**: both read Stage 1's `…_selectedKVPpicks.csv` and neither depends on
the other.

- **Stage 0 — KVP detection (§3.1).** Kurtosis-based (KVP) pick detection on the DAS record,
  run with a sliding window over the HDF5 files in `data_example/`. Window size and edge
  margins are derived automatically from the KVP configuration and the file duration, so the
  analysis is gap-free.
- **Stage 1 — Clustering + hyperbolic fitting (§3.2).** Spurious-pick filtering,
  spatio-temporal clustering (DBSCAN + agglomeration), and hyperbolic (NMO) moveout fitting
  per cluster, followed by a size-based cluster selection.
- **Stage 2 — Note characterization (§3.3).** Note-level feature extraction (time/frequency
  centroids and spreads, energy statistics, decay time, SNR). Picks are grouped by source
  file so only one HDF5 is held in memory at a time.
- **Stage 3 — Localization (§3.4).** Grid-search source localization over the cable: a square
  grid of candidate source points is scored against the observed arrival times with the
  misfit criterion (Eq. 7).

> **Note on figures.** The standalone scripts save their figures to `results/`. The notebook
> does **not** write any PNG: it shows the key figures inline only. Both always save their CSV
> data products.

> **Extra notebook section — interpretation.** Beyond the data products, the notebook ends
> with an interpretation section: from the song's localization results it roughly estimates the
> fin whale's **swimming speed** (range, in km/h) and **direction** (e.g., S → N), as a simple
> sanity check of the localization.

---

## Repository structure

```
DASWhaleCalls/
├── DASWhaleCalls_example.ipynb     # End-to-end example workflow (main entry point)
├── 0_KVP_application_demo_v1.py    # Stage 0 — KVP detection (§3.1)
├── 1_KVP_clustering_fitting_demo.py# Stage 1 — Clustering + hyperbolic fit (§3.2)
├── 2_Note_characterization_features_demo_v1.py  # Stage 2 — Note characterization (§3.3)
├── 3_Note_localization_demo.py     # Stage 3 — Localization (§3.4)
├── config/
│   └── parameters.py               # Shared constants + PlotConfig (creates ./results on import)
├── src/                            # Analysis library (filtering, KVP, spectrograms, utils)
├── scripts/                        # Clustering/fitting and positioning library
├── data_example/                   # Example inputs (HDF5, cable geometry) and CSV products
└── results/                        # Figures and CSV outputs
```

`config/`, `src/` and `scripts/` are namespace packages; imports resolve when the working
directory is the repository root.

---

## Requirements

Python **>= 3.11** is required. It is recommended to use a virtual environment:

```bash
git clone https://github.com/B-CSI/DASWhaleCalls.git
cd DASWhaleCalls

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### KVP (Stage 0 dependency)

Stage 0 detects whale picks with **KVP v0.2.0**, an open-source kurtosis-based picker that
is compiled from source. **KVP is only needed for Stage 0.** If you do not want to install
it, you can skip Stage 0 and start directly at Stage 1: the example picks produced by the
detector are already provided in
`data_example/2024_01_13_07h58m34s_HDAS_SAFE_DASWhaleCalls_example.csv`, so Stages 1-3 run
without KVP.

To install KVP from source, first make sure you have a GCC compiler with OpenMP support
(Apple's default Clang does not provide it): `brew install gcc` (macOS) or
`sudo apt install build-essential` (Linux). Then clone the repository, build the C sources,
and install the Python package into your active environment:

```bash
git clone https://github.com/B-CSI/kvp.git
cd kvp

# macOS (Apple Clang does not support OpenMP, so use the brew GCC)
gcc-16 -o kvp/lib/libkvp-maco.so kvp/src/*.c -O3 -march=native -shared -fPIC -fopenmp
# Linux
make

python -m pip install .
cd .. && rm -rf kvp/
```

Verify with `python -c "import kvp; print(kvp.__version__)"`.

---

## Running the workflow

Run everything from the repository root (so the namespace-package imports resolve).

### Option A — the notebook (recommended)

Open [`DASWhaleCalls_example.ipynb`](DASWhaleCalls_example.ipynb) and run the cells in order.
Each stage produces its CSV products and shows the key figures inline.

### Option B — the standalone scripts

Run the stages in dependency order (Stage 2 and Stage 3 both consume Stage 1's output):

```bash
python 0_KVP_application_demo_v1.py
python 1_KVP_clustering_fitting_demo.py
python 2_Note_characterization_features_demo_v1.py
python 3_Note_localization_demo.py
```

---

## Contributing & License

Licensed under **AGPL-3.0**.

**✅ Feel free to** fork, use, modify, redistribute, and deploy this project.

**🚫 If you distribute or deploy modified versions**, you must comply with the AGPL-3.0 by
making the corresponding source code available and preserving the license and copyright
notices.

Thank you for helping keep this project open, transparent, and beneficial for everyone.

---

## Planned release
- [ ] Refactor and clean up the existing scripts by moving all reusable functions into their corresponding modules within the `src/` directory, improving code organization, maintainability, and modularity.
- [ ] Develop an automated, command-line-based execution pipeline to run the complete analysis workflow without manual intervention, enabling scheduled execution (e.g., through cron) for quasi-real-time data processing.
- [ ] Create `v1.0.0`: A stable and documented release containing the final implementation associated with the accepted scientific article. This release will incorporate any additional analyses or features included in the final manuscript.