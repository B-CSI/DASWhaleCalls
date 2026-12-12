# %% Imports
# Standard library
import os
import numpy as np 
import ast

# Third-party libraries
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from config.parameters import *
plot_config = PlotConfig()

import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import datetime as dt


from src.signal_functions import (
    SigFilt_HP,
    SigFilt_LP,
    CMremover
)

from src.utils import LinFit, pltHist, files_list_creator

from src.spectrogram_analysis import (
    spectrogram_resolution, 
    NFFTselector, 
    spectrogram_analysis_nfft, 
    PSDpeak_finder, 
    PSDcut, 
    PSD_CenterMass
)

from src.signal_functions import SigCut, SignalDecay

SCRIPT_NAME = "4_Note_spectrogram.py"

# %% Load KVP picks
csv_path = os.path.join(".","data_example","2024_01_13_07h58m34s_HDAS_SAFE_DASWhaleCalls_example_selectedKVPpicks.csv")
KVP_selected_picks = pd.read_csv(csv_path,sep=";",comment="#")

print("\n=== KVP SELECTED PICKS ===")
print(
    f"Loaded file:       {csv_path}"
)
print(
    f"Number of picks:    {len(KVP_selected_picks)}"
)

print(f"Number of clusters: {KVP_selected_picks['cluster_id'].nunique()}")
picks_per_cluster = (
    KVP_selected_picks
    .groupby("cluster_id")
    .size()
)
print(
    f"Picks/cluster:      "
    f"[{picks_per_cluster.min()},{picks_per_cluster.max()}] "
    f"(median = {picks_per_cluster.median():.0f})"
)

# %%
