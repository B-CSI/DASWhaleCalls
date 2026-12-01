

# %% Libs:
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import datetime as dt
import matplotlib.dates as md
import pandas as pd
import scipy as scp
import matplotlib.patches as patches

from matplotlib import mlab

# %% SigCut function: 
def SigCut(signal, fs, Tini, Tcut, plotter=False):
    '''
    Cut signal arrays based on start time (Tini) and duration (Tcut). In relative terms of time. 

    Parameters:
    - signal (np.ndarray):      Array of signal values [a.u.].
    - fs (float):               Sampling frequency of the signal [Hz].
    - Tini (float):             Start time for the cut [s].
    - Tcut (float):             Duration of split [s].
    - plotter (bool, optional): Flag to plot the signal data. Default is False.
            

    Returns:
    - cut_signal_t (np.ndarray):    Cut array of relative time [s].
    - cut_signal (np.ndarray):      Cut array of signal values.
    
    Application:
    signal_t_cut, signal_cut = SigCut(signal, fs, Tini, Tcut, plotter=False)
    
    Created/Last modified: 2024-05-24
    '''
    # Function implementation goes here
    signal_t = np.arange(0, len(signal) / fs, 1 / fs)

    # Calculate end time
    Tend = Tini + Tcut

    # Find indices to cut the arrays
    cut_indices = np.where((signal_t >= Tini) & (signal_t <= Tend))
    if len(cut_indices)==0:
        raise TypeError("ERROR in SigCut(): Tini is not in the signal_t")
    # Cut the arrays
    cut_signal_t = signal_t[cut_indices]
    cut_signal = signal[cut_indices]
    
    if plotter:
        # Representing the signal: 
        plt.figure(figsize=(12,6))
        if np.round(Tcut)==0:
            plt.suptitle('Tini: %.4f s ; Tcut: %.1f ms' %(Tini,Tcut*1e3))
        else:
            plt.suptitle('Tini: %.4f s ; Tcut: %.1f s' %(Tini,Tcut))
        plt.subplot(1, 2, 1)
        plt.plot(signal_t, signal, color='grey')
        plt.plot(cut_signal_t, cut_signal, color='blue')
        plt.ylabel('Amplitude [a.u.]')
        plt.xlabel('Time [s]')
        plt.xlim(signal_t[0],signal_t[-1])
        plt.subplot(1, 2, 2)
        plt.plot(np.arange(0, len(cut_signal) / fs, 1 / fs), scp.signal.detrend(cut_signal), color='blue')
        plt.ylabel('Amplitude [a.u.]')
        plt.xlim(np.arange(0, len(cut_signal) / fs, 1 / fs)[0],np.arange(0, len(cut_signal) / fs, 1 / fs)[-1])
        plt.xlabel('Time [s]')
        plt.tight_layout()
        plt.show()   
    
    cut_signal = scp.signal.detrend(cut_signal)

    return cut_signal_t, cut_signal

# %% SignalDecay function: 
def SignalDecay(signal, signal_t, decay_th, plotter=False, FontSize=14):
    """
    Estimate the decay time of a signal envelope relative to its maximum amplitude.

    This function computes the normalized absolute value of the input signal,
    applies Savitzky-Golay smoothing, and determines the time required for the
    smoothed envelope to decay from its maximum value down to a specified
    threshold level.

    The decay time is defined as:
        Tdecay = t_decay - t_peak

    where:
        - t_peak is the time of maximum smoothed amplitude
        - t_decay is the first time after the peak where the amplitude
          falls below or equals the decay threshold.

    Parameters:
    - signal (np.ndarray): Input time-domain signal [a.u.].
    - signal_t (np.ndarray): Time axis corresponding to the signal [s].
    - decay_th (float): Decay threshold level (0-1, normalized amplitude).
    - plotter (bool): If True, plots signal envelope and decay point (default=False).
    - FontSize (int): Font size for plot labels and ticks (default=14).
    
    Raises:
    - ValueError: If signal and signal_t have different lengths.
    - ValueError: If the signal maximum is zero.

    Returns:
    - Tdecay (float or None): Decay time relative to peak [s].
      Returns None if the threshold is not reached after the peak.

    Application:
    Tdecay = SignalDecay(signal, signal_t, decay_th=0.2, plotter=True)

    Created/Last modified: 2026-02-12
    """

    if len(signal) != len(signal_t):
        raise ValueError("signal and signal_t must have the same length.")

    max_val = np.max(np.abs(signal))
    if max_val == 0:
        raise ValueError("Signal maximum is zero; cannot normalize.")

    # Normalize absolute signal
    signal_abs = np.abs(signal / max_val)

    # Smooth envelope
    signal_abs_smooth = scp.signal.savgol_filter(signal_abs, window_length=11, polyorder=3)

    # Renormalize after smoothing
    signal_abs_smooth = signal_abs_smooth / np.max(signal_abs_smooth)

    # Peak detection
    imax = np.argmax(signal_abs_smooth)
    signal_abs_Amax_t = signal_t[imax]

    # Find decay index
    decay_indices = np.where(signal_abs_smooth[imax:] <= decay_th)[0]

    if len(decay_indices) == 0:
        Tdecay = None
    else:
        decay_idx = imax + decay_indices[0]
        Tdecay = signal_t[decay_idx] - signal_abs_Amax_t

    # Optional plotting
    if plotter:
        plt.figure(figsize=(8, 8))
        plt.plot(signal_t, signal_abs, color='grey', linewidth=1, label='|Signal|')
        plt.plot(signal_t, signal_abs_smooth, color='black', linewidth=2, label='|Signal|$_{smoothed}$')

        plt.axvline(x=signal_abs_Amax_t, color='blue', linestyle='-', linewidth=2, label='max. Amp.')

        if Tdecay is not None:
            plt.hlines(y=decay_th,
                       xmin=signal_abs_Amax_t,
                       xmax=signal_abs_Amax_t + Tdecay,
                       colors='red',
                       linestyles='--',
                       linewidth=2,
                       label=f'Tdecay at {decay_th:.1f}: {Tdecay:.4f}s')

        plt.xlabel('Time [s]', fontsize=FontSize-2)
        plt.ylabel('Amplitude [a.u.]', fontsize=FontSize-2)
        plt.xlim(signal_t[0], signal_t[-1])

        plt.tick_params(axis='x', which='major', bottom=True, top=False, labelsize=FontSize-2)
        plt.tick_params(axis='y', which='major', bottom=True, top=False, labelsize=FontSize-2)
        plt.tick_params(axis='both', which='minor', labelsize=FontSize)

        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

    return Tdecay

# %% def splitterTdata function:
def splitterTdata(x, y, Tsplit, overlap=0):
    '''
    Splits irregularly sampled data into time windows.

    Parameters:
    - y (numpy.ndarray): Values.
    - x (numpy.ndarray): Time vector [s].
    - Tsplit (float): Duration of each segment [s].
    - overlap (float, optional): Overlap ratio between segments (0-1). Default = 0.

    Returns:
    - x_splitted (numpy.ndarray): 2D array with split time values (NaN padded).
    - y_splitted (numpy.ndarray): 2D array with split values (NaN padded).
    '''
    x = np.asarray(x)
    y = np.asarray(y)
    step = Tsplit * (1 - overlap)
    t0 = x[0]
    t_end = x[-1]
    # Create time window starts
    starts = np.arange(t0, t_end, step)
    x_segments = []
    y_segments = []
    for s in starts:
        mask = (x >= s) & (x < s + Tsplit)
        x_segments.append(x[mask])
        y_segments.append(y[mask])
    # Find maximum segment length
    max_len = max(len(seg) for seg in y_segments)
    # Create NaN padded arrays
    x_splitted = np.full((len(x_segments), max_len), np.nan)
    y_splitted = np.full((len(y_segments), max_len), np.nan)
    for i, (ys, xs) in enumerate(zip(y_segments, x_segments)):
        x_splitted[i, :len(xs)] = xs
        y_splitted[i, :len(ys)] = ys

    return x_splitted, y_splitted