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


# %% spectrogram_resolution function:
def spectrogram_resolution(NFFT, fs, overlap=0):
    """
    Computes spectrogram temporal and frequency resolution parameters.

    This function calculates three key quantities used in time-frequency analysis:
    the temporal resolution between FFT frames, the frequency-bin spacing, and the
    minimum resolvable (non-zero) frequency. These formulas follow standard DSP
    definitions and the formulations presented in:

    Diego-Tortosa, D.; et.al. Effective Strategies for Automatic Analysis of Acoustic
    Signals in Long-Term Monitoring. J. Mar. Sci. Eng. 2025, 13, 454.
    DOI: 10.3390/jmse13030454

    Parameters:
    - NFFT (int): Number of samples used for each FFT segment.
    - fs (float): Sampling frequency in Hz.
    - overlap (float, optional): Fractional overlap between consecutive FFT windows 
      (0 ≤ overlap < 1). Default is 0.

    Returns:
    - Tres (float): Temporal resolution between FFT frames, computed as:
          Tres = NFFT * (1 - overlap) / fs
    - Fres (float): Frequency-bin resolution, computed as:
          Fres = fs / NFFT
    - Fmin (float): Minimum resolvable non-zero frequency, computed as:
          Fmin = 2 * fs / NFFT

    Application:
    Tres, Fres, Fmin = spectrogram_resolution(NFFT=1024, fs=48000, overlap=0.5)

    Created/Last modified: 2025-12-10
    """
    Tres = NFFT*(1-overlap)/fs
    Fres = fs/NFFT
    Fmin = 2*fs/NFFT
    # info_spect = [NFFT,Tres,Fres,Fmin,overlap]
    return Tres, Fres, Fmin

# %% NFFTselector function:
def _nfft_incompatible_msg(fs,tbin_max,fbin_max,fvalid_min,over,NFFT_min,NFFT_max):
    '''
    Build an explicit error message for incompatible NFFTselector constraints,
    reporting which input parameter sets the lower bound (fbin_max or fvalid_min)
    and which sets the upper bound (tbin_max).
    '''
    NFFT_min_fbin = fs/fbin_max
    NFFT_min_fvalid = 2*fs/fvalid_min
    binding = "fbin_max" if NFFT_min_fbin >= NFFT_min_fvalid else "fvalid_min"
    return (
        'NFFTselector() incompatible constraints: required NFFT_min=%.1f '
        '(set by %s) exceeds allowed NFFT_max=%.1f (set by tbin_max). '
        'NFFT must be >= %.1f to satisfy fbin_max=%.1f Hz (needs >= %.1f) and '
        'fvalid_min=%.1f Hz (needs >= %.1f), but <= %.1f to satisfy '
        'tbin_max=%.6f s (over=%.2f). Relax %s, extend tbin_max, or reduce fs.'
        %(NFFT_min,binding,NFFT_max,NFFT_min,
          fbin_max,NFFT_min_fbin,fvalid_min,NFFT_min_fvalid,
          NFFT_max,tbin_max,over,binding)
    )

def NFFTselector(fs,tbin_max,fbin_max,fvalid_min,over=0,base2=True,max_options=10):
    '''
    Study the appropriate NFFT values based on specified parameters.

    Parameters:
    - fs (float): Sampling frequency [Hz].
    - tbin_max (float): Maximum time resolution [s].
    - fbin_max (float): Maximum frequency resolution [Hz].
    - fvalid_min (float): Minimum valid frequency [Hz].
    - over (float, optional): Overlap factor. Defaults to 0.
    - base2 (bool, optional): If True (default), restrict NFFT candidates to powers of
      2. If False, allow any integer NFFT in the valid range for extreme cases. In free
      mode the search uses a step cascade (5 -> 2 -> 1): the finest step that keeps the
      candidate count within max_options is used; if even step 5 exceeds max_options,
      only the max_options candidates closest to the input constraints are returned.
    - max_options (int, optional): Maximum number of rows returned when base2 is False.
      Forced to an even value (an odd input is incremented by 1). When the candidate
      count exceeds it, the table is split in half: the closest half to the tbin limit
      and the closest half to the fbin limit (all candidates still satisfy every
      constraint). If the two halves overlap, fewer than max_options rows are returned.
      Defaults to 10.

    Returns:
    - NFFT_df (pandas.DataFrame): DataFrame containing selected NFFT values and related parameters.

    Raises:
    - ValueError: If the over value is not between 0 and 1, or if there is an error in the input parameters.

    Application:
    NFFT_df = NFFTselector(fs, tbin_max, fbin_max, fvalid_min, over=1)

    Created/Last modified: 2024-04-05
    '''
    # Function implementation goes here
    if fbin_max > fvalid_min/4:
        print(
            'NFFTselector() WARNING: fbin_max (%.1f Hz) > fvalid_min/4 (%.1f Hz). '
            'Keeping fbin_max as requested (not restricting).'
            %(fbin_max, fvalid_min/4)
        )

    columns_name = ['NFFT','tbin_s','fbin_Hz','fmin_Hz']
    NFFT_df = []

    if over==1:
        NFFT_max = tbin_max*fs
    elif over>=0 and over <1:
        NFFT_max = tbin_max*fs/(1-over)
    else:
        raise ValueError('The over value should be between 0 and 1')
    NFFT_min_fbin = fs/fbin_max
    NFFT_min_fvalid = 2*fs/fvalid_min
    NFFT_min = max(NFFT_min_fbin,NFFT_min_fvalid)

    if not base2:
        if max_options % 2 != 0:
            max_options += 1
        NFFT_lo = int(np.ceil(NFFT_min))
        NFFT_hi = int(np.floor(NFFT_max))
        if NFFT_lo > NFFT_hi:
            raise ValueError(
                _nfft_incompatible_msg(fs,tbin_max,fbin_max,fvalid_min,over,NFFT_min,NFFT_max)
            )

        def _dist_tbin(N):
            return abs((N*(1-over)/fs - tbin_max)/tbin_max)

        def _dist_fbin(N):
            return abs((fs/N - fbin_max)/fbin_max)

        def _valid(N):
            tbin = N*(1-over)/fs
            fbin = fs/N
            fvalid = 2*fs/N
            return (tbin <= tbin_max) and (fbin <= fbin_max) and (fvalid <= fvalid_min)

        selected = None
        for step in (5, 2, 1):
            grid_start = int(np.ceil(NFFT_lo/step))*step
            candidates = [N for N in range(grid_start, NFFT_hi+1, step) if _valid(N)]
            if len(candidates) > max_options:
                half = max_options//2
                by_tbin = sorted(candidates, key=_dist_tbin)[:half]
                by_fbin = sorted(candidates, key=_dist_fbin)[:half]
                selected = sorted(set(by_tbin) | set(by_fbin))
                break
            elif step == 1:
                selected = candidates
        if selected is not None:
            for NFFT in selected:
                tbin = NFFT*(1-over)/fs
                fbin = fs/NFFT
                fvalid = 2*fs/NFFT
                NFFT_df.append(dict(zip(columns_name,[NFFT,tbin,fbin,fvalid])))
            NFFT_df = pd.DataFrame(data=NFFT_df, columns = columns_name)
            if len(NFFT_df)<1:
                raise ValueError('Error in the input parameters. Need to extend tbin_max (%.6f s), fbin_max (%.1f Hz), or fvalid_min(%.1f Hz). Otherwise see if the fs can be reduced. ' %(tbin_max,fbin_max,fvalid_min))
            return NFFT_df

    NFFT_max_b2 = 2**(np.floor(np.log2(NFFT_max)))
    NFFT_min_b2 = 2**(np.ceil(np.log2(NFFT_min)))

    NFFT = int(NFFT_min_b2)
    while NFFT<=NFFT_max_b2:
        tbin = NFFT*(1-over)/fs
        fbin = fs/NFFT
        fvalid = 2*fs/NFFT
        NFFT_df.append(dict(zip(columns_name,[NFFT,tbin,fbin,fvalid])))

        NFFT = NFFT*2
    NFFT_df = pd.DataFrame(data=NFFT_df, columns = columns_name)
    if len(NFFT_df)<1:
        raise ValueError(_nfft_incompatible_msg(fs,tbin_max,fbin_max,fvalid_min,over,NFFT_min,NFFT_max))
    return  NFFT_df

# %% Spectrogram_analysis_nfft function:
def spectrogram_analysis_nfft(signal,fs,NFFT,overlap,plotter=False):
    '''
    Returns a spectrogram analysis using the selected Number of samples in the Fast Fourier Transform (NFFT).

    Parameters:
    - signal (numpy.ndarray): Signal array in A values [a.u.].
    - fs (float): Frequency sampling of the signal [Hz].
    - NFFT (int): Samples to produce the FFT in a bin.
    - overlap (float): Overlap coefficient in bins of the spectrogram. It should be between 0 and 1.
    - plotter (bool, optional): Flag to represent the spectrogram result. If True, a plot will be generated. Defaults to False.

    Returns:
    - tspect (numpy.ndarray): Time array of the spectrogram [s].
    - fspect (numpy.ndarray): Frequency array of the spectrogram [Hz].
    - psd (numpy.ndarray): The Power Spectral Density (PSD) matrix [dB (re 1A^2/Hz)].
    - info_spect (list): List with some properties of the calculated spectrogram [Nfft, tbin, fbin, fvalid, overlap].
        Nfft (int): Samples of Non-equidistant Fast Fourier Transform (NFFT).
        tbin (float): Time resolution of the spectrogram (taking into account the overlap) [s].
        fbin (float): Frequency resolution of the spectrogram [Hz].
        fvalid (float): Frequency lower limit of spectrogram [Hz].
        overlap (float): Overlap coefficient in bins of the spectrogram.

    Application:
    tspect, fspect, psd, info_spect = spectrogram_analysis_nfft(signal, fs, Nfft, overlap, plotter=True)
    
    Created/Last modified: 2025-12-04
    * Now the info_spect has also the overlap info: [NFFT,tbin,fbin,fvalid,overlap]
    '''
    # Function implementation goes here
    Nover=int(np.floor(NFFT*overlap))
    fvalid = np.ceil(2*fs/NFFT)
    [pspect, fspect, tspect] = mlab.specgram(signal, NFFT = NFFT, Fs = fs, window = np.hamming(NFFT), noverlap = Nover, mode='psd')
    fbin = fspect[1]-fspect[0]
    tbin = tspect[1]-tspect[0]

    psd=10*np.log10(pspect) #PSD [dB re 1A^2/Hz]
    
    info_spect = [NFFT,tbin,fbin,fvalid,overlap]
    
    if plotter:      
        psd[np.isinf(psd)] = np.nan
        PSDmin = np.nanmin(psd[np.where((fspect >= fvalid))[0],:]) #dB
        PSDmax = np.nanmax(psd[np.where((fspect >= fvalid))[0],:]) #dB
        
        plt.figure()
        # getting the original colormap using cm.get_cmap() function
        orig_map=plt.colormaps.get_cmap('hot')        
        reversed_map = orig_map.reversed()
        if max(fspect)<=5e3:
            plt.pcolormesh(tspect, fspect, psd, cmap=reversed_map, vmin=PSDmin, vmax=PSDmax)
            plt.axhline(fvalid,color='black',linestyle='--',linewidth=4)
            plt.ylabel('Frequency [Hz]')
        else:
            plt.pcolormesh(tspect, fspect*1e-3, psd, cmap=reversed_map, vmin=PSDmin, vmax=PSDmax)
            plt.axhline(fvalid*1e-3,color='black',linestyle='--',linewidth=4)
            plt.ylabel('Frequency [kHz]')
        plt.title('spectrogram_analysis_nfft\n%i-NFFT (overlap: %i%% ; f$_{ok}\\geq$%i Hz)' %(NFFT,int(overlap*100),fvalid))
        cbar = plt.colorbar()
        cbar.set_label('PSD [dB re 1A$^2$/Hz]', rotation=270, verticalalignment='baseline')
        plt.xlabel('Time [s]')
        plt.tight_layout()
        plt.show()
    
    return tspect,fspect,psd,info_spect

# %% pltSpect function:
def pltSpect(psd,tspect,fspect,info_spect,PSDmin=None,PSDmax=None,title_str=None,CbarLabel=None,CbarColor=None,Xlims=None,Ylims=None):
    """
    Plot a time-frequency spectrogram with PSD color scaling.

    This function generates a spectrogram plot using a power spectral density
    (PSD) matrix and associated time and frequency vectors. It supports automatic
    scaling of color limits, frequency unit conversion (Hz / kHz), and optional
    customization of plot appearance such as colorbar label, colormap, axis
    limits, and title.

    Parameters:
    - psd (2D array-like): Power Spectral Density matrix [dB re 1 A^2/Hz].
    - tspect (1D array-like): Time vector corresponding to spectrogram columns [s].
    - fspect (1D array-like): Frequency vector corresponding to spectrogram rows [Hz].
    - info_spect (tuple): Spectrogram parameters
        (NFFT, tbin, fbin, fvalid, overlap).
        - NFFT (int): FFT length.
        - tbin (float): Time bin size [s].
        - fbin (float): Frequency bin size [Hz].
        - fvalid (float): Minimum valid frequency threshold [Hz].
        - overlap (float): FFT overlap fraction (0–1).
    - PSDmin (float or None): Minimum PSD value for color scaling [dB].
    - PSDmax (float or None): Maximum PSD value for color scaling [dB].
    - title_str (str, optional): Title of the spectrogram plot.
    - CbarLabel (str, optional): Label for the colorbar.
    - CbarColor (str, optional): Matplotlib colormap name.
    - Xlims (tuple of float, optional): Time-axis limits (tmin, tmax) [s].
    - Ylims (tuple of float, optional): Frequency-axis limits (fmin, fmax) [Hz].

    Raises:
    - ValueError: If PSDmin is greater than or equal to PSDmax.

    Returns:
    - None

    Application:
    pltSpect(psd, tspect, fspect, info_spect)

    Created/Last modified: 2026-01-13
    """
    
    NFFT,tbin,fbin,fvalid,overlap = info_spect 
    
    if Ylims is None:
        Ylims = (fspect[0]-fbin/2,fspect[-1]+fbin/2)
    if Xlims is None:
        Xlims = (tspect[0]-tbin/2,tspect[-1]+tbin/2)
    if CbarColor is None:
        CbarColor = 'hot_r'
    if CbarLabel is None:
        CbarLabel = 'PSD [dB re 1A$^2$/Hz]'
    if title_str is None:
        title_str = 'pltSpect()\n%i-NFFT (overlap: %i%% ; f$_{ok}\\geq$%i Hz)' %(NFFT,int(overlap*100),fvalid)
    if PSDmin is None or PSDmin >= PSDmax:
        PSDmin = np.nanmin(psd)
    if PSDmax is None or PSDmax <= PSDmin:
        PSDmax = np.nanmax(psd)
        
    plt.figure(figsize=(8, 6))
    # getting the original colormap using cm.get_cmap() function
    orig_map=plt.colormaps.get_cmap(CbarColor)        
    if max(fspect)<=5e3:
        plt.pcolormesh(tspect, fspect, psd, cmap=orig_map, vmin=PSDmin, vmax=PSDmax)
        plt.axhline(fvalid,color='black',linestyle='--',linewidth=4)
        plt.ylabel('Frequency [Hz]')
        plt.ylim(Ylims)
    else:
        plt.pcolormesh(tspect, fspect*1e-3, psd, cmap=orig_map, vmin=PSDmin, vmax=PSDmax)
        plt.axhline(fvalid*1e-3,color='black',linestyle='--',linewidth=4)
        plt.ylabel('Frequency [kHz]')
        plt.ylim((Ylims[0]*1e-3, Ylims[1]*1e-3))
    plt.title(title_str)
    plt.xlim(Xlims)
    cbar = plt.colorbar()
    cbar.set_label(CbarLabel, rotation=270, verticalalignment='baseline')
    plt.xlabel('Time [s]')
    plt.tight_layout()
    plt.show()

# %% FWfinder function:
# %% FWfinder function:
def FWfinder(Xvalues, Yvalues, Xpeak, threshold=0.8):
    '''
    Compute the full width of a peak at a given normalized threshold.

    This function calculates the full width of a peak in a 1D signal at a
    specified fractional threshold of the peak amplitude. The signal is first
    interpolated onto a finer grid to increase temporal (or spatial) resolution.
    The width is then estimated by counting the number of samples required for
    the signal to decay below the threshold on both sides of the peak.

    The input signal must be normalized to the range [0, 1], where the peak
    value is equal to 1. The function assumes a single dominant peak near
    the provided Xmax location.

    Parameters:
    - Xvalues (array-like): 1D array of independent variable values (e.g., time or frequency) [units of X].
    - Yvalues (array-like): 1D array of normalized signal values corresponding to Xvalues [dimensionless, 0–1].
    - Xpeak (float): Approximate location of the peak along Xvalues [units of X].
    - threshold (float, optional): Fraction of the peak amplitude used to define
      the width (0 < threshold < 1). Default is 0.8.

    Raises:
    - ValueError: If Xvalues and Yvalues have different lengths.
    - ValueError: If threshold is not in the interval (0, 1).

    Returns:
    - width (float): Full width of the peak at the specified threshold [units of X].
    - x_left (float): X-coordinate where the signal first drops below the threshold
      on the left side of the peak [units of X].
    - x_right (float): X-coordinate where the signal first drops below the threshold
      on the right side of the peak [units of X].

    Application:
    width, x_left, x_right = FWfinder(Xvalues, Yvalues, Xmax, threshold=0.8)

    Created/Last modified: 2025-12-22
    '''
    # Interpolate
    Xvalues_fine = np.linspace(Xvalues[0], Xvalues[-1], len(Xvalues) * 100)
    Yvalues_fine = np.interp(Xvalues_fine, Xvalues, Yvalues)

    dx = Xvalues_fine[1] - Xvalues_fine[0]

    # Peak index
    peak_idx = np.argmin(np.abs(Xvalues_fine - Xpeak))

    # Left (reversed)
    Y_left = Yvalues_fine[:peak_idx+1][::-1]
    left_mask = Y_left < threshold
    left_count = np.where(left_mask)[0][0] if np.any(left_mask) else len(Y_left) - 1

    # Right
    Y_right = Yvalues_fine[peak_idx:]
    right_mask = Y_right < threshold
    right_count = np.where(right_mask)[0][0] if np.any(right_mask) else len(Y_right) - 1

    # Convert samples → x-units
    width = (left_count + right_count) * dx
    x_left = Xvalues_fine[peak_idx] - left_count * dx
    x_right = Xvalues_fine[peak_idx] + right_count * dx

    return width, x_left, x_right

# %% PSDpeak_finder function:
def PSDpeak_finder(psd, tspect, fspect, info_spect, threshold=0.8, fmin=None, fmax=None, plotter=False):
    """
    Identify the dominant peak in a power spectral density (PSD) spectrogram
    and compute its temporal and spectral widths at a specified fractional threshold.

    This function searches for the maximum value in a 2D Power Spectral Density
    (PSD) array within a valid frequency range and optional frequency bounds.
    Once the peak is identified, the function computes the location of the peak
    in time and frequency, as well as the full width of the peak in both domains.
    Peak widths are evaluated using normalized marginal distributions and the
    FWfinder function at a user-defined fractional threshold of the peak amplitude.

    Parameters:
    - psd (2D array): Power Spectral Density array with dimensions
      (frequency × time) [dB re 1A²/Hz].
    - tspect (array-like): 1D array of time values corresponding to the PSD
      columns [s].
    - fspect (array-like): 1D array of frequency values corresponding to the PSD
      rows [Hz].
    - info_spect (array-like): Metadata array containing spectrogram information;
      element index 3 is interpreted as the minimum valid frequency fvalid [Hz].
    - threshold (float, optional): Fraction of the peak amplitude used to compute
      temporal and spectral widths (0 < threshold < 1). Default is 0.8.
    - fmin (float, optional): Lower frequency bound for peak search [Hz].
      If None, fvalid is used.
    - fmax (float, optional): Upper frequency bound for peak search [Hz].
      If None, no upper bound is applied.
    - plotter (bool, optional): If True, generate diagnostic plots illustrating
      the PSD, the detected peak, and the computed widths. Default is False.

    Raises:
    - ValueError: If psd dimensions do not match tspect or fspect.
    - ValueError: If threshold is not strictly between 0 and 1.
    - ValueError: If PSD normalization fails due to zero variance.

    Returns:
    - max_value (float): Maximum PSD value within the search region
      [dB re 1A²/Hz].
    - max_time (float): Time coordinate of the PSD peak [s].
    - max_time_fw (float): Full width of the peak in time at the specified
      threshold [s].
    - max_frequency (float): Frequency coordinate of the PSD peak [Hz].
    - max_frequency_fw (float): Full width of the peak in frequency at the
      specified threshold [Hz].

    Application:
    max_val, t_peak, t_width, f_peak, f_width = PSDpeak_finder(
        psd, tspect, fspect, info_spect, threshold=0.8, fmin=100, fmax=5000, plotter=True
    )

    Created/Last modified: 2026-01-08
    """
    fvalid = info_spect[3]
    fvalids_indx = np.where(fspect >= fvalid)[0]
    psd_search = psd[fvalids_indx, :]
    fspect_search = fspect[fvalids_indx]

    # Apply fmin and fmax filters if specified
    if fmin is not None:
        fmin_index = np.searchsorted(fspect_search, fmin)
        psd_search = psd_search[fmin_index:, :]
        fspect_search = fspect_search[fmin_index:]
    
    if fmax is not None:
        fmax_index = np.searchsorted(fspect_search, fmax)
        psd_search = psd_search[:fmax_index, :]
        fspect_search = fspect_search[:fmax_index]
    
    # Find the maximum value in the PSD and its indices
    max_value = np.max(psd_search)
    max_indices = np.unravel_index(np.argmax(psd_search), psd_search.shape)
    
    # Extract the time and frequency corresponding to the peak
    max_time = tspect[max_indices[1]]
    max_frequency = fspect_search[max_indices[0]]
    
    thresholdLevel = threshold
    sig_sum_t = np.sum(psd_search, axis=0)
    sig_norm_t = (sig_sum_t - np.min(sig_sum_t)) / (np.max(sig_sum_t) - np.min(sig_sum_t))
    max_time_fw, x_left_t, x_right_t = FWfinder(tspect,sig_norm_t, 
                                  max_time, threshold=thresholdLevel)  
    sig_sum_f = np.sum(psd_search, axis=1)
    sig_norm_f = (sig_sum_f - np.min(sig_sum_f)) / (np.max(sig_sum_f) - np.min(sig_sum_f))
    max_frequency_fw, y_left_f, y_right_f = FWfinder(fspect_search,sig_norm_f, 
                                  max_frequency, threshold=thresholdLevel)   
    
    # Optionally plot the PSD with the peak highlighted
    if plotter:
        plt.figure(figsize=(10, 6))        
        # Plot the spectrogram (PSD) with the correct time and frequency axes
        img = plt.pcolormesh(tspect, fspect, psd, cmap='bone', shading='auto', 
                              vmin=np.min(psd_search), vmax=np.max(psd_search))
        # Plot two red lines for fmin and fmax if they are provided
        if fmin is not None:
            plt.axhline(y=fmin, color='red', linestyle='--', label=f'fmin = {fmin} Hz')
        else:
            plt.axhline(y=fvalid, color='red', linestyle='--', label=f'fvalid $\\geq$ {fvalid} Hz')
        if fmax is not None:
            plt.axhline(y=fmax, color='red', linestyle='-.', label=f'fmax = {fmax} Hz')
        # Highlight the peak with a red 'x'
        plt.scatter(max_time, max_frequency, color='red', marker='x', label='Peak')
        # Customize plot
        cbar = plt.colorbar(img)  # Pass pcolormesh object here
        cbar.set_label('PSD [dB re 1A$^2$/Hz]', rotation=270, verticalalignment='baseline')
        
        # Set labels and title
        plt.xlabel('Time (s)')
        plt.ylabel('Frequency (Hz)')
        plt.title(f'PSD Peak: {max_value:.2f} dB at Time = {max_time:.2f}s, Frequency = {max_frequency:.2f}Hz')
        plt.legend()
        plt.show()
        
        fig, axs = plt.subplots(2, 2, figsize=(8, 6))
        
        # axs[0, 0].set_title("Subplot (1, 1)")
        img = axs[0,0].pcolormesh(tspect, fspect, psd, cmap='bone', shading='auto', 
                              vmin=np.min(psd_search), vmax=np.max(psd_search))
        if fmin is not None:
            axs[0,0].set_ylim(fmin,fspect_search[-1])
        else:
            axs[0,0].set_ylim(fvalid,fspect_search[-1])
        if fmax is not None:
            if fmin is not None:
                axs[0,0].set_ylim(fmin,fmax)
            else:
                axs[0,0].set_ylim(fvalid,fmax)
        axs[0,0].set_xlim(tspect[0],tspect[-1])
        # Highlight the peak with a red 'x'
        axs[0,0].scatter(max_time, max_frequency, color='red', marker='x', label='Peak')
        # Customize plot
        # cbar = fig.colorbar(img, ax=axs[0, 0])  # Pass pcolormesh object here
        # cbar.set_label('PSD [dB re 1A$^2$/Hz]', rotation=270, verticalalignment='baseline')    
        axs[0,0].set_ylabel('Frequency [Hz]')
        axs[0,0].set_xticklabels([])
        axs[0,0].set_title(f'PSD Peak: {max_value:.2f} dB at {max_time:.2f}s in {max_frequency:.2f}Hz')

        # axs[0, 1].set_title("Subplot (1, 2)")
        axs[0,1].plot(sig_norm_f,fspect_search, color=plt.colormaps.get_cmap('bone')(0.3))
        axs[0,1].axhline(y=max_frequency, color='red')
        axs[0,1].vlines(x=thresholdLevel, ymin=y_left_f, ymax=y_right_f, colors='red')
        axs[0,1].set_xlabel('PSD$_{sum.}$ [a.u.]')
        axs[0,1].set_xlim(0,np.max(sig_norm_f))
        if fmin is not None:
            axs[0,1].set_ylim(fmin,fspect_search[-1])
        else:
            axs[0,1].set_ylim(fvalid,fspect_search[-1])
        if fmax is not None:
            if fmin is not None:
                axs[0,1].set_ylim(fmin,fmax)
            else:
                axs[0,1].set_ylim(fvalid,fmax)
        axs[0, 1].set_yticklabels([]) 
        
        # axs[1, 0].set_title("Subplot (2, 1)")
        # axs[1, 0].plot(tspect,sig_sum_t, color=plt.colormaps.get_cmap('bone')(0.3))
        axs[1, 0].plot(tspect, sig_norm_t, color=plt.colormaps.get_cmap('bone')(0.3))
        axs[1, 0].axvline(x=max_time, color='red')
        axs[1, 0].hlines(y=thresholdLevel, xmin=x_left_t, xmax=x_right_t, colors='red')
        axs[1, 0].set_xlim(tspect[0],tspect[-1])
        axs[1, 0].set_ylim(0,np.max(sig_norm_t))
        axs[1, 0].set_xlabel('Time [s]')
        axs[1, 0].set_ylabel('PSD$_{sum.}$ [a.u.]')
        
        
        # axs[1, 1].set_title("Subplot (2, 2)")
        axs[1, 1].axis('off')
        fig.tight_layout() 
        plt.show()
        
    # Return the results
    return max_value, max_time, max_time_fw, max_frequency, max_frequency_fw

# %% PSDcut function: 
def PSDcut(psd, fspect, tspect, fmin=None, fmax=None, tmin=None, tmax=None, cutter='in',plotter=False):
    """
    Extract a subset of a power spectral density (PSD) matrix based on
    frequency and time bounds.

    This function trims a 2D PSD array along its frequency and/or time
    dimensions using optional minimum and maximum limits. Corresponding
    frequency and time vectors are cut consistently to preserve alignment
    with the PSD matrix.

    Parameters:
    - psd (np.ndarray): Power Spectral Density array with dimensions
      (frequency × time) [dB re 1A²/Hz].
    - fspect (np.ndarray): Frequency vector corresponding to PSD rows [Hz].
    - tspect (np.ndarray): Time vector corresponding to PSD columns [s].
    - fmin (float, optional): Minimum frequency cutoff [Hz].
    - fmax (float, optional): Maximum frequency cutoff [Hz].
    - tmin (float, optional): Minimum time cutoff [s].
    - tmax (float, optional): Maximum time cutoff [s].
    - cutter (str, optional): 'in' to include boundary values, 'out' to exclude them.
      Default value is 'in'.
    - plotter (bool, optional): If True, generate plots illustrating the
      PSDcut application. Default value is False.

    Raises:
    - ValueError: If input array dimensions are inconsistent (not explicitly
      checked in this implementation).

    Returns:
    - psd_cut (np.ndarray): Power Spectral Density array with dimensions
      (frequency x time) [dB re 1A²/Hz].
    - fspect_cut (np.ndarray): Frequency vector corresponding to psd_cut [Hz].
    - tspect_cut (np.ndarray): Time vector corresponding to psd_cut [s].

    Example:
    psd_cut, fspect_cut, tspect_cut = PSDcut(psd, fspect, tspect,fmin=10, fmax=100,tmin=0, tmax=60,plotter=True)

    Created/Last modified: 2026-01-08
    """
    if cutter not in ['in', 'out']:
        raise ValueError("cutter must be 'in' or 'out'")
        
    fbin = np.abs(fspect[1] - fspect[0])
    tbin = np.abs(tspect[1] - tspect[0])
    
    psd_cut = psd.copy()
    fspect_cut = fspect.copy()
    tspect_cut = tspect.copy()

    if fmin is not None:
        if cutter == 'in':
            idx = np.where((fspect_cut-fbin/2)<=fmin)[0]
            if idx.size == 0:
                fmin_index = 0
            else:
                fmin_index = idx[-1]
        else:  # 'out'
            idx = np.where(fspect_cut-fbin/2>=fmin)[0]
            if idx.size == 0:
                fmin_index = 0
            else:
                fmin_index = idx[0]
        psd_cut = psd_cut[fmin_index:, :]
        fspect_cut = fspect_cut[fmin_index:]
    else:
        fmin = fspect_cut[0]+tbin/2

    if fmax is not None:
        if cutter == 'in':
            idx = np.where(fspect_cut+fbin/2>=fmax)[0]
            if idx.size == 0:
                fmax_index = len(fspect_cut)-1
            else:
                fmax_index = idx[0]
        else:  # 'out'
            idx = np.where(fspect_cut+fbin/2<=fmax)[0]
            if idx.size == 0:
                fmax_index = len(fspect_cut)-1
            else:
                fmax_index = idx[-1]
        psd_cut = psd_cut[:fmax_index+1, :]
        fspect_cut = fspect_cut[:fmax_index+1]
    else:
        fmax = fspect_cut[-1]+tbin/2

    if tmin is not None:
        if cutter == 'in':
            idx  = np.where(tspect_cut-tbin/2<=tmin)[0]
            if idx.size == 0:
                tmin_index = 0 
            else:
                tmin_index = idx[-1]
        else:  # 'out'
            idx = np.where(tspect_cut-tbin/2>=tmin)[0]
            if idx.size == 0:
                tmin_index = 0
            else:
                tmin_index = idx[0]
        psd_cut = psd_cut[:, tmin_index:]
        tspect_cut = tspect_cut[tmin_index:]
    else:
        tmin = tspect[0]-tbin/2

    if tmax is not None:
        if cutter == 'in':
            idx = np.where(tspect_cut+tbin/2 >= tmax)[0]  # first index >= tmax
            if idx.size == 0:
                tmax_index = len(tspect_cut)-1
            else:
                tmax_index = idx[0]
        else:  # 'out'
            idx = np.where(tspect_cut+tbin/2 <= tmax)[0]  # last index <= tmax
            if idx.size == 0:
                tmax_index = len(tspect_cut)-1
            else:
                tmax_index = idx[-1]
        psd_cut = psd_cut[:, :tmax_index+1]  # include tmax_index
        tspect_cut = tspect_cut[:tmax_index+1]
    else:
        tmax = tspect[-1]+tbin/2
        
    if plotter:
        # Ensure positive bin widths
        PSDmin, PSDmax = np.nanmin(psd), np.nanmax(psd)
    
        # Width/height for input rectangle
        time_width = np.abs(tmax - tmin)
        freq_height = np.abs(fmax - fmin)
    
        plt.figure(figsize=(8, 6))
        orig_map = plt.get_cmap('bone')
    
        # Y-axis limits
        Ylims = (fspect[0]-fbin/2, fspect[-1]+fbin/2)
        if fmin<Ylims[0]:
            Ylims = (fmin-fbin/2, Ylims[1])
        if fmax>Ylims[-1]:
            Ylims = (Ylims[0],fmax+fbin/2)
            
        if max(fspect) <= 5e3:
            plt.pcolormesh(tspect, fspect, psd, cmap=orig_map, vmin=PSDmin, vmax=PSDmax)
            plt.ylabel('Frequency [Hz]')
            plt.ylim(Ylims[0], Ylims[-1])
    
            # Dotted rectangle showing the input limits
            rect = patches.Rectangle(
                (tmin, fmin),
                time_width,
                freq_height,
                linewidth=1,
                linestyle='--',
                edgecolor='red',
                facecolor='none',
                label='Input'
            )
    
            # Solid rectangle showing the PSDcut subset
            rect_cut = patches.Rectangle(
                (tspect_cut[0] - tbin/2, fspect_cut[0] - fbin/2),  # lower-left corner
                (tspect_cut[-1] + tbin/2) - (tspect_cut[0] - tbin/2),  # width = last upper - first lower
                (fspect_cut[-1] + fbin/2) - (fspect_cut[0] - fbin/2),  # height = last upper - first lower
                linewidth=2,
                linestyle='-',
                edgecolor='red',
                facecolor='none',
                label='PSDcut(%s)' % cutter
            )
    
        else:  # Frequency in kHz
            plt.pcolormesh(tspect, fspect*1e-3, psd, cmap=orig_map, vmin=PSDmin, vmax=PSDmax)
            plt.ylabel('Frequency [kHz]')
            plt.ylim(Ylims[0]*1e-3, Ylims[-1]*1e-3)
    
            # Dotted rectangle showing the input limits
            rect = patches.Rectangle(
                (tmin, fmin*1e-3),
                time_width,
                freq_height*1e-3,
                linewidth=1,
                linestyle='--',
                edgecolor='red',
                facecolor='none',
                label='Input'
            )
    
            # Solid rectangle showing the PSDcut subset
            rect_cut = patches.Rectangle(
                (tspect_cut[0] - tbin/2, fspect_cut[0]*1e-3 - fbin*1e-3/2),  # lower-left corner
                (tspect_cut[-1] + tbin/2) - (tspect_cut[0] - tbin/2),  # width = last upper - first lower
                (fspect_cut[-1]*1e-3 + fbin*1e-3/2) - (fspect_cut[0]*1e-3 - fbin*1e-3/2),  # height = last upper - first lower
                linewidth=2,
                linestyle='-',
                edgecolor='red',
                facecolor='none',
                label='PSDcut(%s)' % cutter
            )
    
        # Add rectangles and legend
        plt.gca().add_patch(rect)
        plt.gca().add_patch(rect_cut)
        plt.legend()
    
        # X-axis limits
        Xlims = (tspect[0]-tbin/2, tspect[-1]+tbin/2)
        if tmin<Xlims[0]:
            Xlims = (tmin-tbin/2, Xlims[1])
        if tmax>Xlims[-1]:
            Xlims = (Xlims[0],tmax+tbin/2)
        plt.xlim(Xlims)
        # Colorbar
        cbar = plt.colorbar()
        cbar.set_label('PSD [dB re 1A$^2$/Hz]', rotation=270, verticalalignment='baseline')
    
        plt.xlabel('Time [s]')
        plt.tight_layout()
        plt.show()

    return psd_cut, fspect_cut, tspect_cut

import numpy as np

# %% PSD_CenterMass function:
def PSD_CenterMass(psd, tspect, fspect, Tsigma=1, Fsigma=1):
    """
    Compute the energy-weighted center of mass (centroid), spreads,
    instantaneous frequency trajectory, and adaptive time-frequency
    masked energy statistics of a 2D spectrogram.

    This function performs moment-based analysis of a spectrogram by:
    1) Computing the global continuous (sub-bin) time and frequency centroids.
    2) Computing the corresponding global energy-weighted standard deviations.
    3) Estimating the instantaneous (per-time-bin) frequency centroid and spread.
    4) Computing the mean and standard deviation of energy (in dB) inside an
       adaptive time-frequency (TF) mask.

    The adaptive TF mask is defined as:
        - Time window: T ± Tdur
        - For each time bin within this window, a frequency band defined by
          Fbins ± Fbins_dur (instantaneous centroid ± instantaneous spread).

    The input PSD is assumed to be expressed in dB and is internally converted
    to linear scale before computing energy-weighted moments.

    Parameters:
    - psd (np.ndarray): 2D spectrogram in dB with shape (n_freq, n_time) [dB].
    - tspect (np.ndarray): Time axis values corresponding to spectrogram columns [s].
    - fspect (np.ndarray): Frequency axis values corresponding to spectrogram rows [Hz].
    - Tsigma (float): Scaling factor applied to the global time spread (default=1).
    - Fsigma (float): Scaling factor applied to the global frequency spread (default=1).
    
    Raises:
    - ValueError: If the total linear power of the spectrogram is zero.
    
    Returns:
    - T (float): Global energy-weighted time centroid [s].
    - Tdur (float): Global energy-weighted time spread (std x Tsigma) [s].
    - F (float): Global energy-weighted frequency centroid [Hz].
    - Fdur (float): Global energy-weighted frequency spread (std x Fsigma) [Hz].
    - Fbins_center (np.ndarray): Instantaneous frequency centroid for time bins within T ± Tdur [Hz].
    - Fbins_center_dur (np.ndarray): Instantaneous frequency spread for time bins within T ± Tdur [Hz].
    - Fbins_center_t (np.ndarray): Time values within T ± Tdur [s].
    - Emean (float): Mean energy inside the adaptive TF mask [dB].
    - Estd (float): Standard deviation of energy inside the adaptive TF mask [dB].

    Application:
    T, Tdur, F, Fdur, Fbins, Fbins_dur, Fbins_times, Emean, Estd = PSD_CenterMass(psd, tspect, fspect, Tsigma=1, Fsigma=1)

    Created/Last modified: 2026-02-12
    """
    # Convert from dB to linear scale
    psd_lin = 10**(psd / 10)
    total_weight = np.sum(psd_lin)
    if total_weight == 0:
        raise ValueError("PSD contains no energy (sum is zero).")
    # --- Time centroid ---
    T = np.sum(psd_lin*tspect[None, :])/total_weight
    Tdur = np.sqrt(np.sum(psd_lin*(tspect[None, :]-T)**2)/total_weight)*Tsigma
    # --- Frequency centroid ---
    F = np.sum(psd_lin*fspect[:, None])/total_weight
    Fdur = np.sqrt(np.sum(psd_lin*(fspect[:, None]-F)**2)/total_weight)*Fsigma
    # ---------------- Per-time-bin frequency centroid ---------------- #
    col_energy = np.sum(psd_lin, axis=0)
    # Avoid division by zero per column
    with np.errstate(divide='ignore', invalid='ignore'):
        Fbins = np.sum(psd_lin * fspect[:, None], axis=0) / col_energy
        Fbins_dur = np.sqrt(np.sum(psd_lin*(fspect[:, None]-Fbins[None, :])**2,axis=0)/col_energy)
    # Replace NaNs (columns with zero energy) with 0
    Fbins = np.nan_to_num(Fbins)
    Fbins_dur = np.nan_to_num(Fbins_dur)
    # ---------------- Adaptive TF mask energy estimation ---------------- #
    # Time mask: T ± Tdur
    time_mask = (tspect >= (T - Tdur)) & (tspect <= (T + Tdur))
    Fbins_center = Fbins[time_mask]
    Fbins_center_dur = Fbins_dur[time_mask]
    Fbins_center_t = tspect[time_mask]
    time_idx = np.where(time_mask)[0]
    tf_mask = np.zeros_like(psd_lin, dtype=bool)
    for i, ti in enumerate(time_idx):
        fc = Fbins[ti]
        fdur = Fbins_dur[ti]
        tf_mask[:, ti] = np.abs(fspect - fc) <= fdur
    if not np.any(tf_mask):
        Emean = 0.0
        Estd = 0.0
    else:
        values_db = 10 * np.log10(psd_lin[tf_mask])
        Emean = np.mean(values_db)
        Estd = np.std(values_db)

    return T, Tdur, F, Fdur, Fbins_center, Fbins_center_dur, Fbins_center_t, Emean, Estd
