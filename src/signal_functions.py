# %% Libs:
import numpy as np
import matplotlib.pyplot as plt
import scipy as scp
from matplotlib import mlab

# %% CMremover function:
def CMremover(data):
    # Seleccionar canales para no tener encuenta
    nchan, nsamp = data.shape
    cm = np.nanmedian(data[: :], axis=0)
    denom = np.dot(cm, cm)
    numer = np.dot(data, cm)
    alphas = numer / denom
    das_corr = data - alphas[:, None] * cm
    return das_corr, alphas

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

# %% SigFilt_HP function: 
def SigFilt_HP(signal, fs, n_filt, fp, plotter=False):
    '''
    Filter a signal using a high-pass Butterworth filter.

    Extended description:
    This function applies a high-pass Butterworth filter to the input signal to remove low-frequency components. 
    The order of the filter and the cutoff frequency are specified by the user. Optionally, it can plot the original 
    and filtered signals for visualization.

    Parameters:
    - signal (np.ndarray): Signal to be filtered.
    - fs (float): Sampling frequency of the signal [Hz].
    - n_filt (int): Order of the Butterworth filter.
    - fp (float): Cutoff frequency of the high-pass filter [Hz].
    - plotter (bool, optional): Flag to plot the signal data. Default is False.

    Returns:
    - signal_filt (np.ndarray): Filtered signal.

    Raises:
    - TypeError: If n_filt is not an integer.

    Application:
    signal_filtered = SigFilt_HP(signal, fs, n_filt, fp, plotter)
    
    Created/Last modified: 2024-04-05
    '''
    # Function implementation goes here
    if not isinstance(n_filt, int):
        raise TypeError("n_filt must be an integer")

    b_hp, a_hp = scp.signal.butter(n_filt, fp, fs=fs, btype='high', analog=False)
    signal_filt = scp.signal.filtfilt(b_hp, a_hp, signal)
    
    if np.any(np.isnan(signal_filt)):
        print("Signal contains NaN values in SigFilt_HP app!")
        signal_filt = scp.signal.lfilter(b_hp, a_hp, signal)
    
    if plotter:
        signal_t = np.arange(0, len(signal) / fs, 1 / fs)
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        # Plot the signal
        axs[0].plot(signal_t,signal, color='grey', linewidth=0.5, label='Original')
        axs[0].plot(signal_t,signal_filt, color='blue', label='Filtered')
        axs[0].legend(ncol=2)
        axs[0].set_ylabel('Amplitude [a.u.]')
        axs[0].set_xlabel('Time [s]')
        axs[0].set_title('SigFilt_HP()') 
        axs[0].set_xlim(0,signal_t[-1])
        # Filter response plot:
        FNyquist = fs/2
        w, h = scp.signal.freqz(b_hp, a_hp)  
        f_response = (w/max(w))*FNyquist
        h_dB = 20*np.log10(abs(h)) 
        idx_fdecay = (np.abs(f_response - fp)).argmin()
        if fp==f_response[idx_fdecay]:
            decay_dB = h_dB[idx_fdecay]
        else:
            func_interp = scp.interpolate.interp1d(f_response,h_dB)
            decay_dB = func_interp(fp)
            
        if fp<=5e3:
            axs[1].plot(f_response,h_dB,color='blue')
            axs[1].axvline(x=fp, color='black', linestyle='-')
            axs[1].set_xlabel('Frequency [Hz]')
            axs[1].set_xlim(0,np.max(f_response))
            axs[1].set_title('Butterworth filter frequency response\nN$_{filt}$: %i ; F$_{p}$: %.1f Hz (decay: %.1f dB)' %(n_filt,fp,decay_dB))
        else:
            axs[1].plot(f_response*1e-3,h_dB,color='blue')
            axs[1].axvline(x=fp*1e-3, color='black', linestyle='-')
            axs[1].set_xlabel('Frequency [kHz]')
            axs[1].set_xlim(0,np.max(f_response)*1e-3)    
            axs[1].set_title('Butterworth filter frequency response\nN$_{filt}$: %i ; F$_{p}$: %.1f kHz (decay: %.1f dB)' %(n_filt,fp*1e-3,decay_dB))
        axs[1].set_ylabel('Magnitude [dB]')
        axs[1].set_ylim(-12,1)
        # axs[1].set_xscale('log')
        axs[1].grid()
        
        plt.tight_layout()
        plt.show()

    return signal_filt

# %% SigFilt_LP function: 
def SigFilt_LP(signal, fs, n_filt, fc, plotter=False):
    '''
    Filter a signal using a low-pass Butterworth filter.

    Extended description:
    This function applies a low-pass Butterworth filter to the input signal to remove high-frequency components.
    The order of the filter and the cutoff frequency are specified by the user. Optionally, it can plot the original
    and filtered signals for visualization.

    Parameters:
    - signal (np.ndarray): Signal to be filtered.
    - fs (float): Sampling frequency of the signal [Hz].
    - n_filt (int): Order of the Butterworth filter.
    - fc (float): Cutoff frequency of the low-pass filter [Hz].
    - plotter (bool, optional): Flag to plot the signal data. Default is False.

    Returns:
    - signal_filt (np.ndarray): Filtered signal.

    Raises:
    - TypeError: If n_filt is not an integer.

    Application:
    signal_filtered = SigFilt_LP(signal, fs, n_filt, fc, plotter)
    
    Created/Last modified: 2024-04-05
    '''
    # Function implementation goes here
    if not isinstance(n_filt, int):
        raise TypeError("n_filt must be an integer")

    b_lp, a_lp = scp.signal.butter(n_filt, fc, fs=fs, btype='low', analog=False)
    signal_filt = scp.signal.filtfilt(b_lp, a_lp, signal)
    
    if plotter:
        signal_t = np.arange(0, len(signal) / fs, 1 / fs)
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        # Plot the signal
        axs[0].plot(signal_t,signal, color='grey', linewidth=0.5, label='Original')
        axs[0].plot(signal_t,signal_filt, color='red', label='Filtered')
        axs[0].legend(ncol=2)
        axs[0].set_ylabel('Amplitude [a.u.]')
        axs[0].set_xlabel('Time [s]')
        axs[0].set_title('SigFilt_LP()') 
        axs[0].set_xlim(0,signal_t[-1])
        # Filter response plot:
        FNyquist = fs/2
        w, h = scp.signal.freqz(b_lp, a_lp)  
        f_response = (w/max(w))*FNyquist
        h_dB = 20*np.log10(abs(h)) 
        idx_fdecay = (np.abs(f_response - fc)).argmin()
        if fc==f_response[idx_fdecay]:
            decay_dB = h_dB[idx_fdecay]
        else:
            func_interp = scp.interpolate.interp1d(f_response,h_dB)
            decay_dB = func_interp(fc)
            
        if fc<=5e3:
            axs[1].plot(f_response,h_dB, color = 'red')
            axs[1].axvline(x=fc, color='black', linestyle='-')
            axs[1].set_xlabel('Frequency [Hz]')
            axs[1].set_xlim(0,np.max(f_response))
            axs[1].set_xlim(0,np.max(f_response[h_dB>=-15]))  
            axs[1].set_title('Butterworth filter frequency response\nN$_{filt}$: %i ; F$_{c}$: %.1f Hz (decay: %.1f dB)' %(n_filt,fc,decay_dB))
        else:
            axs[1].plot(f_response*1e-3,h_dB, color = 'red')
            axs[1].axvline(x=fc*1e-3, color='black', linestyle='-')
            axs[1].set_xlabel('Frequency [kHz]')
            axs[1].set_xlim(0,np.max(f_response[h_dB>=-15])*1e-3)    
            axs[1].set_title('Butterworth filter frequency response\nN$_{filt}$: %i ; F$_{c}$: %.1f kHz (decay: %.1f dB)' %(n_filt,fc*1e-3,decay_dB))
        axs[1].set_ylabel('Magnitude [dB]')
        axs[1].set_ylim(-12,1)
        # axs[1].set_xscale('log')
        axs[1].grid()
        
        plt.tight_layout()
        plt.show()

    return signal_filt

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