# %% Libraries
import os
import re
from typing import Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy as scp

# %% files_list_creator function:
def files_list_creator(
    folder: str,
    filesList_extension: str = "",
    filesList_contains: Optional[str] = None,
) -> list:
    """
    Create a list of files inside a folder (and its subfolders) that match
    a given extension and contain specific substrings in their names.

    Parameters
    ----------
    folder : str
        Path to the root folder to search.
    filesList_extension : str
        File extension to filter by (e.g. ".h5", ".csv"). If empty, no
        extension filtering is applied.
    filesList_contains : str | None
        Substring that must be present in the filename. If None, no
        substring filtering is applied.

    Returns
    -------
    list
        List of full file paths that match the specified criteria.
    """
    filesList = []

    for root, dirs, files in os.walk(folder):
        for file in files:
            if filesList_extension and not file.endswith(filesList_extension):
                continue
            if filesList_contains and filesList_contains not in file:
                continue
            filesList.append(os.path.join(root, file))

    return filesList

# %% read_csv_metadata function:
def read_csv_metadata(csv_path):
    """
    Read metadata stored as commented lines (# ...) at the
    beginning of the KVP CSV file.

    Returns
    -------
    metadata : dict
        Dictionary containing the metadata parameters.
    """

    metadata = {}

    with open(
        csv_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            # Stop when the actual CSV data begins
            if not line.startswith("#"):
                break

            # Remove '#' and surrounding whitespace
            line = line[1:].strip()

            # Ignore empty/comment-only lines
            if not line:
                continue

            # Only process key = value entries
            if "=" not in line:
                continue

            key, value = line.split(
                "=",
                1
            )

            key = key.strip()
            value = value.strip()

            # ------------------------------------------------
            # Try to convert numerical values automatically
            # ------------------------------------------------

            try:

                # Integer
                if re.fullmatch(
                    r"[+-]?\d+",
                    value
                ):
                    value = int(value)

                # Float
                elif re.fullmatch(
                    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
                    value
                ):
                    value = float(value)

            except ValueError:
                pass

            metadata[key] = value

    return metadata

# %% LinFit function():
def LinFit(x, y):
    """
    Perform a first-order (linear) regression y = ax + b and compute fit statistics.

    This function estimates the slope (a) and intercept (b) using least squares
    polynomial fitting (degree 1). It also computes:
        - The fitted values
        - The residuals
        - The coefficient of determination (R²)

    Parameters:
    - x (np.ndarray): Independent variable values [-].
    - y (np.ndarray): Dependent variable values [-].

    Raises:
    - ValueError: If x and y have different lengths.
    - ValueError: If fewer than 2 data points are provided.

    Returns:
    - slope (float): Estimated slope 'a' of the model y = ax + b.
    - intercept (float): Estimated intercept 'b' of the model.
    - y_fit (np.ndarray): Fitted values corresponding to x.
    - residuals (np.ndarray): Difference between observed and fitted values (y - y_fit).
    - r2 (float): Coefficient of determination (goodness of fit) [-].

    Application:
    slope, intercept, y_fit, residuals, r2 = LinFit(x, y)

    Created/Last modified: 2026-02-12
    """

    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")

    if len(x) < 2:
        raise ValueError("At least two data points are required for linear fitting.")

    # Linear regression (degree 1)
    slope, intercept = np.polyfit(x, y, 1)

    # Fitted values
    y_fit = slope * x + intercept

    # Residuals
    residuals = y - y_fit

    # R² calculation
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)

    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

    return slope, intercept, y_fit, residuals, r2

# %% pltHist function:
def pltHist(data, BinRes, prob=False, Ythreshold=np.nan, plotter=False):
    '''
    Create a histogram from given data.

    Summary:
    This function creates a histogram from the given data with specified bin resolution.
    Optionally, it can plot the histogram and compute the percentage of samples within a threshold.

    Parameters:
    - data (numpy.ndarray): Data for the analysis.
    - BinRes (float): Bin resolution for the histogram.
    - prob (bool, optional): If True, the result is obtained in percentage (not in counts). Default is False.
    - Ythreshold (float, optional): The percentage of samples into this threshold. Value should be between 0 and 100. Default is NaN.
    - plotter (bool, optional): If True, plot the result histogram. Default is False.

    Returns:
    - Yvalue (numpy.ndarray): Histogram counts or percentages.
    - Nbins (numpy.ndarray): Bin edges.
    - nTh (float): Index of the threshold bin (if Ythreshold is provided).
    - thVal (float): Percentage of samples up to the threshold (if Ythreshold is provided).

    Application:
    Yvalue, Nbins, nTh, thVal = pltHist(data, BinRes, prob, Ythreshold, plotter)

    Dependencies:
    - numpy: For array manipulation.
    - matplotlib.pyplot: For plotting the histogram (if plotter is set to True).

    Created/Last modified: 2025-02-06
    '''
    # Function implementation goes here  
    # Bin range spans one BinRes beyond the data on each side:
    # from floor(min - BinRes) to ceil(max + BinRes).
    bin_start = np.floor((np.nanmin(data) - BinRes) / BinRes) * BinRes
    bin_end = np.ceil((np.nanmax(data) + BinRes) / BinRes) * BinRes
    Nbins = np.arange(bin_start, bin_end+BinRes, BinRes) + BinRes/2
    Yvalue=np.zeros(len(Nbins))
    
    # Data by data: OK but really SLOW
    # for i in range(0,len(data)):
    #     print('%i/%i' %(i+1,len(data)))
    #     rest = np.abs(Nbins-data[i]).tolist()
    #     indx = rest.index(np.min(rest)) 
    #     Yvalue[indx] += 1
       
    # # Bin by bin: FASTER
    # for i in range(0,len(Nbins)):
    #     if i == 0:
    #         Yvalue[i]=len(data[data<=Nbins[i]])
    #     else:
    #         Yvalue[i]=len(data[(data<=Nbins[i]) & (data>Nbins[i-1])])
    
    for i in range(0,len(Nbins)):
        lim_down = Nbins[i]-BinRes/2
        lim_up = Nbins[i]+BinRes/2
        Yvalue[i] = len(data[(data > lim_down) & (data <= lim_up)])
        
    nTh = np.nan
    thVal = np.nan
    if prob: 
        Yvalue=Yvalue/sum(Yvalue)*100
    if prob and not np.isnan(Ythreshold):
        Ycumsum=np.cumsum(Yvalue)
        nTh = np.where(Ycumsum>=Ythreshold)[0][0]
        thVal=Ycumsum[nTh]

    if plotter: 
        mu = np.sum(Yvalue * Nbins) / np.sum(Yvalue)
        variance = np.sum(Yvalue * (Nbins - mu)**2) / np.sum(Yvalue)
        sigma = np.sqrt(variance)
        # print(f"Mean (mu): {mu}")
        # print(f"Standard Deviation (sigma): {sigma}")
        x_vals = np.linspace(Nbins[0], Nbins[-1], 1000)  # Generate x values for the Gaussian curve
        gaussian_vals = scp.stats.norm.pdf(x_vals, mu, sigma) * np.sum(Yvalue) * BinRes  # Scale the Gaussian to match the histogram height
         
        plt.figure()
        plt.xticks( rotation=35 )
        plt.bar(Nbins,Yvalue,width=BinRes*.85)
        plt.plot(x_vals, gaussian_vals, color='red', lw=2, label='$\mu$: %.1f ; $\sigma$: %.1f' %(mu,sigma))
        if prob and not np.isnan(Ythreshold):
            plt.axvline(Nbins[nTh]+BinRes/2,linestyle='--',color='red',label='The %.1f %% of samples are $\leq$ %.2f' %(thVal,Nbins[nTh]+BinRes/2))
            plt.legend()            
        if prob:
            plt.ylabel('Samples [%]')
        else: 
            plt.ylabel('Samples [counts]')
        plt.tight_layout()
        plt.show()
    
    return Yvalue,Nbins,nTh,thVal
