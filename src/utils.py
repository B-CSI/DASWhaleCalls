# %% Libraries
import re
import pandas as pd
import numpy as np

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
