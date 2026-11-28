from matplotlib import lines
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
import scipy.ndimage as ndimage
import scipy.optimize as sp_opt
import os
import tifffile as tiff
import scipy as sp
import matplotlib.pyplot as plt
import copy


# REFERENCE IMPORT
referencePath = "C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\joannaRefs\\Reference_EELS_spectra.csv"

# Import of csv file spectra
df = pd.read_csv(referencePath, sep=';', header=0)

ni_spectra = {
    "Ni": (0, 1),
    "Ni_O": (2, 3),
    "Ni_(OH)2": (4, 5),
}

ru_spectra = {
    "Ru": (6, 7),
    "Ru_O": (8, 9),
}


# --- DOUBLE ARCTAN BACKGROUND MODEL ---

def double_arctan_function(E, a3, E0_3, w3, a2, E0_2, w2, b, c):
    """
    Two-step Arctan background model for EELS L3 and L2 edges:
      a3, E0_3, w3 : step amplitude, inflection energy, and width for L3
      a2, E0_2, w2 : step amplitude, inflection energy, and width for L2
      b, c         : linear slope and baseline offset
    """
    step_L3 = a3 * (0.5 + np.arctan((E - E0_3) / w3) / np.pi)
    step_L2 = a2 * (0.5 + np.arctan((E - E0_2) / w2) / np.pi)
    return step_L3 + step_L2 + b * E + c

# Correct the background of the spectra by subtracting the minimum value from each spectrum => done
def fit_and_subtract_double_arctan(energy, intensity, l3_range=(850, 856), l2_range=(867, 873)):
    """
    Fits double-arctan step background using only non-peak points (peak masking),
    returning individual arctan curves, total background, and corrected spectrum.
    """
    # 1. Mask out L3 and L2 white-line peaks during parameter optimization
    peak_mask = ((energy >= l3_range[0]) & (energy <= l3_range[1])) | \
                ((energy >= l2_range[0]) & (energy <= l2_range[1]))
    fit_mask = ~peak_mask

    if np.sum(fit_mask) < 8:
        fit_mask = np.ones_like(energy, dtype=bool)

    e_fit = energy[fit_mask]
    i_fit = intensity[fit_mask]

    # 2. Initial parameter guesses & bounds
    # [a3, E0_3, w3, a2, E0_2, w2, b, c]
    p0 = [
        0.05,                           # a3 initial guess
        (l3_range[0] + l3_range[1]) / 2, # E0_3 center (e.g. 853 eV)
        1.5,                            # w3 width
        0.02,                           # a2 initial guess
        (l2_range[0] + l2_range[1]) / 2, # E0_2 center (e.g. 870 eV)
        1.5,                            # w2 width
        0.0,                            # b slope
        np.min(intensity)               # c baseline offset
    ]

    lower_bounds = [0.0, l3_range[0], 0.2, 0.0, l2_range[0], 0.2, -np.inf, -np.inf]
    upper_bounds = [np.inf, l3_range[1], 10.0, np.inf, l2_range[1], 10.0, np.inf, np.inf]

    # Fit parameters using non-peak regions only
    popt, _ = curve_fit(
        double_arctan_function, e_fit, i_fit, p0=p0, bounds=(lower_bounds, upper_bounds), maxfev=10000
    )

    a3, E0_3, w3, a2, E0_2, w2, b, c = popt

    # 3. Calculate individual background components across full energy grid
    arctan_L3_curve = a3 * (0.5 + np.arctan((energy - E0_3) / w3) / np.pi) + c
    arctan_L2_curve = a2 * (0.5 + np.arctan((energy - E0_2) / w2) / np.pi)
    total_bg = double_arctan_function(energy, *popt)

    # 4. Subtract continuum background step and enforce non-negativity
    intensity_corrected = np.maximum(intensity - total_bg, 0.0)
    intensity_corrected=intensity_corrected/np.max(intensity_corrected)  #normalize to 1

    return intensity_corrected, total_bg, arctan_L3_curve, arctan_L2_curve, popt

# Align all of the spectra to the same energy grid =>done
def process_and_align_spectra(
    df, spectra_map, e_min=None, e_max=None, n_points=500
):
    """
    Extracts and resamples reference spectra onto a unified energy grid.
    """
    raw_data = {}
    
    for name, (e_col, i_col) in spectra_map.items():
        e = pd.to_numeric(df.iloc[:, e_col], errors='coerce').dropna().values
        i = pd.to_numeric(df.iloc[:, i_col], errors='coerce').dropna().values
        raw_data[name] = (e, i)
        
    if e_min is None:
        e_min = max([e.min() for e, _ in raw_data.values()])
    if e_max is None:
        e_max = min([e.max() for e, _ in raw_data.values()])

    target_grid = np.linspace(e_min, e_max, n_points)
    processed_spectra = {}
    
    for name, (e, i) in raw_data.items():
        spline = CubicSpline(e, i, extrapolate=False)
        i_resampled = spline(target_grid)
        processed_spectra[name] = i_resampled
        

    return target_grid, processed_spectra


# --- EXECUTION ---

target_grid, aligned_spectra = process_and_align_spectra(
    df=df,
    spectra_map=ni_spectra,
    n_points=600
)

# Apply double-arctan fit and visualization to target reference spectrum
target_spectrum = "Ni"
if target_spectrum in aligned_spectra:
    raw_signal = aligned_spectra[target_spectrum]
    
    corrected_signal, total_bg, arctan_L3, arctan_L2, popt = fit_and_subtract_double_arctan(
        target_grid, raw_signal, l3_range=(850, 856), l2_range=(867, 873)
    )
    aligned_spectra[target_spectrum] = corrected_signal
