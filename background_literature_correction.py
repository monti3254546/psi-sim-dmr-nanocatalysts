import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# REFERENCE IMPORT
referencePath = r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\joannaRefs\Reference_EELS_spectra.csv"
df = pd.read_csv(referencePath, sep=';', header=0)

# Element to plot either 'Ru' or 'Ni'
element='Ru'
ni_spectra = {
    "Ni": (0, 1),
    "NiO": (2, 3),
    "Ni(OH)2": (4, 5),
}

ni_peak_ranges = {
    "edge3": (849.5, 858.0),  # L3 (2p3/2)
    "edge2": (866.5, 875.0),  # L2 (2p1/2)
}

ru_spectra = {
    "Ru": (6, 7),
    "RuO": (8, 9),
}

ru_peak_ranges = {
    "Ru":  {"edge3": (458.5, 469.5), "edge2": (480.5, 491.5)},
    "RuO": {"edge3": (458.5, 471.5), "edge2": (481.0, 492.5)},
}

# --- UNIFIED PHYSICAL CORE-LOSS BACKGROUND MODEL ---

def core_loss_background_model(E, a3, r23, E0_3, w3, E0_2, w2, a_tail, tau, c):
    """
    Physical EELS L3,2 / M3,2 continuum background:
    - Spin-orbit-coupled double-arctan steps (p3/2 and p1/2 ionization edges,
      coupled via r23 = a2 / a3 ~ 0.5 from 2j+1 subshell degeneracy).
    - Decaying exponential pre-edge tail (active only when pre-edge > inter-peak trough).
    """
    e_min = E[0]
    step_3 = a3 * (0.5 + np.arctan((E - E0_3) / w3) / np.pi)
    step_2 = (r23 * a3) * (0.5 + np.arctan((E - E0_2) / w2) / np.pi)
    pre_tail = a_tail * np.exp(-(E - e_min) / tau)
    return step_3 + step_2 + pre_tail + c


def fit_physical_core_loss_background(energies, intensity, edge3_range, edge2_range):
    """
    Fits the spin-orbit-coupled double-arctan (+ optional pre-edge decay) model
    on non-peak regions and ensures strictly non-negative corrected intensities.
    """
    peak_mask = ((energies >= edge3_range[0]) & (energies <= edge3_range[1])) | \
                ((energies >= edge2_range[0]) & (energies <= edge2_range[1]))
    fit_mask = ~peak_mask

    e_fit = energies[fit_mask]
    i_fit = intensity[fit_mask]

    # Anchor continuum step inflections directly at the white-line peak maxima
    idx3 = np.where((energies >= edge3_range[0]) & (energies <= edge3_range[1]))[0]
    idx2 = np.where((energies >= edge2_range[0]) & (energies <= edge2_range[1]))[0]
    e_peak3 = energies[idx3[np.argmax(intensity[idx3])]]
    e_peak2 = energies[idx2[np.argmax(intensity[idx2])]]

    # Check if pre-edge sits above the inter-peak trough (incomplete pre-edge subtraction)
    pre_level = np.mean(intensity[:5])
    trough_mask = (energies > edge3_range[1]) & (energies < edge2_range[0])
    trough_min = np.min(intensity[trough_mask]) if np.any(trough_mask) else np.min(i_fit)
    tail_excess = max(pre_level - trough_min, 0.0)
    max_tail = tail_excess * 1.5 if tail_excess > 1e-4 else 1e-6

    p0 = [
        0.12 * np.ptp(intensity),   # a3: L3 / M3 step amplitude
        0.50,                       # r23: a2 / a3 (2:1 spin-orbit multiplicity)
        e_peak3,                    # E0_3: L3 / M3 inflection energy
        1.4,                        # w3: L3 / M3 core-hole width
        e_peak2,                    # E0_2: L2 / M2 inflection energy
        1.5,                        # w2: L2 / M2 core-hole width
        tail_excess,                # a_tail: residual pre-edge tail amplitude
        6.0,                        # tau: pre-edge decay length (eV)
        min(pre_level, trough_min), # c: baseline offset
    ]

    lower_bounds = [0.0, 0.30, e_peak3 - 1.0, 0.3, e_peak2 - 1.0, 0.3, 0.0, 2.0, -np.inf]
    upper_bounds = [np.inf, 0.80, e_peak3 + 1.0, 3.5, e_peak2 + 1.0, 3.5, max_tail, 15.0, np.inf]

    popt, _ = curve_fit(
        core_loss_background_model,
        e_fit,
        i_fit,
        p0=p0,
        bounds=(lower_bounds, upper_bounds),
        maxfev=20000,
    )

    total_bg = core_loss_background_model(energies, *popt)

    # Rigidly shift baseline offset c if minor post-edge EXELFS ripple dips below continuum
    residual = intensity - total_bg
    if np.min(residual) < 0:
        shift = np.min(residual)
        total_bg += shift
        popt[-1] += shift

    corrected = intensity - total_bg
    if np.max(corrected) > 0:
        corrected /= np.max(corrected)

    return corrected, total_bg, popt


# --- ALIGNMENT & EXECUTION ---

def process_and_align_spectra(df, spectra_map, e_min=None, e_max=None, n_points=500):
    raw_data = {}
    for name, (e_col, i_col) in spectra_map.items():
        pair = df.iloc[:, [e_col, i_col]].apply(pd.to_numeric, errors='coerce').dropna()
        raw_data[name] = (pair.iloc[:, 0].values, pair.iloc[:, 1].values)

    if e_min is None:
        e_min = max(e.min() for e, _ in raw_data.values())
    if e_max is None:
        e_max = min(e.max() for e, _ in raw_data.values())

    target_grid = np.linspace(e_min, e_max, n_points)
    aligned = {
        name: CubicSpline(e, i, extrapolate=False)(target_grid)
        for name, (e, i) in raw_data.items()
    }
    return target_grid, aligned

corrected_spectra, bg = {}, {}

if element=='Ni':
    # 1. Nickel (L3,2)
    grid, aligned = process_and_align_spectra(df, ni_spectra, n_points=600)
    for name, sig in aligned.items():
        corrected_spectra[name], bg[name], _ = fit_physical_core_loss_background(
            grid, sig, ni_peak_ranges["edge3"], ni_peak_ranges["edge2"]
        )
    df_spectra_out=pd.DataFrame({
    "Ni_Energy_eV": grid,
    "Ni": corrected_spectra["Ni"],
    "NiO":corrected_spectra["NiO"],
    "Ni(OH)2": corrected_spectra["Ni(OH)2"]
})
    
if element=='Ru':
    # 2. Ruthenium (M3,M2)
    grid, aligned = process_and_align_spectra(df, ru_spectra, n_points=500)
    for name, sig in aligned.items():
        ranges = ru_peak_ranges[name]
        corrected_spectra[name], bg[name], _ = fit_physical_core_loss_background(
            grid, sig, ranges["edge3"], ranges["edge2"]
        )
    df_spectra_out=pd.DataFrame({
        "Ru_Energy_eV": grid,
        "Ru": corrected_spectra["Ru"],
        "RuO":corrected_spectra["RuO"],
    })
#Export data frame and plots of spectra
output_dir=r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\corrected_lit_spectra"
export_path=os.path.join(output_dir, f'{element}.csv')
df_spectra_out.to_csv(export_path, sep=';', index=False)
#match the background color fits to the actual plots
for name in corrected_spectra:
    plt.plot(grid,corrected_spectra[name],label=f'{name}')
    #plt.plot(grid,bg[name],'--' , label=f'{name} (bg)')
plt.legend()
plt.savefig(os.path.join(os.path.dirname(export_path),f'{element}_without_bg.png'))



#Export Ni and Ru corrected literature spectra to csv
# --- EXPORT TO CSV ---





# ####### Old Background correction with polynomial fit for Ru spectra and simple arctan fit for Ni spectra
#
# Import of csv file spectra
#df = pd.read_csv(referencePath, sep=';', header=0)


# ni_spectra = {
#     "Ni": (0, 1),
#     "NiO": (2, 3),
#     "Ni(OH)2": (4, 5),
# }

# Ni_spectrum_peak_ranges={
#     "L3": (850, 856),
#     "L2": (867, 873),
# }

# ru_spectra = {
#     "Ru": (6, 7),
#     "RuO": (8, 9),
# }

# # Peak energy ranges (eV) to mask out during background polynomial fitting
# ru_peak_ranges = {
#     "Ru": [(457.0, 470.0), (480.5, 490.5)],
#     "RuO": [(457.0, 471.5), (480.5, 492.0)]
# }


# # --- DOUBLE ARCTAN BACKGROUND MODEL ---

# def double_arctan_function(E, a3, E0_3, w3, a2, E0_2, w2, b, c):
#     """
#     Two-step Arctan background model for EELS L3 and L2 edges:
#       a3, E0_3, w3 : step amplitude, inflection energy, and width for L3
#       a2, E0_2, w2 : step amplitude, inflection energy, and width for L2
#       b, c         : linear slope and baseline offset
#     """
#     step_L3 = a3 * (0.5 + np.arctan((E - E0_3) / w3) / np.pi)
#     step_L2 = a2 * (0.5 + np.arctan((E - E0_2) / w2) / np.pi)
#     return step_L3 + step_L2 + b * E + c

# # Correct the background of the spectra by subtracting the minimum value from each spectrum => done
# def fit_and_subtract_double_arctan(energy, intensity, l3_range=(850, 856), l2_range=(867, 873)):
#     """
#     Fits double-arctan step background using only non-peak points (peak masking),
#     returning individual arctan curves, total background, and corrected spectrum.
#     """
#     # 1. Mask out L3 and L2 white-line peaks during parameter optimization
#     peak_mask = ((energy >= l3_range[0]) & (energy <= l3_range[1])) | \
#                 ((energy >= l2_range[0]) & (energy <= l2_range[1]))
#     fit_mask = ~peak_mask

#     if np.sum(fit_mask) < 8:
#         fit_mask = np.ones_like(energy, dtype=bool)

#     e_fit = energy[fit_mask]
#     i_fit = intensity[fit_mask]

#     # 2. Initial parameter guesses & bounds
#     # [a3, E0_3, w3, a2, E0_2, w2, b, c]
#     p0 = [
#         0.05,                           # a3 initial guess
#         (l3_range[0] + l3_range[1]) / 2, # E0_3 center (e.g. 853 eV)
#         1.5,                            # w3 width
#         0.02,                           # a2 initial guess
#         (l2_range[0] + l2_range[1]) / 2, # E0_2 center (e.g. 870 eV)
#         1.5,                            # w2 width
#         0.0,                            # b slope
#         np.min(intensity)               # c baseline offset
#     ]

#     lower_bounds = [0.0, l3_range[0], 0.2, 0.0, l2_range[0], 0.2, -np.inf, -np.inf]
#     upper_bounds = [np.inf, l3_range[1], 10.0, np.inf, l2_range[1], 10.0, np.inf, np.inf]

#     # Fit parameters using non-peak regions only
#     popt, _ = curve_fit(
#         double_arctan_function, e_fit, i_fit, p0=p0, bounds=(lower_bounds, upper_bounds), maxfev=10000
#     )

#     a3, E0_3, w3, a2, E0_2, w2, b, c = popt

#     # 3. Calculate individual background components across full energy grid
#     arctan_L3_curve = a3 * (0.5 + np.arctan((energy - E0_3) / w3) / np.pi) + c
#     arctan_L2_curve = a2 * (0.5 + np.arctan((energy - E0_2) / w2) / np.pi)
#     total_bg = double_arctan_function(energy, *popt)

#     # 4. Subtract continuum background step and enforce non-negativity
#     intensity_corrected = np.maximum(intensity - total_bg, 0.0)
#     intensity_corrected=intensity_corrected/np.max(intensity_corrected)  #normalize to 1

#     return intensity_corrected, total_bg, arctan_L3_curve, arctan_L2_curve, popt

# def fit_and_subtract_double_arctan(energy, intensity, l3_range=(849.5, 858.0), l2_range=(866.5, 875.0)):
#     """
#     Fits a physically constrained double-arctan step continuum on non-peak regions,
#     anchoring step inflections near the L3/L2 peak maxima to prevent negative overshoots.
#     """
#     peak_mask = ((energy >= l3_range[0]) & (energy <= l3_range[1])) | \
#                 ((energy >= l2_range[0]) & (energy <= l2_range[1]))
#     fit_mask = ~peak_mask

#     e_fit = energy[fit_mask]
#     i_fit = intensity[fit_mask]

#     # Locate actual L3 and L2 peak positions to anchor step inflection points
#     l3_idx = np.where((energy >= l3_range[0]) & (energy <= l3_range[1]))[0]
#     l2_idx = np.where((energy >= l2_range[0]) & (energy <= l2_range[1]))[0]
#     e_peak_l3 = energy[l3_idx[np.argmax(intensity[l3_idx])]] if len(l3_idx) else np.mean(l3_range)
#     e_peak_l2 = energy[l2_idx[np.argmax(intensity[l2_idx])]] if len(l2_idx) else np.mean(l2_range)

#     # Center energy for better conditioning of the linear slope term
#     e_mid = np.mean(energy)

#     def model_centered(E, a3, E0_3, w3, a2, E0_2, w2, b, c):
#         return double_arctan_function(E - e_mid, a3, E0_3 - e_mid, w3, a2, E0_2 - e_mid, w2, b, c)

#     p0 = [
#         0.15 * np.ptp(intensity),
#         e_peak_l3,
#         1.2,
#         0.08 * np.ptp(intensity),
#         e_peak_l2,
#         1.5,
#         0.0,
#         np.min(i_fit),
#     ]

#     max_slope = (np.ptp(intensity) / np.ptp(energy)) * 0.05
#     lower_bounds = [0.0, e_peak_l3 - 1.5, 0.3, 0.0, e_peak_l2 - 1.5, 0.3, -max_slope, -np.inf]
#     upper_bounds = [np.inf, e_peak_l3 + 1.5, 3.5, np.inf, e_peak_l2 + 1.5, 3.5, max_slope, np.inf]

#     popt, _ = curve_fit(
#         model_centered, e_fit, i_fit, p0=p0, bounds=(lower_bounds, upper_bounds), maxfev=10000
#     )

#     total_bg = model_centered(energy, *popt)
#     arctan_L3_curve = popt[0] * (0.5 + np.arctan((energy - popt[1]) / popt[2]) / np.pi) + popt[7]
#     arctan_L2_curve = popt[3] * (0.5 + np.arctan((energy - popt[4]) / popt[5]) / np.pi)

#     intensity_corrected = np.maximum(intensity - total_bg, 0.0)
#     if np.max(intensity_corrected) > 0:
#         intensity_corrected /= np.max(intensity_corrected)

#     return intensity_corrected, total_bg, arctan_L3_curve, arctan_L2_curve, popt

# # Define a background correcting function for Ru spectra
# def correct_ru_background(energies, intensity, peak_ranges, deg=5):
#     #some 5th order polynomial fit to the background of the spectra
#     # 1. Mask out peak regions so they do not distort polynomial fitting
#     fit_mask = np.ones_like(energies, dtype=bool)
#     for e_low, e_high in peak_ranges:
#         fit_mask &= ~((energies >= e_low) & (energies <= e_high))
        
#     e_fit = energies[fit_mask]
#     i_fit = intensity[fit_mask]

#     # 2. Fit 5th-order polynomial on non-peak points
#     poly_coeffs = np.polyfit(e_fit, i_fit, deg=deg)
#     bg_trend = np.polyval(poly_coeffs, energies)

#     # 3. Subtract baseline to keep peak shapes intact
#     corrected_spectrum = intensity - bg_trend

#     return corrected_spectrum, bg_trend


# # Align all of the spectra to the same energy grid
# def process_and_align_spectra(
#     df, spectra_map, e_min=None, e_max=None, n_points=500
# ):
#     """
#     Extracts and resamples reference spectra onto a unified energy grid.
#     """
#     raw_data = {}
    
#     for name, (e_col, i_col) in spectra_map.items():
#         e = pd.to_numeric(df.iloc[:, e_col], errors='coerce').dropna().values
#         i = pd.to_numeric(df.iloc[:, i_col], errors='coerce').dropna().values
#         raw_data[name] = (e, i)
        
#     if e_min is None:
#         e_min = max([e.min() for e, _ in raw_data.values()])
#     if e_max is None:
#         e_max = min([e.max() for e, _ in raw_data.values()])

#     target_grid = np.linspace(e_min, e_max, n_points)
#     processed_spectra = {}
    
#     for name, (e, i) in raw_data.items():
#         spline = CubicSpline(e, i, extrapolate=False)
#         i_resampled = spline(target_grid)
#         processed_spectra[name] = i_resampled
        

#     return target_grid, processed_spectra


# # --- EXECUTION ---
# maps="Ru"
# if maps=="Ni":
#     target_grid, aligned_spectra = process_and_align_spectra(
#         df=df,
#         spectra_map=ni_spectra,
#         n_points=600
#     )
#     #perform double arctan background fitting
#     raw_signal = aligned_spectra["Ni"]
    
#     corrected_signal, total_bg, arctan_L3, arctan_L2, popt = fit_and_subtract_double_arctan(
#         target_grid, raw_signal, l3_range=Ni_spectrum_peak_ranges["L3"], l2_range=Ni_spectrum_peak_ranges["L2"]
#     )
#     aligned_spectra["Ni"] = corrected_signal


# if maps=="Ru":
#     # 1. Extract the raw energy grid and intensity data directly from df
#     # (Assuming column 6 contains the energy grid for Ru)
#     target_grid = pd.to_numeric(df.iloc[:, ru_spectra["Ru"][0]], errors='coerce').dropna().values
#     target_grid=target_grid[0:-3]
#     aligned_spectra = {
#         "Ru": pd.to_numeric(df.iloc[:, ru_spectra["Ru"][1]], errors='coerce').dropna().values,
#         "RuO": pd.to_numeric(df.iloc[:, ru_spectra["RuO"][1]], errors='coerce').dropna().values
#     }

#     # 2. Baseline correct RuO by subtracting its minimum intensity
#     aligned_spectra["RuO"] = aligned_spectra["RuO"] - np.min(aligned_spectra["RuO"])

#     # 3. Fit background polynomial using the matching target_grid
#     corrected_ru_spectra = {}
#     background_curves = {}

#     for spec_name, intensity in aligned_spectra.items():
#         peaks = ru_peak_ranges.get(spec_name, [])
#         corr_spec, bg_curve = correct_ru_background(
#             energies=target_grid,
#             intensity=intensity,
#             peak_ranges=peaks,
#             deg=5
#         )
#         corrected_ru_spectra[spec_name] = corr_spec
#         background_curves[spec_name] = bg_curve
# #plt.plot(target_grid,aligned_spectra["Ni"])
# output_dir = "C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\corrected_lit_spectra"
# plt.plot(target_grid,corrected_ru_spectra["RuO"],color='orange',label='RuO_corrected')
# plt.plot(target_grid,corrected_ru_spectra["Ru"],color='blue',label='Ru_corrected')
# plt.plot(target_grid,background_curves["RuO"],'--',color='orange',label='RUO_background')
# plt.plot(target_grid,background_curves["Ru"],'--',color='blue',label='Ru_background')
# plt.legend()
# plt.savefig(os.path.join(output_dir,"polynomial_fit_Ru.png"))
# plt.show()