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

# Plot processed reference spectra on the single unified grid
# plt.figure(figsize=(8, 5))
# for name, intensity in aligned_spectra.items():
#     plt.plot(target_grid, intensity, label=name)
# plt.show()

# plt.xlabel("Energy Loss / Energy (eV)")
# plt.ylabel("Normalized Intensity")
# plt.title("Aligned & Processed Reference Spectra")
# plt.legend()
# plt.tight_layout()
# savepath = "C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\joannaRefs\\aligned_reference_spectra.png"
# plt.savefig(savepath, dpi=300)
# plt.show()

## Load experimental TIFF data and perform pixel-wise LCF using the aligned reference spectra
# --- STEP 1: LOAD RAW EXPERIMENTAL DATA ---

datapath = r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real"
datafolders = [
    name for name in os.listdir(datapath)
    if os.path.isdir(os.path.join(datapath, name))
]
#print(f"Found {len(datafolders)} data folders in {datapath}")

# datafolders = [target_folder]
for i in range(len(datafolders)):
    sample_id = datafolders[i][9:13]
    try:
        path = os.path.join(datapath, datafolders[i])
        tiffpath = os.path.join(path + "/background-corrected/gradient-corrected")
        datafiles = sorted(os.listdir(tiffpath))
    except FileNotFoundError:
        print("no background correction yet, continuing")
        continue
    if len(datafiles) < 5:
        print("scan aborted, continuing")
        continue
    if sample_id!="1779":
        continue
    data_list = []
    exp_energies = []
    print(f"\nProcessing Sample [{sample_id}] ({len(datafiles)} frames)...")

    for fname in datafiles:
        if (fname.endswith(".tif") or fname.endswith(".tiff")):
            img = tiff.imread(os.path.join(tiffpath, fname)).astype(float)
            energy_val = float(fname[-10:-5])
            print(energy_val)
            if energy_val<750:
                continue
            data_list.append(img)
            exp_energies.append(energy_val)

    data = np.array(data_list)           # Shape: (N_raw_energies, Height, Width)
    # plt.imshow(data[0, :, :], aspect='auto', cmap='viridis')
    # plt.savefig(f"C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\LCF_maps_litspectra\\{sample_id}_raw_data.png", dpi=300)
    exp_energies = np.array(exp_energies)

    # Sort energy and data stacks monotonically by energy
    sort_idx = np.argsort(exp_energies)
    exp_energies = exp_energies[sort_idx]
    data = data[sort_idx, :, :]

    # --- STEP 2: DEFINE FILTER MASK ON RAW EXPERIMENTAL ENERGIES ---

    # 1. Apply beamline shift to reference grid
    energy_shift = 14  # eV
    shifted_ref_grid = target_grid + energy_shift
    # 2. Find overlap boundaries
    overlap_min = max(shifted_ref_grid.min(), exp_energies.min())
    overlap_max = min(shifted_ref_grid.max(), exp_energies.max())
    # for name, intensity in aligned_spectra.items():
    #     plt.plot(shifted_ref_grid, intensity, label=name)
    #     plt.axvline(overlap_min, color='k', linestyle='--', label='Overlap Min')
    #     plt.axvline(overlap_max, color='k', linestyle='--', label='Overlap Max')
    #     plt.legend()
    # plt.show()
    # 3. Define peak region windows (in shifted eV)
    #energy_peaks_range = [(864, 875), (882, 887)]#both L3 and L2
    energy_peaks_range=[(864,875)] #only L3 => works much better

    # Build boolean mask directly over your UNTOUCHED experimental energy array
    exp_mask = (exp_energies >= overlap_min) & (exp_energies <= overlap_max)

    peak_mask = np.zeros_like(exp_energies, dtype=bool)
    for low, high in energy_peaks_range:
        peak_mask |= ((exp_energies >= low) & (exp_energies <= high))

    # Final active mask: points that fall in both the reference overlap AND peak windows
    active_mask = exp_mask & peak_mask
    # Extract exact measured energy points used for fitting
    active_exp_energies = exp_energies[active_mask]
    data_active = data[active_mask, :, :]  # Shape: (N_active_points, Height, Width)


    # --- STEP 3: RESAMPLE SMOOTH REFERENCES ONTO MEASURED POINTS ---

    ref_names = list(aligned_spectra.keys())
    A_cols = []

    for name in ref_names:
        # Interpolate smooth reference curve directly onto exact measured energy points
        ref_resampled = np.interp(active_exp_energies, shifted_ref_grid, aligned_spectra[name])
        A_cols.append(ref_resampled)

    # Matrix A shape: (N_active_exp_points, N_references)
    A_matrix = np.column_stack(A_cols)


    # --- STEP 4: SPATIAL PIXEL LCF LOOP ---

    ny, nx = data.shape[1], data.shape[2]
    coeffs = np.zeros((len(ref_names), ny, nx))

    for m in range(ny):
        for n in range(nx):
            # Raw, un-interpolated experimental pixel spectrum
            raw_pixel = data_active[:, m, n]
            
            # Fit NNLS: A_matrix @ coefficients ~ raw_pixel
            coefficients, _ = sp_opt.nnls(A_matrix, raw_pixel)
            coeffs[:, m, n] = coefficients


    k_0=0#coefficient 0
    k_1=1#coefficient 1
    k_2=2#coefficient 2
    #ni
    coeffs[k_0,:,:][np.logical_or(coeffs[k_0,:,:]<(np.max(coeffs[k_0,:,:])*0.05), coeffs[k_0,:,:]>(np.max(coeffs[k_0,:,:])*0.95))]=0
    #nio
    coeffs[k_1,:,:][np.logical_or(coeffs[k_1,:,:]<(np.max(coeffs[k_1,:,:])*0.05), coeffs[k_1,:,:]>(np.max(coeffs[k_1,:,:])*0.95))]=0
    #nioh2
    coeffs[k_2,:,:][np.logical_or(coeffs[k_2,:,:]<(np.max(coeffs[k_2,:,:])*0.05), coeffs[k_2,:,:]>(np.max(coeffs[k_2,:,:])*0.95))]=0

    sum_coeff=coeffs[k_1,:,:]+coeffs[k_2,:,:]+coeffs[k_0,:,:]
    #plotting ratios by dividing through the sum of coefficients from both maps
    #masking based on total signal
    # Check how many pixels have non-zero values in BOTH coefficients simultaneously
    # overlap_pixels = np.zeros([coeffs.shape[1],coeffs.shape[2]])
    # overlap_pixels[:,:][((coeffs[k_1, :, :] > 0) & (coeffs[k_2, :, :] > 0))] = 1
    #ratio_ni = np.divide(coeffs[k_0,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)
    ratio_nio = np.divide(coeffs[k_1,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)
    ratio_nioh2 = np.divide(coeffs[k_2,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)
    ratio_ni=np.divide(coeffs[k_0,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)
    # #plot nonzero nioh2 map
    # for m,n in np.ndindex(coeffs[k_2,:,:].shape):
    #     if coeffs[k_2,:,:][m,n] != 0:
    #         coeffs[k_2,:,:][m,n] = 1


    # plt.imshow(coeffs[k_2,:,:])
    # plt.show()
    #for multiple plots
    fig, ax=plt.subplots(2,3,figsize=(12,4))
    im1=ax[0,0].imshow(coeffs[k_0,:,:])
    ax[0,0].title.set_text(f"Ni")
    im2=ax[0,1].imshow(coeffs[k_1,:,:])
    ax[0,1].title.set_text(f"NiO")
    im3=ax[0,2].imshow(coeffs[k_2,:,:])
    ax[0,2].title.set_text(f"Ni(OH)2")
    im4=ax[1,0].imshow(ratio_ni)
    ax[1,0].title.set_text(f"Ni / sum coeff")
    im5=ax[1,1].imshow(ratio_nio)
    ax[1,1].title.set_text(f"NiO / sum coeff")
    im6=ax[1,2].imshow(ratio_nioh2)
    ax[1,2].title.set_text(f"Ni(OH)2 / sum coeff")
    fig.suptitle(f"{sample_id}")
    #im3 needs to be replaced afterwards
    fig.colorbar(im1,ax=ax[0,0],fraction=0.046,pad=0.04)
    fig.colorbar(im2,ax=ax[0,1],fraction=0.046,pad=0.04)
    fig.colorbar(im3,ax=ax[0,2],fraction=0.046,pad=0.04)
    fig.colorbar(im4,ax=ax[1,0],fraction=0.046,pad=0.04)
    fig.colorbar(im5,ax=ax[1,1],fraction=0.046,pad=0.04)
    fig.colorbar(im6,ax=ax[1,2],fraction=0.046,pad=0.04)
    plt.tight_layout()

    plt.savefig(f"C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\LCF_maps_litspectra\\{sample_id}_coefficient_maps_L3_peak_grad_corrected.png",dpi=300)


#DATA IMPORT
#Data path for Moritz
#datapath = "/Users/moritz/Library/Mobile Documents/com~apple~CloudDocs/Studium/Semester 5/Schlussprojekt/20260918_Ni_Ru_AbsorptionSpectrum v5-real/"
#Data path for Samuel
# datapath= "E:\\20260918_Ni_Ru_AbsorptionSpectrum v5-real\\"
# #Path for new LCF data
# LCF_datapath="C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\LCF_results_new"
# datafolders = [
#     name for name in os.listdir(datapath)
#     if os.path.isdir(os.path.join(datapath, name))
# ]
# Specify your single target folder name here (must exist inside `datapath`)
# target_folder = "E:\\20260918_Ni_Ru_AbsorptionSpectrum v5-real\\20260918_1779_AbsortionSpectrum"  
####REQUIRED AFTERWARDS
# # datafolders = [target_folder]
# for i in range(len(datafolders)):
#     sample_id = datafolders[i][9:13]
#     try:
#         path = os.path.join(datapath, datafolders[i])
#         tiffpath = os.path.join(path + "/background-corrected")
#         datafiles = sorted(os.listdir(tiffpath))
#     except FileNotFoundError:
#         print("no background correction yet, continuing")
#         continue
#     if len(datafiles) < 5:
#         print("scan aborted, continuing")
#         continue

#     data = []
#     energies = []

            
    
#     k_0=0#coefficient 0
#     k_1=1#coefficient 1
#     k_2=2#coefficient 2
#     #ni
#     coeffs[k_0,:,:][coeffs[k_0,:,:]<np.max(coeffs[k_0,:,:])*0.025]=0
#     #nio
#     coeffs[k_1,:,:][coeffs[k_1,:,:]<np.max(coeffs[k_1,:,:])*0.025]=0
#     #nioh2
#     coeffs[k_2,:,:][coeffs[k_2,:,:]<np.max(coeffs[k_2,:,:])*0.025]=0

#     #coeffs[0,:,:][(coeffs[0,:,:] < p10) | (coeffs[0,:,:] > p90)] = 0
#     sum_coeff=coeffs[k_1,:,:]+coeffs[k_2,:,:]+coeffs[k_0,:,:]
#     #would it be required to include coefficient 0 
#     #plotting ratios by dividing through the sum of coefficients from both maps
#     #masking based on total signal
#     # Check how many pixels have non-zero values in BOTH coefficients simultaneously
#     overlap_pixels = np.zeros([coeffs.shape[1],coeffs.shape[2]])
#     overlap_pixels[:,:][((coeffs[k_1, :, :] > 0) & (coeffs[k_2, :, :] > 0))] = 1
#     #ratio_ni = np.divide(coeffs[k_0,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)
#     ratio_nio = np.divide(coeffs[k_1,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)
#     ratio_nioh2 = np.divide(coeffs[k_2,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)

#     # # #For Mac
#     # plt.imsave(LCF_datapath + f"{sample_id}_map_ni2.png", coeffs[0, :, :])
#     # plt.imsave(LCF_datapath + f"{sample_id}_map_ni3.png", coeffs[1, :, :])
#     # plt.imsave(LCF_datapath + f"{sample_id}_map_ni2-3.png", ni_ratio)
#     # #For Windows
    
#     #for multiple plots
#     fig, ax=plt.subplots(2,3,figsize=(12,4))
#     im1=ax[0,0].imshow(coeffs[k_0,:,:])
#     ax[0,0].title.set_text(f"Ni[{k_0+1}+]")
#     im2=ax[0,1].imshow(coeffs[k_1,:,:])
#     ax[0,1].title.set_text(f"Ni[{k_1+1}+]")
#     im3=ax[0,2].imshow(coeffs[k_2,:,:])
#     ax[0,2].title.set_text(f"Ni[{k_2+1}+]")
#     im4=ax[1,0].imshow(ratio_nio)
#     ax[1,0].title.set_text(f"Ni[{k_1+1}+] / coefficients 2,3")
#     im5=ax[1,1].imshow(ratio_nioh2)
#     ax[1,1].title.set_text(f"Ni[{k_2+1}+] / coefficients 2,3")
#     im6=ax[1,2].imshow(overlap_pixels)
#     ax[1,2].title.set_text(f"Overlapping pixels of {k_1+1} and {k_2+1}")
#     fig.suptitle(f"{sample_id}")
#     #im3 needs to be replaced afterwards
#     fig.colorbar(im1,ax=ax[0,0],fraction=0.046,pad=0.04)
#     fig.colorbar(im2,ax=ax[0,1],fraction=0.046,pad=0.04)
#     fig.colorbar(im3,ax=ax[0,2],fraction=0.046,pad=0.04)
#     fig.colorbar(im4,ax=ax[1,0],fraction=0.046,pad=0.04)
#     fig.colorbar(im5,ax=ax[1,1],fraction=0.046,pad=0.04)
#     fig.colorbar(im6,ax=ax[1,2],fraction=0.046,pad=0.04)
#     #for single plot
#     # fig,ax=plt.subplots(figsize=(4,4))
#     # ax.imshow(coeffs[0,:,:])
#     # ax.title.set_text(f"{sample_id} (Ni2+)")
#     # fig.colorbar(ax.imshow(coeffs[0,:,:]),ax=ax,fraction=0.046,pad=0.04)
#     plt.tight_layout()
#     plt.savefig(LCF_datapath + f"\\corrected_maps_n2_n3\\{sample_id}.png",dpi=300)
#     #plt.imsave(LCF_datapath + f"\\mask_setup\\{sample_id}_map_ni2.png", coeffs[0, :, :])
#     # plt.imsave(LCF_datapath + f"\\initial_setup\\{sample_id}_map_ni3.png", coeffs[1, :, :])
#     # plt.imsave(LCF_datapath + f"\\initial_setup\\{sample_id}_map_ni2-3.png", ni_ratio)