from matplotlib import lines
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
import scipy.ndimage
import scipy.optimize as sp_opt
import os
import tifffile as tiff
import scipy as sp
import matplotlib.pyplot as plt

## Load literture spectra

element='Ni'
only_first_peak=True
lit_datapath=os.path.join("C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\corrected_lit_spectra",f'{element}.csv')
spectra=pd.read_csv(lit_datapath,sep=';',header=0)
target_grid=spectra.iloc[:,0].to_numpy()
corrected_spectra={col: spectra[col].to_numpy() for col in spectra.columns[1:]}

ru_peak_ranges = {
    "Ru":  {"edge3": (458.5, 469.5), "edge2": (480.5, 491.5)}, #M3
    "RuO": {"edge3": (458.5, 471.5), "edge2": (481.0, 492.5)}, #M2
}
ni_peak_ranges = {
    "edge3": (849.5, 858.0),  # L3 (2p3/2)
    "edge2": (866.5, 875.0),  # L2 (2p1/2)
}

# 1. Apply beamline shift to reference grid
#For Ru: find averaged ru peak
# averaged_ru_m3_peak=(target_grid[(np.argmax(corrected_spectra["Ru"])).flatten()]+target_grid[(np.argmax(corrected_spectra["RuO"])).flatten()])/2#find energy which corresponds to the medium of both max. peaks for calculating the energy shift
# print(averaged_ru_m3_peak)
if element=='Ru':
    #Averaged M3 value from literature is 462.9472 eV
    energy_shift=4 #ev shift for ruthenium from measured spectra; empirially obtained, based on 1790, 1777, 1776, 1775
else:
    energy_shift=14 #ev shift for nickel from measured spectra
shifted_ref_grid = target_grid + energy_shift

# 3. Define peak region windows (in shifted eV)
def shift_range(bounds,shift):
    return(bounds[0]+shift,bounds[1]+shift)
#For Ni
if element == "Ni":
  l3_shifted = shift_range(ni_peak_ranges["edge3"], energy_shift)
  l2_shifted = shift_range(ni_peak_ranges["edge2"], energy_shift)

  energy_peaks_range = [l3_shifted] if only_first_peak else [l3_shifted, l2_shifted]
    
#For Ru
elif element=='Ru':
    # Combine min start and max end across both "Ru" and "RuO"
  m3_combined = (
      min(v["edge3"][0] for v in ru_peak_ranges.values()),
      max(v["edge3"][1] for v in ru_peak_ranges.values()),
  )
  m2_combined = (
      min(v["edge2"][0] for v in ru_peak_ranges.values()),
      max(v["edge2"][1] for v in ru_peak_ranges.values()),
  )

  m3_shifted = shift_range(m3_combined, energy_shift)
  m2_shifted = shift_range(m2_combined, energy_shift)

  energy_peaks_range = [m3_shifted] if only_first_peak else [m3_shifted, m2_shifted]
    

## Load experimental TIFF data and perform pixel-wise LCF using the aligned reference spectra
# --- STEP 1: LOAD RAW EXPERIMENTAL DATA ---

datapath = r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real"
# datafolders = [
#     name for name in os.listdir(datapath)
#     if os.path.isdir(os.path.join(datapath, name))
# ]

#print(f"Found {len(datafolders)} data folders in {datapath}")
#Load single folder
datafolders=os.path.join(datapath, f"20260919_1808_AbsortionSpectrum").split("\\")
# datafolders = [target_folder]
for i in range(len(datafolders)):
    sample_id = datafolders[i][9:13]
    print(sample_id)
    try:
        path = os.path.join(datapath, datafolders[i])
        print(path)
        tiffpath = os.path.join(path, "energy-corrected")
        datafiles = sorted(os.listdir(tiffpath))
    except FileNotFoundError:
        print("no background correction yet, continuing")
        continue
    if len(datafiles) < 5:
        print("scan aborted, continuing")
        continue
    print(f"\nProcessing Sample [{sample_id}] ({len(datafiles)} frames)...")
    data_list = []
    exp_energies = []
    skip_sample=False
    for fname in datafiles:
        if not fname.startswith(".") and (fname.endswith(".tif") or fname.endswith(".tiff")): 
            energy_val = float(fname[-10:-5])#-10:-5 for energy-corrected spectra with python
        else:
            continue
        if element=='Ru':
            if energy_val>750:
                skip_sample=True
                break
        if element=='Ni':
            if energy_val<750:
                skip_sample=True
                break
        img = tiff.imread(os.path.join(tiffpath, fname)).astype(float)
        data_list.append(img)
        exp_energies.append(energy_val)
    if skip_sample:
        continue
    data = np.array(data_list) # Shape: (N_raw_energies, Height, Width)
    # plt.imshow(data[0, :, :], aspect='auto', cmap='viridis')
    # plt.savefig(f"C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\LCF_maps_litspectra\\{sample_id}_raw_data.png", dpi=300)
    exp_energies = np.array(exp_energies)

    # Sort energy and data stacks monotonically by energy
    sort_idx = np.argsort(exp_energies)
    exp_energies = exp_energies[sort_idx]
    data = data[sort_idx, :, :]

    # --- STEP 2: DEFINE FILTER MASK ON RAW EXPERIMENTAL ENERGIES ---
    # # 2. Find overlap boundaries
    overlap_min = max(shifted_ref_grid.min(), exp_energies.min())
    overlap_max = min(shifted_ref_grid.max(), exp_energies.max())
    # for name, intensity in corrected_spectra.items():
    #     plt.plot(shifted_ref_grid, intensity, label=name)
    #     plt.axvline(overlap_min, color='k', linestyle='--', label='Overlap Min')
    #     plt.axvline(overlap_max, color='k', linestyle='--', label='Overlap Max')
    #     plt.legend()
    # plt.show()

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

    ref_names = list(corrected_spectra.keys())
    A_cols = []

    for name in ref_names:
        # Interpolate smooth reference curve directly onto exact measured energy points
        ref_resampled = np.interp(active_exp_energies, shifted_ref_grid, corrected_spectra[name])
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

    if element=='Ni':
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
        #fig.suptitle(f"{sample_id}")
        fig.suptitle(f"1808")
        #im3 needs to be replaced afterwards
        fig.colorbar(im1,ax=ax[0,0],fraction=0.046,pad=0.04)
        fig.colorbar(im2,ax=ax[0,1],fraction=0.046,pad=0.04)
        fig.colorbar(im3,ax=ax[0,2],fraction=0.046,pad=0.04)
        fig.colorbar(im4,ax=ax[1,0],fraction=0.046,pad=0.04)
        fig.colorbar(im5,ax=ax[1,1],fraction=0.046,pad=0.04)
        fig.colorbar(im6,ax=ax[1,2],fraction=0.046,pad=0.04)
        plt.tight_layout()
    elif element == 'Ru':
        k_0 = 0  # coefficient 0: Ru
        k_1 = 1  # coefficient 1: RuO

        # Filter out <5% and >95% of max intensity for each map
        # Ru
        coeffs[k_0, :, :][np.logical_or(
            coeffs[k_0, :, :] < (np.max(coeffs[k_0, :, :]) * 0.05),
            coeffs[k_0, :, :] > (np.max(coeffs[k_0, :, :]) * 0.95)
        )] = 0
        # RuO
        coeffs[k_1, :, :][np.logical_or(
            coeffs[k_1, :, :] < (np.max(coeffs[k_1, :, :]) * 0.05),
            coeffs[k_1, :, :] > (np.max(coeffs[k_1, :, :]) * 0.95)
        )] = 0

        sum_coeff = coeffs[k_0, :, :] + coeffs[k_1, :, :]

        # Compute pixel-wise ratios safely
        ratio_ru = np.divide(coeffs[k_0, :, :], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)
        ratio_ruo = np.divide(coeffs[k_1, :, :], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0)

        # 2x2 plot: filtered coefficients (top row) and relative ratios (bottom row)
        fig, ax = plt.subplots(2, 2, figsize=(8, 6))

        im1 = ax[0, 0].imshow(coeffs[k_0, :, :])
        ax[0, 0].set_title("Ru")

        im2 = ax[0, 1].imshow(coeffs[k_1, :, :])
        ax[0, 1].set_title("RuO")

        im3 = ax[1, 0].imshow(ratio_ru)
        ax[1, 0].set_title("Ru / sum coeff")

        im4 = ax[1, 1].imshow(ratio_ruo)
        ax[1, 1].set_title("RuO / sum coeff")

        fig.suptitle(f"{sample_id}")

        fig.colorbar(im1, ax=ax[0, 0], fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=ax[0, 1], fraction=0.046, pad=0.04)
        fig.colorbar(im3, ax=ax[1, 0], fraction=0.046, pad=0.04)
        fig.colorbar(im4, ax=ax[1, 1], fraction=0.046, pad=0.04)

        plt.tight_layout()

    plt.savefig(f"C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\LCF_results_M3_energy-shift_correction\\1808_coefficient_maps_Ru_M3_peak_e-shift_corrected.png",dpi=300)
    #{sample_id}