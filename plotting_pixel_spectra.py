"""
Plots either single pixel or mean ROI energy spectra

Coded using code snippets from pixel_WLR.py and Gemini.
Tim, 28.11.2026
"""
import numpy as np
import os
import tifffile as tiff
import scipy as sp
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import copy
import pandas as pd



sys_shift = 14  # 14 eV systematic energy shift

referencePath = "activeRefs/"
# raw string to prevent unicodeescape syntax error
datapath = r"C:\Users\Tim Elsener ETHZ\OneDrive\Dokumente\04_Studium\2_Vorlesungen\Projekte & Praktika\PSI-Projekt (Sem5)\Datenexport OneDrive Moritz 11.11.2026"
datafolders = [
        name for name in os.listdir(datapath)
        if os.path.isdir(os.path.join(datapath, name))
    ]

# extracting reference file data
reffiles = sorted(os.listdir(referencePath))

# importing CTM4XAS reference data from 'activeRefs' folder
run = "ni"
refs = []           # intensities
ref_energies = []   # energies
ref_names = []      # names
for i in reffiles:
    if i.endswith(".txt") and run in i: # only 'ru' or 'ni' .txt files
        #print(i)
        ref = np.loadtxt(
            os.path.join(referencePath, i),
            delimiter=",",
            skiprows=0
        )

        ref_energies.append(np.array(ref[:, 0]))
        refAppend = ref[:, 1]   #spectra
        refAppend -= np.min(refAppend)  # set minimum value to zero
        refAppend = np.array(refAppend)
        refs.append(refAppend / np.max(refAppend))  # normalise by maximum value
        ref_names.append(i)

# Load the single CSV file containing all 3 spectra
csv_path = os.path.join(referencePath, "Reference_EELS_spectra.csv")
df = pd.read_csv(csv_path, delimiter=";")

num_cols = df.shape[1]  # number of columns

# Loop over each spectrum pair (Cols 0&1, 2&3, 4&5)  for ni in "Reference_EELS_spectra.csv"
for i in range(2, num_cols - 1, 2):
    pair_data = df.iloc[:, [i, i+1]].dropna().to_numpy()
    
    ref_energies.append(np.array(pair_data[:, 0]))
    
    refAppend = pair_data[:, 1]  # spectra
    refAppend -= np.min(refAppend) # set minimum value to zero
    refAppend = np.array(refAppend)
    refs.append(refAppend / np.max(refAppend))  # normalise by maximum value
    
    ref_names.append(df.columns[i+1])  # Uses column name as label



# -------------------- #
# CALCULATING REFERENCE WLRs
# -------------------- #
#DONE: understand what this does & in what formats it is saved

# separation energies: divide the data spectra in two halves for separate integration later
sepE_ni = 864  # we have a systematic energy shift of about 14 eV.
sepE_ru = 479  # dito

sepE = sepE_ni if run == "ni" else sepE_ru
sepE_ref = sepE
#lines = [(852, 864), (870, 877)]    # old conditions?
lines = [(463.5, 471.5), (485.5, 492.5), (864, 872), (882, 887)]

plt.figure(figsize=(10, 7))


def eels_atan_fit(x, a, c, e):
    return a*np.arctan((x - 855)) + c * np.arctan((x - 872)) + e

for i in range(len(refs)):  # 'refs' is a list containing the reference spectra's intensities
    energies = ref_energies[i]
    mask = np.ones_like(energies, dtype=bool)


    for low, high in lines:
        mask &= ~((energies >= low) & (energies <= high))
    popt, pcov = sp.optimize.curve_fit(eels_atan_fit, energies[mask], refs[i][mask])
    if i < 2:
        refs[i] -= eels_atan_fit(energies, *popt)
        # normalising
        refs[i] -= np.min(refs[i])
        refs[i] /= np.max(refs[i])
        plt.plot(energies, refs[i], label=ref_names[i])
    else:
        plt.plot(energies, refs[i], label=ref_names[i])
    #plt.plot(energies, eels_atan_fit(energies, *popt))
    #plt.plot(energies, refs[i])

#plt.axvline(x=sepE_ref, color='r', linestyle='--', label='Seperation Energy')
plt.xlabel('Energy in eV')
plt.ylabel('Intensity (arbitrary units)')
plt.legend()
plt.grid()
plt.title('Reference spectrum')
print('\nPlotted reference spectra.')
plt.savefig(f'Presentation_images\\Reference spectra', dpi=200)
plt.show()


# -------------------- #
# Selecting experiment number and ROI to extract the energy spectrum
# -------------------- #

exp_id = "1751"             # 4-digit experiment ID from folder name (e.g. '20260918_1750_...')
subfolder = "background-corrected"
normalize_keithley = False   # Set to False if your exported TIFFs are already normalized

# ROI bounds in pixel coordinates (slice uses data[:, y_min:y_max, x_min:x_max])
x_min, x_max = 245, 246
y_min, y_max = 249, 250

# 1. Find the matching experiment folder
matching_folders = [
    f for f in datafolders
    if len(f) >= 13 and f[9:13] == str(exp_id)
]
if not matching_folders:
    raise FileNotFoundError(f"No folder found for experiment ID '{exp_id}' in {datapath}")

exp_path = os.path.join(datapath, matching_folders[0])
tiff_path = os.path.join(exp_path, subfolder)

# 2. Load the TIFF stack -> shape: (N_energies, Height, Width)
tiff_files = sorted(
    f for f in os.listdir(tiff_path)
    if f.lower().endswith((".tif", ".tiff"))
)
if not tiff_files:
    raise FileNotFoundError(f"No TIFF files found in {tiff_path}")

if len(tiff_files) == 1:
    data = tiff.imread(os.path.join(tiff_path, tiff_files[0])).astype(float)
else:
    data = np.array([
        tiff.imread(os.path.join(tiff_path, f)).astype(float)
        for f in tiff_files
    ])

# 3. Load energy axis (and Keithley beam current) from scan_1.txt
scan_file = os.path.join(exp_path, "scan_1.txt")
energies = np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=0)
keithley = np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=4)


energies -= sys_shift


if len(energies) != data.shape[0]:
    raise ValueError(
        f"Energy axis length ({len(energies)}) does not match TIFF stack slices ({data.shape[0]}). "
        "Check whether this stack was already trimmed with cut_regions."
    )

if normalize_keithley:
    data = data / keithley[:, None, None]

# 4. Extract ROI and calculate mean (and std) energy spectrum
roi_stack = data[:, y_min:y_max, x_min:x_max]
roi_mean_spec = np.mean(roi_stack, axis=(1, 2))
roi_std_spec = np.std(roi_stack, axis=(1, 2))

# Optional: shift energy by -14 eV and normalize to [0, 1] to overlay on reference spectra
# energies_shifted = energies - 14
# roi_norm = (roi_mean_spec - np.min(roi_mean_spec)) / (np.max(roi_mean_spec) - np.min(roi_mean_spec))

# 5. Plot 2D spatial overview with ROI box alongside the mean ROI spectrum
fig, (ax_img, ax_spec) = plt.subplots(1, 2, figsize=(12, 5))

# Left panel: 2D average image with ROI rectangle
overview_img = np.mean(data, axis=0)
im = ax_img.imshow(overview_img, cmap="viridis")
roi_rect = Rectangle(
    (x_min, y_min),
    x_max - x_min,
    y_max - y_min,
    linewidth=2,
    edgecolor="red",
    facecolor="none"
)
ax_img.add_patch(roi_rect)
ax_img.set_title(f"{exp_id} with ROI")
ax_img.set_xlabel("X (pixels)")
ax_img.set_ylabel("Y (pixels)")
fig.colorbar(im, ax=ax_img, fraction=0.046, pad=0.04)

# Right panel: Mean energy spectrum over the ROI
ax_spec.plot(
    energies,
    roi_mean_spec,
    color="orange",
    label=f"Pixel (x={x_min}, y={y_min})"
)
"""
ax_spec.fill_between(
    energies,
    roi_mean_spec - roi_std_spec,
    roi_mean_spec + roi_std_spec,
    color="navy",
    alpha=0.2,
    label="±1 std"
)
"""
ax_spec.axvline(x=sepE, color="r", linestyle="--", label="Separation Energy")
ax_spec.set_xlabel("Energy in eV")
ax_spec.set_ylabel("Intensity (arbitrary units)")
ax_spec.set_title(f"Pixel Spectrum")
ax_spec.grid(True)
ax_spec.legend()

plt.tight_layout()
os.makedirs("Presentation_images", exist_ok=True)
plt.savefig(os.path.join("Presentation_images", f"{exp_id}_ROI_spectrum.png"), dpi=200)
plt.show()


# single pixel spectrum
plt.figure(figsize=(10, 7))
plt.plot(energies, roi_mean_spec, color="orange", label=f"Pixel on particle; (x={x_min}, y={y_min})")
plt.xlabel('Energy in eV')
plt.ylabel('Intensity (arbitrary units)')
plt.legend()
plt.grid()
plt.title(f'Single Pixel Spectrum, Nr. {exp_id}')
plt.savefig(f'Presentation_images\\{exp_id}_ROI_spectrum single pixel.png', dpi=200)
plt.show()


"""
# compare singel pixel spectrum to reference spectrum
fig = plt.figure(figsize=(10, 10))

plt.subplot(2, 1, 1)  # rows, columns, position
plt.imshow(wlr_map, vmin=vmin, vmax=vmax, cmap="viridis")
plt.colorbar()
plt.axis('off')  # Hide the axis labels
plt.title(f'White Line Ratio (L3/L2)')
"""