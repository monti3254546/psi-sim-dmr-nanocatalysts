"""
White Line Ratios:
Moritz hat die Kalibration begonnen zu implementieren.
Die L2+L3 Peak-Struktur werden White Lines genannt.
Ratios der Integrale bilden.

Ergänzt & Leistung verbessert mit Gemini.
(Stand: 01.12.2026)
"""
import os
import numpy as np
import os
import tifffile as tiff
import scipy as sp
import matplotlib.pyplot as plt
import pandas as pd

# user
username = 'Tim'    # 'Moritz' or 'Tim'


# -------------------- #
#  REFERENCE & EXPERIMENTAL DATA IMPORT
# -------------------- #

if username == 'Moritz':
    referencePath = "/Users/moritz/Library/Mobile Documents/com~apple~CloudDocs/Studium/Semester 5/Schlussprojekt/psi-sim-dmr-nanocatalysts/activeRefs/"

elif username == 'Tim':
    referencePath = "corrected_lit_spectra/"
    # raw string to prevent unicodeescape syntax error
    datapath = r"C:\Users\Tim Elsener ETHZ\OneDrive\Dokumente\04_Studium\2_Vorlesungen\Projekte & Praktika\PSI-Projekt (Sem5)\Datenexport OneDrive Moritz 11.11.2026"
    datafolders = [
        name for name in os.listdir(datapath)
        if os.path.isdir(os.path.join(datapath, name))
    ]


def load_element_references(csv_filename, folder=referencePath):
    """
    Loads reference spectra from a semicolon-delimited CSV where column 0
    is Energy (eV) and columns 1..N are individual reference spectra.
    """
    csv_path = os.path.join(folder, csv_filename)
    df = pd.read_csv(csv_path, delimiter=";")

    ref_energies = []
    refs = []
    ref_names = []

    for col_idx in range(1, df.shape[1]):
        pair_df = df.iloc[:, [0, col_idx]].dropna()
        energies = pair_df.iloc[:, 0].to_numpy(dtype=float)
        spec = pair_df.iloc[:, 1].to_numpy(dtype=float)

        # Ensure ascending energy order for integration
        sort_idx = np.argsort(energies)
        energies = energies[sort_idx]
        spec = spec[sort_idx]

        # Normalise to [0, 1]
        spec = spec - np.min(spec)
        max_val = np.max(spec)
        if max_val > 0:
            spec = spec / max_val

        ref_energies.append(energies)
        refs.append(spec)
        ref_names.append(str(df.columns[col_idx]).strip())

    return ref_energies, refs, ref_names


ni_energies, ni_refs, ni_names = load_element_references("Ni.csv")
ru_energies, ru_refs, ru_names = load_element_references("Ru.csv")


# -------------------- #
# CALCULATING REFERENCE WLRs
# -------------------- #

# Separation energies: divide spectra into L3 (LHS) and L2 (RHS) halves
sepE_ni = 864 + 14  # systematic experimental shift of ~14 eV
sepE_ru = 479 + 4

sepE_ref_ni = sepE_ni - 14  # 864 eV for literature references
sepE_ref_ru = sepE_ru - 4  # 479 eV for literature references


def calculate_wlrs(ref_energies_list, refs_list, sep_energy):
    """Computes White Line Ratio (LHS integral / RHS integral) for each spectrum."""
    wlrs = []
    for energies, spec in zip(ref_energies_list, refs_list):
        lhs_mask = energies < sep_energy
        rhs_mask = energies > sep_energy

        edge_lhs = sp.integrate.trapezoid(spec[lhs_mask], energies[lhs_mask])
        edge_rhs = sp.integrate.trapezoid(spec[rhs_mask], energies[rhs_mask])
        wlrs.append(edge_lhs / edge_rhs)
    return wlrs


ni_wlrs = calculate_wlrs(ni_energies, ni_refs, sepE_ref_ni)
ru_wlrs = calculate_wlrs(ru_energies, ru_refs, sepE_ref_ru)


# -------------------- #
# PLOTTING SPECTRA & WLRs (2x2 SUBPLOT)
# -------------------- #

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

r = ni_refs
n = ni_names
w = ni_wlrs

rearranged_ni_refs = [r[0], r[2], r[1]]
rearranged_ni_names = [n[0], n[2], n[1]]
rearranged_ni_wlrs = [w[0], w[2], w[1]]

datasets = [
    ("Ni", ni_energies, rearranged_ni_refs, rearranged_ni_names, sepE_ref_ni, rearranged_ni_wlrs, axes[0, 0], axes[1, 0]),
    ("Ru", ru_energies, ru_refs, ru_names, sepE_ref_ru, ru_wlrs, axes[0, 1], axes[1, 1]),
]

for element, energies_list, refs_list, names_list, sepE_ref, wlrs_list, ax_spec, ax_wlr in datasets:
    # Top row: Reference spectra
    colors = []
    for energies, spec, name in zip(energies_list, refs_list, names_list):
        (line,) = ax_spec.plot(energies, spec, label=name)
        colors.append(line.get_color())

    ax_spec.axvline(x=sepE_ref, color='r', linestyle='--', label='Seperation Energy')
    ax_spec.set_xlabel('Energy in eV')
    ax_spec.set_ylabel('Intensity (arbitrary units)')
    ax_spec.set_title(f'{element} Reference Spectra')
    ax_spec.legend()
    ax_spec.grid(True)

    # Bottom row: Reference WLRs scatter plot
    ax_wlr.scatter(names_list, wlrs_list, c=colors, s=80, zorder=3)
    for name, wlr in zip(names_list, wlrs_list):
        ax_wlr.annotate(
            f'{wlr:.2f}',
            (name, wlr),
            textcoords="offset points",
            xytext=(0, 8),
            ha='center',
            fontsize=9,
        )

    ax_wlr.set_xlabel(f'{element} Reference Species')
    ax_wlr.set_ylabel('White line ratio (L3/L2)')
    ax_wlr.set_title(f'{element} Reference WLRs (sepE = {sepE_ref} eV)')
    ax_wlr.margins(x=0.25, y=0.2)
    ax_wlr.grid(True)

plt.tight_layout()
os.makedirs('WLR_images', exist_ok=True)
plt.savefig(os.path.join('WLR_images', 'Reference_spectra_and_WLRs.png'), dpi=200)
plt.show()


sepE = sepE_ni

# -------------------- #
# PROCESSING EXPERIMENTAL DATA
# -------------------- #

# Distinct colormaps for Ni and Ru
cmap_ni = "viridis"
cmap_ru = "plasma"

# Separate storage for final overview multiplots
# Each entry: [wlr_map, vmin, vmax, str(sample_id)]
wlr_maps_ni = []
wlr_maps_ru = []

percentile_low = 5
percentile_high = 95

for i in range(len(datafolders)):   # all folders, e.g. "20260918_1750_AbsortionSpectrum"
    sample_id = str(datafolders[i][9:13])
    print(f'\n\nProcessing experiment {sample_id}...')

    try:
        path = os.path.join(datapath, datafolders[i])
        tiffpath = os.path.join(path, "background-corrected")

        # Filter for valid, non-hidden TIFF files immediately
        datafiles = sorted([
            f for f in os.listdir(tiffpath)
            if not f.startswith(".") and f.lower().endswith((".tif", ".tiff"))
        ])
    except FileNotFoundError:
        print("no drift correction yet, continuing")
        continue

    if len(datafiles) < 5:
        print("scan aborted, continuing")
        continue

    data = [
        tiff.imread(os.path.join(tiffpath, filename)).astype(float)
        for filename in datafiles
    ]
 
    data_corr = np.array(data)
    energies = np.loadtxt(os.path.join(path, "scan_1.txt"), delimiter=";", skiprows=1, usecols=0)

    # debugging: finding out why some folders are causing errors
    if len(energies) != data_corr.shape[0]:
        print(f"MISMATCH in {sample_id}: {data_corr.shape[0]} TIFFs vs {len(energies)} rows in scan_1.txt")
        print(f"  First / last TIFF: {datafiles[0]}  ...  {datafiles[-1]}")
        with open(os.path.join(path, "scan_1.txt"), "r") as f:
            header = f.readline().strip()
            first_row = f.readline().strip()
        print(f"  scan_1.txt header:    {header}")
        print(f"  scan_1.txt first row: {first_row}")
        continue

    # Detect whether the datacube is a Ni (~850–890 eV) or Ru (~460–495 eV) spectrum
    is_ni = np.median(energies) > 600
    if is_ni:
        element = "Ni"
        sepE = sepE_ni
        cmap = cmap_ni
    else:
        element = "Ru"
        sepE = sepE_ru
        cmap = cmap_ru

    print(f'Detected {element} spectrum (range: {energies.min():.1f}–{energies.max():.1f} eV, sepE = {sepE} eV)')

    # -------------------- #
    #   CALCULATING WLRs
    # -------------------- #

    total_signal = np.nansum(data_corr, axis=0)
    sample_mask = total_signal > (0.1 * np.nanmax(total_signal))

    edge3_map = np.nansum(data_corr[energies < sepE, :, :], axis=0)  # Riemann Sum
    edge2_map = np.nansum(data_corr[energies > sepE, :, :], axis=0)  # Riemann Sum

    # Gemini's valid mask
    valid = (
        sample_mask
        & (edge2_map > 0)   # prior, we had: "& (edge2_map > 0.10 * np.nanmax(edge2_map))"
    )

    # valid mask that's more like Samuel's
    #valid = (edge2_map > 0.10 * np.nanmax(edge2_map))
    

    wlr_map = np.full(edge3_map.shape, np.nan, dtype=float)
    wlr_map[valid] = edge3_map[valid] / edge2_map[valid]
    #wlr_map = edge3_map / edge2_map
    #wlr_map = np.log(np.clip(wlr_map, 0, None))

    # 3-map comparison subplot: WLR (L3/L2), L3 integral, L2 integral
    fig = plt.figure(figsize=(21, 7))

    wlr_vmin, wlr_vmax = np.nanpercentile(wlr_map, [percentile_low, percentile_high])
    plt.subplot(1, 3, 1)
    plt.imshow(wlr_map, vmin=wlr_vmin, vmax=wlr_vmax, cmap=cmap)
    plt.colorbar()
    plt.axis('off')
    plt.title('White Line Ratio (L3/L2)')

    e3_vmin, e3_vmax = np.nanpercentile(edge3_map, [percentile_low, percentile_high])
    plt.subplot(1, 3, 2)
    plt.imshow(edge3_map, vmin=e3_vmin, vmax=e3_vmax, cmap=cmap)
    plt.colorbar()
    plt.axis('off')
    plt.title('L3 integral')

    e2_vmin, e2_vmax = np.nanpercentile(edge2_map, [percentile_low, percentile_high])
    plt.subplot(1, 3, 3)
    plt.imshow(edge2_map, vmin=e2_vmin, vmax=e2_vmax, cmap=cmap)
    plt.colorbar()
    plt.axis('off')
    plt.title('L2 integral')

    plt.suptitle(f'Comparing WLR to L3 and L2 maps ({element}, Nr. {sample_id})')
    plt.tight_layout()
    plt.savefig(os.path.join('WLR_images', f'{sample_id}_{element}_WLR_L3_L2_comparison.png'))
    plt.close()

    # Append WLR map to the corresponding element list
    entry = [wlr_map, wlr_vmin, wlr_vmax, str(sample_id)]
    if is_ni:
        wlr_maps_ni.append(entry)
    else:
        wlr_maps_ru.append(entry)


# -------------------- #
# OVERVIEW MULTIPLOTS (Ni & Ru SEPARATELY)
# -------------------- #

print(f'\nProcessed WLR maps — Ni: {len(wlr_maps_ni)}, Ru: {len(wlr_maps_ru)}')


def save_wlr_multiplot(wlr_maps, element, cmap, filename, dpi=500):
    if not wlr_maps:
        print(f'No {element} WLR maps found; skipping multiplot.')
        return

    n = len(wlr_maps)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, m in zip(axes, wlr_maps):
        im = ax.imshow(m[0], vmin=m[1], vmax=m[2], cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.axis('off')
        ax.set_title(m[3], fontsize=10)

    # Turn off any unused subplot axes in the grid
    for ax in axes[n:]:
        ax.axis('off')

    fig.suptitle(f'All {element} White Line Ratio (WLR) Maps', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join('WLR_images', filename), dpi=dpi, bbox_inches='tight')
    plt.show()
    plt.close(fig)


save_wlr_multiplot(wlr_maps_ni, "Ni", cmap_ni, "All_Ni_WLR_maps.png", dpi=500)
save_wlr_multiplot(wlr_maps_ru, "Ru", cmap_ru, "All_Ru_WLR_maps.png", dpi=500)