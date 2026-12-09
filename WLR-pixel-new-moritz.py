"""
Edge-safe artifact filtering, element-specific illumination flattening
(full-FOV off-resonance beam flattening for Ru; unchanged spline-substrate
flattening for Ni), natural smoothing-spline spectral background subtraction,
and 2x2 White Line Ratio (WLR) summary plots.
"""
import glob
import os
import shutil
import numpy as np
import scipy.ndimage as ndi
import scipy.signal as signal
import tifffile as tiff
import matplotlib.pyplot as plt

user = "Tim"        # Tim or Moritz

# Compatibility for NumPy 1.x and 2.x
trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))

# --- CONFIGURATION ---
if user == "Moritz":
    DATAPATH = "/Users/moritz/Library/Mobile Documents/com~apple~CloudDocs/Studium/Semester 5/Schlussprojekt/20260918_Ni_Ru_AbsorptionSpectrum v5-real/"
    OUT_DIR = os.path.join(DATAPATH, "WLR_maps_new_moritz")

else:   # Tim
    DATAPATH = r"C:\Users\Tim Elsener ETHZ\OneDrive\Dokumente\04_Studium\2_Vorlesungen\Projekte & Praktika\PSI-Projekt (Sem5)\Datenexport OneDrive Moritz 11.11.2026"
    OUT_DIR = os.path.join(DATAPATH, "WLR_maps_new_tim")

# Toggle which element(s) to process: "Ru", "Ni", or "all"
PROCESS_MODE = "Ni"

# Raw measured peak regions to exclude from the spectral background fit
# (Ni L2 raw upper bound set to 889.0 eV -> 875.0 eV calibrated)
RAW_LINES = [(463.5, 471.5), (485.5, 492.5), (864.0, 872.0), (882.0, 889.0)]

# Sample-specific trimming and glitch-patching rules (in raw measured eV)
CUT_REGIONS = {
    1776: [("above", 490)],
    1792: [("below", 852), ("above", 891)],
    1768: [("above", 889)],
    1780: [("above", 889)],
    1761: [("between", 474, 479)],
    1787: [("between", 869.2, 872)],
    1781: [("point", 866.8)],
    1756: [("between", 867.8, 868.8)],
    1782: [("point", 863)],
}

# Calibrated integration windows (after subtracting 14 eV for Ni, 4 eV for Ru)
EDGE_CONFIG = {
    "Ni": {
        "shift": 14.0,
        "edge_name": "Ni L2,3",
        "L3": (850.0, 858.0),   # 864.0 - 872.0 eV raw
        "L2": (868.0, 875.0),   # 882.0 - 889.0 eV raw
        "labels": ("Ni L3", "Ni L2", "Ni WLR (L3 / L2)"),
        "l3_snr": 3.5,
        "tot_snr": 3.5,
        "dilate_radius": 2,
        "ratio_smooth_sigma": 1.0,
    },
    "Ru": {
        "shift": 4.0,
        "edge_name": "Ru M2,3",
        "L3": (459.5, 467.5),   # 463.5 - 471.5 eV raw
        "L2": (481.5, 488.5),   # 485.5 - 492.5 eV raw
        "labels": ("Ru M3", "Ru M2", "Ru WLR (M3 / M2)"),
        "off_edge_margin": 2.5,     # eV margin outside M3/M2 for off-resonance beam frames
        "ratio_smooth_sigma": 1.5,  # gentle spatial smoothing for clean M3/M2 film ratios
    },
}

MAP_CMAP = "viridis"
SPECTRAL_SPLINE_LAMBDA = 60.0   # Ni spectral smoothing penalty (unchanged)
RU_SPLINE_LAMBDA = 100.0        # Ru spectral smoothing penalty (suppresses shot-noise ripples)
SPATIAL_SMOOTH_SIGMA = 28.0     # Ni spatial substrate scale (unchanged)
RU_BEAM_SIGMA = 45.0            # Wide spatial scale (px) for Ru bad-beam gradient extraction


def disk_footprint(radius):
    """Create a smooth circular structuring element of given pixel radius."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x ** 2 + y ** 2) <= radius ** 2


def load_datacube(folder_path):
    tiff_dir = os.path.join(folder_path, "drift-correction")
    if not os.path.isdir(tiff_dir):
        return None, None

    files = sorted(
        f for f in os.listdir(tiff_dir)
        if f.endswith((".tif", ".tiff")) and not f.startswith(".")
    )
    if len(files) < 5:
        return None, None

    stack = np.array([
        tiff.imread(os.path.join(tiff_dir, f)).astype(np.float64)
        for f in files
    ])

    scan_file = os.path.join(folder_path, "scan_1.txt")
    energies = np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=0)
    keithley = np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=4)

    # Temporal I0 normalization
    stack /= keithley[:, None, None]
    return stack, energies


def prepare_and_patch(data, energies, sample_id):
    """Apply sample energy cuts, bounded linear gap patching, and internal valid-pixel masking."""
    H, W = data.shape[1], data.shape[2]
    trim_mask = np.ones_like(energies, dtype=bool)
    gap_mask = np.ones_like(energies, dtype=bool)

    for cond in CUT_REGIONS.get(sample_id, []):
        if cond[0] == "above":
            trim_mask &= (energies <= cond[1])
        elif cond[0] == "below":
            trim_mask &= (energies >= cond[1])
        elif cond[0] == "between":
            _, low, high = cond
            gap_mask &= ~((energies >= low) & (energies <= high))
        elif cond[0] == "point":
            gap_mask &= ~np.isclose(energies, cond[1], atol=1e-6)

    energies_trim = energies[trim_mask]
    gap_trim = gap_mask[trim_mask]
    data_trim = data[trim_mask]

    bg_mask = np.ones_like(energies_trim, dtype=bool)
    for low, high in RAW_LINES:
        bg_mask &= ~((energies_trim >= low) & (energies_trim <= high))

    # Bounded linear interpolation across glitch points/gaps (never overshoots at scan ends)
    E = len(energies_trim)
    flat_spec = data_trim.reshape(E, -1).copy()
    invalid_idx = np.where(~gap_trim)[0]
    valid_idx = np.where(gap_trim)[0]

    if len(invalid_idx) > 0 and len(valid_idx) >= 2:
        right_pos = np.clip(np.searchsorted(valid_idx, invalid_idx), 1, len(valid_idx) - 1)
        i0 = valid_idx[right_pos - 1]
        i1 = valid_idx[right_pos]
        denom = np.maximum(energies_trim[i1] - energies_trim[i0], 1e-12)
        t = np.clip((energies_trim[invalid_idx] - energies_trim[i0]) / denom, 0.0, 1.0)
        flat_spec[invalid_idx] = (1.0 - t[:, None]) * flat_spec[i0] + t[:, None] * flat_spec[i1]

    data_patched = flat_spec.reshape(E, H, W)

    # Internal mask for dead columns and Fiji drift-correction border slivers
    valid_px = ~np.any(data_patched == 0, axis=0)
    valid_px[:, :10] = False
    valid_px = ndi.binary_fill_holes(valid_px)
    valid_px = ndi.binary_erosion(valid_px, iterations=3, border_value=0)

    return data_patched, energies_trim, bg_mask, valid_px


def fit_and_subtract_spline_bg(data_cube, bg_mask, valid_px, lam=SPECTRAL_SPLINE_LAMBDA):
    """
    Vectorized natural smoothing spline (2nd-difference penalized least squares).
    Has zero-curvature natural boundary conditions (linear tangents at scan edges)
    and smooth cubic bridging across peak gaps, completely avoiding edge blow-up.
    """
    E, H, W = data_cube.shape
    if E < 5 or np.sum(bg_mask) < 3:
        return data_cube.copy(), np.zeros_like(data_cube)

    w = bg_mask.astype(np.float64)
    d2 = np.diff(np.eye(E), n=2, axis=0)
    system_mat = np.diag(w) + lam * (d2.T @ d2)

    flat_spec = data_cube.reshape(E, -1)
    bg_flat = np.linalg.solve(system_mat, w[:, None] * flat_spec)
    bg_cube = bg_flat.reshape(E, H, W)

    data_corr = data_cube - bg_cube
    data_corr[:, ~valid_px] = 0.0
    return data_corr, bg_cube


def convex_substrate_smooth(img, mask, sigma=SPATIAL_SMOOTH_SIGMA):
    """
    Edge-safe 2D smoothing over `mask` using normalized convolution with clamped
    borders (`mode='nearest'`). Strictly bounded within masked min/max.
    """
    weights = mask.astype(np.float64)
    num = ndi.gaussian_filter(np.where(mask, img, 0.0), sigma=sigma, mode="nearest")
    den = ndi.gaussian_filter(weights, sigma=sigma, mode="nearest")

    has_support = den >= 0.05
    smoothed = np.where(has_support, num / np.maximum(den, 1e-12), np.nan)

    missing = ~has_support
    if np.any(missing) and np.any(has_support):
        _, idx = ndi.distance_transform_edt(missing, return_indices=True)
        smoothed = smoothed[tuple(idx)]
        smoothed = ndi.gaussian_filter(smoothed, sigma=max(sigma * 0.5, 3.0), mode="nearest")

    return smoothed


# ==============================================================================
# NI PIPELINE (COMPLETELY UNCHANGED)
# ==============================================================================

def separate_substrate_mask_ni(bg_cube, prelim_corr, energies_cal, valid_px, cfg):
    """Isolate clean bare substrate by rejecting bright particles and dark shadows/grid markers."""
    l3_mask = (energies_cal >= cfg["L3"][0]) & (energies_cal <= cfg["L3"][1])
    l2_mask = (energies_cal >= cfg["L2"][0]) & (energies_cal <= cfg["L2"][1])

    total_wl = (
        trapezoid(prelim_corr[l3_mask], energies_cal[l3_mask], axis=0)
        + trapezoid(prelim_corr[l2_mask], energies_cal[l2_mask], axis=0)
    )
    bg_mean = np.mean(bg_cube, axis=0)

    sub_mask = valid_px.copy()
    for _ in range(4):
        bg_smooth = convex_substrate_smooth(bg_mean, sub_mask, sigma=SPATIAL_SMOOTH_SIGMA)
        bg_res = bg_mean - bg_smooth
        b_vals = bg_res[sub_mask]
        b_med = np.median(b_vals)
        b_mad = 1.4826 * np.median(np.abs(b_vals - b_med))

        wl_smooth = convex_substrate_smooth(total_wl, sub_mask, sigma=SPATIAL_SMOOTH_SIGMA)
        wl_res = total_wl - wl_smooth
        w_vals = wl_res[sub_mask]
        w_med = np.median(w_vals)
        w_mad = 1.4826 * np.median(np.abs(w_vals - w_med))

        outliers = (
            (np.abs(bg_res - b_med) > 2.2 * b_mad)
            | (np.abs(wl_res - w_med) > 2.5 * w_mad)
        )
        exclude = ndi.binary_dilation(outliers, structure=disk_footprint(3))
        candidate = valid_px & (~exclude)
        if np.sum(candidate) < 0.20 * np.sum(valid_px):
            break
        sub_mask = candidate

    bg_env = convex_substrate_smooth(bg_mean, sub_mask, sigma=SPATIAL_SMOOTH_SIGMA)
    dark_defect = valid_px & (bg_mean < 0.72 * bg_env)
    not_dark_defect = valid_px & (~ndi.binary_dilation(dark_defect, structure=disk_footprint(2)))

    return sub_mask, not_dark_defect


def flatfield_per_frame_ni(data_patched, bg_cube, valid_px, substrate_mask):
    """Ni flat-fielding: derive spatial illumination from spectral continuum background."""
    E = data_patched.shape[0]
    beam_stack = np.empty_like(data_patched, dtype=np.float64)
    for e in range(E):
        beam_stack[e] = convex_substrate_smooth(
            bg_cube[e], substrate_mask, sigma=SPATIAL_SMOOTH_SIGMA
        )

    medians = np.median(beam_stack[:, substrate_mask], axis=1)
    medians = np.where(medians > 0, medians, 1.0)
    beam_norm = np.clip(beam_stack / medians[:, None, None], 0.50, 2.0)

    data_flat = data_patched / beam_norm
    data_flat[:, ~valid_px] = 0.0
    return data_flat


def compute_wlr_and_integrals_ni(data_corr, energies_cal, valid_px, substrate_mask, not_dark_defect, cfg):
    """Ni edge integration and particle WLR mapping (unchanged)."""
    l3_mask = (energies_cal >= cfg["L3"][0]) & (energies_cal <= cfg["L3"][1])
    l2_mask = (energies_cal >= cfg["L2"][0]) & (energies_cal <= cfg["L2"][1])

    i_l3_raw = trapezoid(data_corr[l3_mask], energies_cal[l3_mask], axis=0)
    i_l2_raw = trapezoid(data_corr[l2_mask], energies_cal[l2_mask], axis=0)

    i_l3_signed = i_l3_raw - convex_substrate_smooth(i_l3_raw, substrate_mask, sigma=SPATIAL_SMOOTH_SIGMA)
    i_l2_signed = i_l2_raw - convex_substrate_smooth(i_l2_raw, substrate_mask, sigma=SPATIAL_SMOOTH_SIGMA)
    i_l3_signed[~valid_px] = 0.0
    i_l2_signed[~valid_px] = 0.0
    total_signed = i_l3_signed + i_l2_signed

    l3_det = ndi.gaussian_filter(i_l3_signed, sigma=1.2, mode="nearest")
    tot_det = ndi.gaussian_filter(total_signed, sigma=1.2, mode="nearest")

    def robust_sigma(arr):
        v = arr[substrate_mask]
        m = np.median(v)
        return m, 1.4826 * np.median(np.abs(v - m))

    med_l3, sig_l3 = robust_sigma(l3_det)
    med_tot, sig_tot = robust_sigma(tot_det)

    core_mask = (
        not_dark_defect
        & (l3_det > med_l3 + cfg["l3_snr"] * sig_l3)
        & (tot_det > med_tot + cfg["tot_snr"] * sig_tot)
    )

    labeled, num_features = ndi.label(core_mask)
    if num_features > 0:
        counts = np.bincount(labeled.ravel())
        keep = counts >= 4
        keep[0] = False
        clean_cores = keep[labeled]
    else:
        clean_cores = core_mask

    if np.any(clean_cores):
        closed = ndi.binary_closing(clean_cores, structure=disk_footprint(2))
        filled = ndi.binary_fill_holes(closed)
        widened = ndi.binary_dilation(filled, structure=disk_footprint(cfg["dilate_radius"]))
        particle_mask = ndi.binary_fill_holes(widened) & not_dark_defect
    else:
        particle_mask = clean_cores

    i_l3 = np.abs(i_l3_signed)
    i_l2 = np.abs(i_l2_signed)
    i_l3[~valid_px] = 0.0
    i_l2[~valid_px] = 0.0
    total_wl = i_l3 + i_l2

    _, sig_l2 = robust_sigma(i_l2)
    sigma_r = cfg["ratio_smooth_sigma"]
    num_map = ndi.gaussian_filter(i_l3, sigma=sigma_r, mode="nearest") if sigma_r > 0 else i_l3
    den_map = ndi.gaussian_filter(i_l2, sigma=sigma_r, mode="nearest") if sigma_r > 0 else i_l2
    den_safe = np.maximum(den_map, 0.5 * sig_l2)

    wlr_map = np.full(i_l3.shape, np.nan, dtype=np.float32)
    wlr_map[particle_mask] = (num_map[particle_mask] / den_safe[particle_mask]).astype(np.float32)

    return wlr_map, i_l3, i_l2, total_wl, particle_mask


# ==============================================================================
# RU PIPELINE (IMPROVED FOR FULL-FOV COATED FILMS & BAD BEAM GRADIENTS)
# ==============================================================================

def flatfield_per_frame_ru(data_patched, energies_cal, bg_mask, valid_px, cfg):
    """
    Ru flat-fielding for continuous/coated Ru films:
      1. Select frames comfortably outside the M3 and M2 integration windows.
      2. Iteratively reject local dark defects (grid bars, pinholes, scratches)
         and localized bright clumps so only the continuous film informs the
         large-scale beam illumination gradient (`RU_BEAM_SIGMA = 45` px).
      3. Interpolate the smooth illumination fields across the M3/M2 edges.
    """
    E, H, W = data_patched.shape
    margin = cfg.get("off_edge_margin", 2.5)

    def build_off_res_mask(m):
        in_m3 = (energies_cal >= cfg["L3"][0] - m) & (energies_cal <= cfg["L3"][1] + m)
        in_m2 = (energies_cal >= cfg["L2"][0] - m) & (energies_cal <= cfg["L2"][1] + m)
        return ~(in_m3 | in_m2)

    off_res_mask = build_off_res_mask(margin)
    if np.sum(off_res_mask) < 6:
        off_res_mask = build_off_res_mask(1.0)
    if np.sum(off_res_mask) < 4:
        off_res_mask = bg_mask

    off_idx = np.where(off_res_mask)[0]
    order = np.argsort(energies_cal[off_idx])
    off_idx = off_idx[order]
    e_off = energies_cal[off_idx]

    # Reference off-resonance intensity image to separate continuous film from holes/grid markers
    off_ref = np.median(data_patched[off_idx], axis=0)
    film_mask = valid_px.copy()
    for _ in range(4):
        beam_env = convex_substrate_smooth(off_ref, film_mask, sigma=RU_BEAM_SIGMA)
        rel_dev = (off_ref - beam_env) / np.maximum(beam_env, 1e-12)
        vals = rel_dev[film_mask]
        med = np.median(vals)
        mad = 1.4826 * np.median(np.abs(vals - med))

        # Reject sharp local drops (holes, scratches, "H" grid marker) and extreme thick clumps
        defects = (rel_dev < med - 2.3 * mad) | (rel_dev > med + 3.2 * mad)
        exclude = ndi.binary_dilation(defects, structure=disk_footprint(3))
        candidate = valid_px & (~exclude)
        if np.sum(candidate) < 0.25 * np.sum(valid_px):
            break
        film_mask = candidate

    # Final defect mask so holes/grid bars stay excluded from WLR map and mean spectrum
    beam_env_final = convex_substrate_smooth(off_ref, film_mask, sigma=RU_BEAM_SIGMA)
    dark_defects = valid_px & (off_ref < 0.74 * beam_env_final)
    clean_film_mask = valid_px & (~ndi.binary_dilation(dark_defects, structure=disk_footprint(2)))

    # Compute smooth large-scale beam illumination field on every off-resonance frame
    off_beams = np.empty((len(off_idx), H, W), dtype=np.float64)
    for k, e in enumerate(off_idx):
        off_beams[k] = convex_substrate_smooth(
            data_patched[e], film_mask, sigma=RU_BEAM_SIGMA
        )

    # Interpolate spatial beam distributions across the M3 and M2 integration windows
    if len(off_idx) == 1:
        beam_stack = np.repeat(off_beams, E, axis=0)
    else:
        pos = np.searchsorted(e_off, energies_cal)
        i1 = np.clip(pos, 1, len(e_off) - 1)
        i0 = i1 - 1
        denom = np.maximum(e_off[i1] - e_off[i0], 1e-12)
        alpha = np.clip((energies_cal - e_off[i0]) / denom, 0.0, 1.0)
        beam_stack = (1.0 - alpha[:, None, None]) * off_beams[i0] + alpha[:, None, None] * off_beams[i1]

    medians = np.median(beam_stack[:, film_mask], axis=1)
    medians = np.where(medians > 0, medians, 1.0)
    beam_norm = np.clip(beam_stack / medians[:, None, None], 0.30, 3.0)

    # Exclude severely vignetted dark corners (<35% of median beam) from WLR ratio map
    median_beam_2d = np.median(beam_norm, axis=0)
    clean_film_mask &= (median_beam_2d >= 0.35)

    data_flat = data_patched / beam_norm
    data_flat[:, ~valid_px] = 0.0
    return data_flat, clean_film_mask


def compute_wlr_and_integrals_ru(data_corr, energies_cal, valid_px, clean_film_mask, cfg):
    """
    Ru edge integration for full-FOV coatings: keeps the spectrally background-subtracted
    M3 and M2 film integrals intact (no 2D spatial subtraction that wipes out uniform coatings)
    and maps M3/M2 across all valid coated film regions.
    """
    m3_mask = (energies_cal >= cfg["L3"][0]) & (energies_cal <= cfg["L3"][1])
    m2_mask = (energies_cal >= cfg["L2"][0]) & (energies_cal <= cfg["L2"][1])

    i_m3_raw = trapezoid(data_corr[m3_mask], energies_cal[m3_mask], axis=0)
    i_m2_raw = trapezoid(data_corr[m2_mask], energies_cal[m2_mask], axis=0)
    i_m3_raw[~valid_px] = 0.0
    i_m2_raw[~valid_px] = 0.0

    # Gentle smoothing to suppress single-pixel shot noise in M2 without blurring film features
    sigma_r = cfg["ratio_smooth_sigma"]
    m3_smooth = ndi.gaussian_filter(i_m3_raw, sigma=sigma_r, mode="nearest")
    m2_smooth = ndi.gaussian_filter(i_m2_raw, sigma=sigma_r, mode="nearest")

    # Estimate pixel-level integral noise from spatial high-pass residuals on the film
    m3_noise = 1.4826 * np.median(np.abs((i_m3_raw - m3_smooth)[clean_film_mask]))
    m2_noise = 1.4826 * np.median(np.abs((i_m2_raw - m2_smooth)[clean_film_mask]))

    # Valid Ru coating pixels have positive absorption above noise on both M3 and M2
    raw_ru_mask = (
        clean_film_mask
        & (m3_smooth > max(0.5 * m3_noise, 0.0))
        & (m2_smooth > max(0.5 * m2_noise, 0.0))
    )

    if np.any(raw_ru_mask):
        closed = ndi.binary_closing(raw_ru_mask, structure=disk_footprint(2))
        ru_mask = ndi.binary_fill_holes(closed) & clean_film_mask
    else:
        ru_mask = clean_film_mask

    # Non-negative integral maps via np.abs
    i_m3 = np.abs(i_m3_raw)
    i_m2 = np.abs(i_m2_raw)
    i_m3[~valid_px] = 0.0
    i_m2[~valid_px] = 0.0
    total_wl = i_m3 + i_m2

    num_map = np.abs(m3_smooth)
    den_safe = np.maximum(np.abs(m2_smooth), max(0.5 * m2_noise, 1e-12))

    wlr_map = np.full(i_m3.shape, np.nan, dtype=np.float32)
    wlr_map[ru_mask] = (num_map[ru_mask] / den_safe[ru_mask]).astype(np.float32)

    return wlr_map, i_m3, i_m2, total_wl, ru_mask


# --- MAIN EXECUTION ---
mode = PROCESS_MODE.strip().lower()
if mode not in {"ni", "ru", "all"}:
    raise ValueError(f"Invalid PROCESS_MODE={PROCESS_MODE!r}. Use 'Ni', 'Ru', or 'all'.")

if mode == "all":
    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)
else:
    os.makedirs(OUT_DIR, exist_ok=True)
    target_tag = "Ni" if mode == "ni" else "Ru"
    for old_file in glob.glob(os.path.join(OUT_DIR, f"*_{target_tag}_WLR_2x2.png")):
        os.remove(old_file)

datafolders = sorted([
    name for name in os.listdir(DATAPATH)
    if os.path.isdir(os.path.join(DATAPATH, name)) and name != "WLR_maps_new_moritz"
])

for folder in datafolders:
    try:
        sample_id = int(folder[9:13])
    except ValueError:
        continue

    full_path = os.path.join(DATAPATH, folder)
    data, energies_raw = load_datacube(full_path)

    if data is None:
        print(f"Skipping {sample_id}: missing drift-correction or aborted scan.")
        continue

    data_patched, energies_trim, bg_mask, valid_px = prepare_and_patch(
        data, energies_raw, sample_id
    )

    element = "Ni" if np.mean(energies_trim) > 600 else "Ru"
    if mode != "all" and element.lower() != mode:
        continue

    print(f"Processing sample {sample_id} ({folder}) [{element}]...")
    cfg = EDGE_CONFIG[element]
    energies_cal = energies_trim - cfg["shift"]

    if element == "Ni":
        # Unchanged Ni pipeline
        prelim_corr, prelim_bg = fit_and_subtract_spline_bg(
            data_patched, bg_mask, valid_px, lam=SPECTRAL_SPLINE_LAMBDA
        )
        substrate_mask, not_dark_defect = separate_substrate_mask_ni(
            prelim_bg, prelim_corr, energies_cal, valid_px, cfg
        )
        data_flat_raw = flatfield_per_frame_ni(
            data_patched, prelim_bg, valid_px, substrate_mask
        )
        data_corr, _ = fit_and_subtract_spline_bg(
            data_flat_raw, bg_mask, valid_px, lam=SPECTRAL_SPLINE_LAMBDA
        )
        wlr_map, i_l3, i_l2, total_wl, particle_mask = compute_wlr_and_integrals_ni(
            data_corr, energies_cal, valid_px, substrate_mask, not_dark_defect, cfg
        )
        spec_label_source = "Particle mean"
    else:
        # Improved full-FOV coated Ru pipeline
        data_flat_raw, clean_film_mask = flatfield_per_frame_ru(
            data_patched, energies_cal, bg_mask, valid_px, cfg
        )
        data_corr, _ = fit_and_subtract_spline_bg(
            data_flat_raw, bg_mask, valid_px, lam=RU_SPLINE_LAMBDA
        )
        wlr_map, i_l3, i_l2, total_wl, particle_mask = compute_wlr_and_integrals_ru(
            data_corr, energies_cal, valid_px, clean_film_mask, cfg
        )
        spec_label_source = "Ru film mean"

    # --- 2x2 FINISHED PYPLOT SUMMARY FIGURE ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.8))
    fig.suptitle(
        f"Sample {sample_id} — {cfg['edge_name']} ({element}) White Line Ratio Analysis",
        fontsize=14,
        fontweight="bold",
    )

    # [0, 0] Top-Left: White Line Ratio Map
    ax_wlr = axes[0, 0]
    ax_wlr.set_facecolor("#e6e6e6")
    ax_wlr.imshow(
        total_wl,
        cmap="gray",
        alpha=0.22,
        vmin=0,
        vmax=np.percentile(total_wl[valid_px], 99.5),
    )
    if np.any(particle_mask):
        vmin_wlr = np.nanpercentile(wlr_map, 2)
        vmax_wlr = np.nanpercentile(wlr_map, 96)
        im_wlr = ax_wlr.imshow(wlr_map, cmap=MAP_CMAP, vmin=vmin_wlr, vmax=vmax_wlr)
        plt.colorbar(im_wlr, ax=ax_wlr, fraction=0.046, pad=0.04, label=cfg["labels"][2])
    ax_wlr.set_title(f"Sample {sample_id} — {cfg['labels'][2]} Map")
    ax_wlr.axis("off")

    # [0, 1] Top-Right: Mean Spectrum with Shaded Integral Windows & Areas
    ax_spec = axes[0, 1]
    if np.any(particle_mask):
        mean_spec = np.mean(data_corr[:, particle_mask], axis=1)
        spec_source = spec_label_source
    else:
        mean_spec = np.mean(data_corr[:, valid_px], axis=1)
        spec_source = "FOV mean"

    smooth_spec = signal.savgol_filter(mean_spec, min(11, len(mean_spec) | 1), 3)
    l3_win = (energies_cal >= cfg["L3"][0]) & (energies_cal <= cfg["L3"][1])
    l2_win = (energies_cal >= cfg["L2"][0]) & (energies_cal <= cfg["L2"][1])

    ax_spec.axvspan(*cfg["L3"], color="#1f78b4", alpha=0.12)
    ax_spec.axvspan(*cfg["L2"], color="#33a02c", alpha=0.12)
    ax_spec.fill_between(
        energies_cal[l3_win], 0, smooth_spec[l3_win],
        color="#1f78b4", alpha=0.35, label=f"{cfg['labels'][0]} integral area"
    )
    ax_spec.fill_between(
        energies_cal[l2_win], 0, smooth_spec[l2_win],
        color="#33a02c", alpha=0.35, label=f"{cfg['labels'][1]} integral area"
    )
    ax_spec.plot(energies_cal, mean_spec, color="#7f7f7f", lw=0.9, alpha=0.65, label=f"{element} {spec_source} (raw)")
    ax_spec.plot(energies_cal, smooth_spec, color="#111111", lw=1.8, label=f"{element} smoothed")
    ax_spec.axhline(0, color="k", lw=0.8, ls="--")
    ax_spec.set_xlabel("Calibrated Photon Energy (eV)")
    ax_spec.set_ylabel("Flat-Fielded Intensity (a.u.)")
    ax_spec.set_title(f"Sample {sample_id} — {cfg['edge_name']} Spectrum (-{cfg['shift']:.0f} eV)")
    ax_spec.legend(fontsize=8, loc="upper right")

    # [1, 0] Bottom-Left: L3 (or M3) Integrated Intensity Map
    ax_l3 = axes[1, 0]
    im_l3 = ax_l3.imshow(
        i_l3,
        cmap=MAP_CMAP,
        vmin=0,
        vmax=np.percentile(i_l3[valid_px], 99),
    )
    ax_l3.set_title(f"Sample {sample_id} — {cfg['labels'][0]} Integral Map")
    ax_l3.axis("off")
    plt.colorbar(im_l3, ax=ax_l3, fraction=0.046, pad=0.04, label=f"{cfg['labels'][0]} Integral (a.u.)")

    # [1, 1] Bottom-Right: L2 (or M2) Integrated Intensity Map
    ax_l2 = axes[1, 1]
    im_l2 = ax_l2.imshow(
        i_l2,
        cmap=MAP_CMAP,
        vmin=0,
        vmax=np.percentile(i_l2[valid_px], 99),
    )
    ax_l2.set_title(f"Sample {sample_id} — {cfg['labels'][1]} Integral Map")
    ax_l2.axis("off")
    plt.colorbar(im_l2, ax=ax_l2, fraction=0.046, pad=0.04, label=f"{cfg['labels'][1]} Integral (a.u.)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = os.path.join(OUT_DIR, f"{sample_id}_{element}_WLR_2x2.png")
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  Saved {out_png}")