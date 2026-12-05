import os
import re
import sys
import time
from pathlib import Path

# Ensure Windows consoles never crash on Unicode characters in logs or labbook notes
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")  # Fast, non-interactive backend for batch rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as sp_opt
import tifffile as tiff


# ========================== CONFIGURATION ==========================
DATAPATH = r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real"
LIT_SPECTRA_DIR = r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\corrected_lit_spectra"
LABBOOK_CSV = r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\E-labbook_synchrotron_2026_09_19 final.csv"
OUTPUT_ROOT = r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\LCF_video_spot4_temp_steps"

MIN_EXP_NUMBER = 1743
TARGET_SPOT = 4
ONLY_FIRST_PEAK = True

# Temperature selection parameters
ISO_PLATEAU_TOL_C = 25.0         # Merge minor readout jitter (e.g., 522/526/518 C or 630/640 C) into one plateau
TEMP_CHANGE_THRESHOLD_C = 100.0  # Trigger a new step when |T - T_prev_selected| > 100 C

# Pixel filtering flags (consistent with reference LCF script)
LOWER_THRESH_FRAC = 0.05         # Zero out pixels < 5% of component max
FILTER_UPPER_95 = True           # Set to False if you do NOT want to zero out > 95% of max

# True: Ni/(Ni+NiO+Ni(OH)2) & NiO/(Ni+NiO+Ni(OH)2); False: Ni/(Ni+NiO) & NiO/(Ni+NiO)
NI_NORMALIZE_BY_ALL_3_SPECIES = True

# Skip scans explicitly marked as aborted/discard in labbook notes (keeps "aborted ,but good")
SKIP_ABORTED_IN_LABBOOK = True

# Display & video timing settings (each frame lasts 2.0 seconds)
PRESSURE_UNIT = "bar"            # Set to "" if you prefer no unit suffix
FRAME_DPI = 200
COLORMAP = "viridis"
BUILD_VIDEO = True
FRAME_DURATION_SEC = 2.0         # 2 seconds per frame
VIDEO_FPS = 2                    # Written at 2 fps (4 identical frames per step = smooth pausing/seeking)
# ===================================================================


RU_PEAK_RANGES = {
    "Ru":  {"edge3": (458.5, 469.5), "edge2": (480.5, 491.5)},
    "RuO": {"edge3": (458.5, 471.5), "edge2": (481.0, 492.5)},
}
NI_PEAK_RANGES = {
    "edge3": (849.5, 858.0),  # L3 (2p3/2)
    "edge2": (866.5, 875.0),  # L2 (2p1/2)
}
ENERGY_SHIFTS = {
    "Ru": 4.0,   # eV shift empirically obtained from measured Ru spectra
    "Ni": 14.0,  # eV shift empirically obtained from measured Ni spectra
}


def log(msg: str):
    """Print immediately without stdout buffering."""
    print(msg, flush=True)


def parse_pressure_value(val) -> float:
    """Parse pressure strings, fixing malformed notations like '2.5E10-5' -> 2.5e-5."""
    if pd.isna(val):
        return 0.0
    s = str(val).strip().replace(",", ".")
    if not s:
        return 0.0
    s = re.sub(r"([+-]?\d*\.?\d+)\s*[eE]10([+-]?\d+)", r"\1e\2", s)
    try:
        return float(s)
    except ValueError:
        log(f"[WARN] Could not parse pressure value '{val}', defaulting to NaN.")
        return np.nan


def format_pressure(val: float, unit: str = PRESSURE_UNIT) -> str:
    """Format pressure cleanly for frame headers."""
    if pd.isna(val):
        return "N/A"
    if val == 0.0:
        return f"0 {unit}".strip()
    return f"{val:.2e} {unit}".strip()


def format_pair_pressure(val_ru: float, val_ni: float, unit: str = PRESSURE_UNIT) -> str:
    """Format gas pressure for a paired (Ru, Ni) state."""
    s_ru = format_pressure(val_ru, unit)
    s_ni = format_pressure(val_ni, unit)
    if s_ru == s_ni:
        return s_ru
    return f"{s_ru} (Ru) / {s_ni} (Ni)"


def format_pair_temperature(t_ru: float, t_ni: float) -> str:
    """Format temperature for a paired (Ru, Ni) state."""
    if np.isclose(t_ru, t_ni):
        return f"{t_ru:g} °C"
    lo, hi = min(t_ru, t_ni), max(t_ru, t_ni)
    return f"{lo:g}–{hi:g} °C"


def load_labbook(csv_path: str, min_exp: int = MIN_EXP_NUMBER) -> dict:
    """Load synchrotron labbook CSV and return metadata keyed by int experiment number."""
    df = pd.read_csv(csv_path, sep=";", header=1, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    spot_col = "spots" if "spots" in df.columns else "spot"
    required_cols = ["experiment number", "temperature (C deg)", "H2", "CH4", "CO2", spot_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected columns in labbook CSV: {missing}")

    extra_note_cols = [c for c in df.columns if c.startswith("Unnamed") or c == "comments"]
    metadata = {}

    for _, row in df.iterrows():
        exp_raw = row["experiment number"]
        if pd.isna(exp_raw) or not str(exp_raw).strip():
            continue
        try:
            exp_num = int(float(str(exp_raw).strip()))
        except ValueError:
            continue

        if exp_num < min_exp:
            continue

        spot_raw = row[spot_col]
        spot_num = None
        if pd.notna(spot_raw):
            m = re.search(r"(\d+)", str(spot_raw))
            if m:
                spot_num = int(m.group(1))

        temp_raw = row["temperature (C deg)"]
        try:
            temp_val = float(str(temp_raw).strip()) if pd.notna(temp_raw) else np.nan
        except ValueError:
            temp_val = np.nan

        all_notes = " | ".join(
            str(row[c]).strip() for c in extra_note_cols if pd.notna(row[c]) and str(row[c]).strip()
        )
        notes_lower = all_notes.lower()
        is_bad_abort = (
            ("discard" in notes_lower)
            or (
                ("abort" in notes_lower or "aborder" in notes_lower)
                and "but good" not in notes_lower
            )
        )

        metadata[exp_num] = {
            "exp_num": exp_num,
            "spot": spot_num,
            "temperature": temp_val,
            "H2": parse_pressure_value(row["H2"]),
            "CH4": parse_pressure_value(row["CH4"]),
            "CO2": parse_pressure_value(row["CO2"]),
            "notes": all_notes,
            "is_bad_abort": is_bad_abort,
        }

    return metadata


def shift_range(bounds: tuple, shift: float) -> tuple:
    return (bounds[0] + shift, bounds[1] + shift)


def load_reference_config(element: str, lit_dir: str, only_first_peak: bool = True) -> dict:
    """Load shifted reference spectra and peak fitting windows for 'Ni' or 'Ru'."""
    lit_path = os.path.join(lit_dir, f"{element}.csv")
    spectra = pd.read_csv(lit_path, sep=";", header=0)
    target_grid = spectra.iloc[:, 0].to_numpy(dtype=float)
    corrected_spectra = {col.strip(): spectra[col].to_numpy(dtype=float) for col in spectra.columns[1:]}
    ref_names = list(corrected_spectra.keys())

    shift = ENERGY_SHIFTS[element]
    shifted_ref_grid = target_grid + shift

    if element == "Ni":
        l3_shifted = shift_range(NI_PEAK_RANGES["edge3"], shift)
        l2_shifted = shift_range(NI_PEAK_RANGES["edge2"], shift)
        peak_ranges = [l3_shifted] if only_first_peak else [l3_shifted, l2_shifted]
    elif element == "Ru":
        m3_combined = (
            min(v["edge3"][0] for v in RU_PEAK_RANGES.values()),
            max(v["edge3"][1] for v in RU_PEAK_RANGES.values()),
        )
        m2_combined = (
            min(v["edge2"][0] for v in RU_PEAK_RANGES.values()),
            max(v["edge2"][1] for v in RU_PEAK_RANGES.values()),
        )
        m3_shifted = shift_range(m3_combined, shift)
        m2_shifted = shift_range(m2_combined, shift)
        peak_ranges = [m3_shifted] if only_first_peak else [m3_shifted, m2_shifted]
    else:
        raise ValueError(f"Unsupported element: {element}")

    return {
        "element": element,
        "shifted_ref_grid": shifted_ref_grid,
        "corrected_spectra": corrected_spectra,
        "ref_names": ref_names,
        "peak_ranges": peak_ranges,
    }


def extract_exp_number(folder_name: str):
    """Extract the 4-digit experiment number from folder names like '20260919_1808_AbsortionSpectrum'."""
    m = re.search(r"\d{8}_(\d{4})_", folder_name)
    if m:
        return int(m.group(1))
    m2 = re.search(r"_(\d{4})(?:_|$)", folder_name)
    return int(m2.group(1)) if m2 else None


def parse_energy_from_filename(fname: str) -> float:
    """Parse photon energy from TIFF filename stem (e.g., '..._865.2.tif' or '..._865.20.tiff')."""
    stem = Path(fname).stem
    m = re.search(r"_(\d+(?:\.\d+)?)$", stem)
    if m:
        return float(m.group(1))
    return float(fname[-10:-5])


def inspect_tiff_header_only(tiff_dir: str):
    """
    Fast pre-scan: read only TIFF filenames (no image disk I/O) to check slice count
    and determine whether the scan is Ru (< 750 eV) or Ni (>= 750 eV).
    """
    if not os.path.isdir(tiff_dir):
        return None

    datafiles = sorted(
        f for f in os.listdir(tiff_dir)
        if not f.startswith(".") and f.lower().endswith((".tif", ".tiff"))
    )
    if len(datafiles) < 5:
        return None

    energies = []
    for fname in datafiles:
        try:
            energies.append(parse_energy_from_filename(fname))
        except ValueError:
            continue

    if len(energies) < 5:
        return None

    median_e = float(np.median(energies))
    return "Ru" if median_e < 750.0 else "Ni"


def load_tiff_stack(tiff_dir: str):
    """Load and energy-sort all valid TIFF slices in energy-corrected folder."""
    if not os.path.isdir(tiff_dir):
        return None, None

    datafiles = sorted(
        f for f in os.listdir(tiff_dir)
        if not f.startswith(".") and f.lower().endswith((".tif", ".tiff"))
    )
    if len(datafiles) < 5:
        return None, None

    data_list = []
    exp_energies = []
    for fname in datafiles:
        try:
            energy_val = parse_energy_from_filename(fname)
        except ValueError:
            log(f"[WARN] Could not parse energy from '{fname}', skipping slice.")
            continue
        img = tiff.imread(os.path.join(tiff_dir, fname)).astype(float)
        data_list.append(img)
        exp_energies.append(energy_val)

    if len(exp_energies) < 5:
        return None, None

    data = np.asarray(data_list)
    exp_energies = np.asarray(exp_energies, dtype=float)
    sort_idx = np.argsort(exp_energies)
    return exp_energies[sort_idx], data[sort_idx, :, :]


def solve_nnls_fast(A_matrix: np.ndarray, data_active: np.ndarray) -> np.ndarray:
    """
    Vectorized active-set NNLS across all spatial pixels simultaneously.
    Produces results identical to scipy.optimize.nnls while running ~15-20x faster.
    """
    n_energies, ny, nx = data_active.shape
    p = A_matrix.shape[1]
    n_pixels = ny * nx

    if p > 4:
        coeffs = np.zeros((p, ny, nx), dtype=float)
        for m in range(ny):
            for n in range(nx):
                raw_pixel = data_active[:, m, n]
                if np.all(np.isfinite(raw_pixel)):
                    coeffs[:, m, n], _ = sp_opt.nnls(A_matrix, raw_pixel)
        return coeffs

    B = data_active.reshape(n_energies, n_pixels)
    valid_mask = np.all(np.isfinite(B), axis=0)
    coeffs_flat = np.zeros((p, n_pixels), dtype=float)
    if not np.any(valid_mask):
        return coeffs_flat.reshape(p, ny, nx)

    Bv = B[:, valid_mask]
    n_valid = Bv.shape[1]

    AtB = A_matrix.T @ Bv
    AtA = A_matrix.T @ A_matrix

    best_x = np.zeros((p, n_valid), dtype=float)
    best_res2 = np.sum(Bv * Bv, axis=0)

    for mask in range(1, 1 << p):
        cols = [j for j in range(p) if (mask >> j) & 1]
        G = AtA[np.ix_(cols, cols)]
        rhs = AtB[cols, :]
        try:
            X_sub = np.linalg.solve(G, rhs)
        except np.linalg.LinAlgError:
            X_sub, _, _, _ = np.linalg.lstsq(A_matrix[:, cols], Bv, rcond=None)

        feasible = np.all(X_sub >= -1e-12, axis=0)
        if not np.any(feasible):
            continue

        X_sub = np.maximum(X_sub, 0.0)
        f_idx = np.where(feasible)[0]
        Xf = X_sub[:, f_idx]
        R = A_matrix[:, cols] @ Xf - Bv[:, f_idx]
        res2 = np.sum(R * R, axis=0)

        imp_local = res2 < best_res2[f_idx] - 1e-12
        if np.any(imp_local):
            imp_global = f_idx[imp_local]
            best_res2[imp_global] = res2[imp_local]
            best_x[:, imp_global] = 0.0
            for idx_c, col_j in enumerate(cols):
                best_x[col_j, imp_global] = Xf[idx_c, imp_local]

    coeffs_flat[:, valid_mask] = best_x
    return coeffs_flat.reshape(p, ny, nx)


def compute_relative_lcf_maps(exp_energies: np.ndarray, data: np.ndarray, ref_cfg: dict):
    """Run pixel-wise NNLS LCF and compute filtered relative ratio maps."""
    shifted_ref_grid = ref_cfg["shifted_ref_grid"]
    corrected_spectra = ref_cfg["corrected_spectra"]
    ref_names = ref_cfg["ref_names"]
    peak_ranges = ref_cfg["peak_ranges"]

    overlap_min = max(shifted_ref_grid.min(), exp_energies.min())
    overlap_max = min(shifted_ref_grid.max(), exp_energies.max())
    exp_mask = (exp_energies >= overlap_min) & (exp_energies <= overlap_max)

    peak_mask = np.zeros_like(exp_energies, dtype=bool)
    for low, high in peak_ranges:
        peak_mask |= (exp_energies >= low) & (exp_energies <= high)

    active_mask = exp_mask & peak_mask
    active_exp_energies = exp_energies[active_mask]
    if len(active_exp_energies) == 0:
        return None

    data_active = data[active_mask, :, :]

    A_matrix = np.column_stack([
        np.interp(active_exp_energies, shifted_ref_grid, corrected_spectra[name])
        for name in ref_names
    ])

    coeffs = solve_nnls_fast(A_matrix, data_active)
    n_refs = len(ref_names)

    # Apply per-component intensity threshold filter
    filtered = coeffs.copy()
    for k in range(n_refs):
        cmax = np.max(filtered[k])
        if cmax <= 0:
            continue
        mask_low = filtered[k] < (cmax * LOWER_THRESH_FRAC)
        if FILTER_UPPER_95:
            mask_high = filtered[k] > (cmax * 0.95)
            filtered[k][mask_low | mask_high] = 0.0
        else:
            filtered[k][mask_low] = 0.0

    if ref_cfg["element"] == "Ni" and not NI_NORMALIZE_BY_ALL_3_SPECIES:
        sum_coeff = filtered[0] + filtered[1]
    else:
        sum_coeff = np.sum(filtered, axis=0)

    ratios = {}
    for k, name in enumerate(ref_names):
        ratios[name] = np.divide(
            filtered[k], sum_coeff, out=np.zeros_like(sum_coeff), where=(sum_coeff != 0)
        )

    return ratios


def select_temperature_steps(valid_scans: list) -> list:
    """
    1. Group consecutive scans within +/- ISO_PLATEAU_TOL_C into isothermal plateaus.
    2. Select the initial plateau and every subsequent plateau whose temperature
       increases or decreases by more than TEMP_CHANGE_THRESHOLD_C (> 100 C).
    """
    plateaus = []
    for scan in valid_scans:
        t_val = scan["meta"]["temperature"]
        if np.isnan(t_val):
            continue
        if not plateaus or abs(t_val - plateaus[-1]["ref_temp"]) > ISO_PLATEAU_TOL_C:
            plateaus.append({"ref_temp": t_val, "scans": [scan]})
        else:
            plateaus[-1]["scans"].append(scan)

    selected_steps = []
    last_selected_temp = None
    for p in plateaus:
        if last_selected_temp is None or abs(p["ref_temp"] - last_selected_temp) > TEMP_CHANGE_THRESHOLD_C:
            selected_steps.append(p)
            last_selected_temp = p["ref_temp"]
        else:
            log(
                f"[SKIP PLATEAU] T = {p['ref_temp']:g} degC "
                f"(dT = {p['ref_temp'] - last_selected_temp:+g} degC, within +/-{TEMP_CHANGE_THRESHOLD_C:g} degC)"
            )

    return selected_steps


def _plot_panel(ax, fig, img_data, title: str):
    """Draw a single map panel cleanly with no extra decorative frames."""
    if img_data is None:
        ax.set_facecolor("#f3f4f6")
        ax.text(
            0.5, 0.5, "Not available",
            ha="center", va="center", fontsize=11, color="#6b7280", style="italic",
            transform=ax.transAxes,
        )
        ax.set_title(title, fontsize=11.5, color="#6b7280", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        im = ax.imshow(np.zeros((10, 10)), vmin=0.0, vmax=1.0, cmap=COLORMAP, alpha=0.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_visible(False)
        return

    im = ax.imshow(img_data, vmin=0.0, vmax=1.0, cmap=COLORMAP)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#111827", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
        spine.set_linewidth(0.8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative fraction", fontsize=9)


def save_4panel_frame(
    ru_scan: dict,
    ni_scan: dict,
    temp_step_idx: int,
    ref_temp: float,
    state_label: str,
    out_path: str,
):
    """Render a clean 2x2 frame (Ru, RuO on top; Ni, NiO on bottom) with no outer frames."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.0), dpi=FRAME_DPI)
    fig.subplots_adjust(left=0.06, right=0.92, top=0.81, bottom=0.05, wspace=0.26, hspace=0.26)

    ru_meta = ru_scan["meta"]
    ni_meta = ni_scan["meta"]

    _plot_panel(axes[0, 0], fig, ru_scan["ratios"]["Ru"],  f"Relative Ru   [Exp #{ru_meta['exp_num']}]")
    _plot_panel(axes[0, 1], fig, ru_scan["ratios"]["RuO"], f"Relative RuO   [Exp #{ru_meta['exp_num']}]")
    _plot_panel(axes[1, 0], fig, ni_scan["ratios"]["Ni"],  f"Relative Ni   [Exp #{ni_meta['exp_num']}]")
    _plot_panel(axes[1, 1], fig, ni_scan["ratios"]["NiO"], f"Relative NiO   [Exp #{ni_meta['exp_num']}]")

    temp_display = format_pair_temperature(ru_meta["temperature"], ni_meta["temperature"])
    h2_display = format_pair_pressure(ru_meta["H2"], ni_meta["H2"])
    ch4_display = format_pair_pressure(ru_meta["CH4"], ni_meta["CH4"])
    co2_display = format_pair_pressure(ru_meta["CO2"], ni_meta["CO2"])

    header_line_1 = f"Spot {TARGET_SPOT}  |  Temp Step {temp_step_idx} ({ref_temp:g} °C) — {state_label}"
    header_line_2 = (
        f"T = {temp_display}    |    "
        f"H$_2$: {h2_display}    |    "
        f"CH$_4$: {ch4_display}    |    "
        f"CO$_2$: {co2_display}"
    )

    fig.suptitle(header_line_1, fontsize=14, fontweight="bold", y=0.965)
    fig.text(
        0.5, 0.905, header_line_2,
        ha="center", va="center", fontsize=11.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#94a3b8", lw=1.1),
    )

    fig.savefig(out_path, dpi=FRAME_DPI)
    plt.close(fig)


def assemble_video(
    frame_paths: list,
    video_path: str,
    frame_duration_sec: float = FRAME_DURATION_SEC,
    fps: int = VIDEO_FPS,
):
    """Compile sorted PNG frames into an MP4 video where each frame lasts `frame_duration_sec`."""
    if not frame_paths:
        log(f"[INFO] No frames to compile for '{video_path}'.")
        return

    repeats_per_frame = max(1, int(round(frame_duration_sec * fps)))
    total_video_sec = len(frame_paths) * (repeats_per_frame / fps)

    try:
        import imageio.v2 as imageio
        with imageio.get_writer(video_path, fps=fps, codec="libx264", macro_block_size=1) as writer:
            for fp in frame_paths:
                img = imageio.imread(fp)
                for _ in range(repeats_per_frame):
                    writer.append_data(img)
        log(
            f"[VIDEO] Saved {video_path}\n"
            f"        {len(frame_paths)} frames x {repeats_per_frame / fps:.1f}s/frame = "
            f"{total_video_sec:.1f}s total @ {fps} fps"
        )
        return
    except Exception as e_iio:
        try:
            import cv2
            first = cv2.imread(frame_paths[0])
            h, w, _ = first.shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
            for fp in frame_paths:
                img = cv2.imread(fp)
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                for _ in range(repeats_per_frame):
                    out.write(img)
            out.release()
            log(
                f"[VIDEO] Saved {video_path} via OpenCV\n"
                f"        {len(frame_paths)} frames x {repeats_per_frame / fps:.1f}s/frame = "
                f"{total_video_sec:.1f}s total @ {fps} fps"
            )
            return
        except Exception as e_cv:
            log(
                f"[WARN] Could not assemble video '{video_path}'. Install imageio[ffmpeg] or opencv-python.\n"
                f"       imageio error: {e_iio}\n       cv2 error: {e_cv}"
            )


def main():
    t_start = time.perf_counter()
    log("1/4 Loading labbook metadata and reference spectra...")
    labbook = load_labbook(LABBOOK_CSV, min_exp=MIN_EXP_NUMBER)

    ref_configs = {
        "Ni": load_reference_config("Ni", LIT_SPECTRA_DIR, only_first_peak=ONLY_FIRST_PEAK),
        "Ru": load_reference_config("Ru", LIT_SPECTRA_DIR, only_first_peak=ONLY_FIRST_PEAK),
    }

    frames_dir = os.path.join(OUTPUT_ROOT, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # 2. Fast header-only folder discovery (no TIFF pixel reads yet!)
    log(f"2/4 Scanning folder headers in {DATAPATH}...")
    candidates = []
    for name in os.listdir(DATAPATH):
        full_path = os.path.join(DATAPATH, name)
        if not os.path.isdir(full_path):
            continue
        exp_num = extract_exp_number(name)
        if exp_num is not None and exp_num >= MIN_EXP_NUMBER:
            candidates.append((exp_num, name, full_path))

    candidates.sort(key=lambda x: x[0])
    log(f"    Found {len(candidates)} candidate experiment folders (exp >= {MIN_EXP_NUMBER}).")

    valid_scans = []
    skipped_report = []

    for exp_num, folder_name, folder_path in candidates:
        meta = labbook.get(exp_num)
        if meta is None:
            skipped_report.append((exp_num, "Not found in labbook CSV"))
            continue

        if meta["spot"] != TARGET_SPOT:
            skipped_report.append((exp_num, f"Spot is '{meta['spot']}' (target is Spot {TARGET_SPOT})"))
            continue

        if SKIP_ABORTED_IN_LABBOOK and meta.get("is_bad_abort", False):
            skipped_report.append((exp_num, f"Marked aborted/discard in labbook ({meta.get('notes', '')})"))
            continue

        tiff_dir = os.path.join(folder_path, "energy-corrected")
        element = inspect_tiff_header_only(tiff_dir)
        if element is None:
            skipped_report.append((exp_num, "Missing 'energy-corrected' folder or < 5 valid TIFF frames"))
            continue

        valid_scans.append({
            "exp_num": exp_num,
            "element": element,
            "meta": meta,
            "tiff_dir": tiff_dir,
        })

    log(f"    Matched {len(valid_scans)} valid Spot {TARGET_SPOT} scans ({time.perf_counter() - t_start:.1f}s elapsed).\n")

    # 3. Select temperature steps (initial + every increase/decrease > 100 C)
    log("3/4 Selecting temperature steps (|dT| > 100 degC)...")
    selected_steps = select_temperature_steps(valid_scans)
    log(f"    Selected {len(selected_steps)} temperature steps.\n")

    # 4. Load TIFFs & compute LCF ONLY for the selected initial & final scans
    log("4/4 Loading selected scans, running LCF, and rendering frames...")
    exported_frames = []
    frame_counter = 0

    for step_idx, step in enumerate(selected_steps, start=1):
        ref_temp = step["ref_temp"]
        ru_scans = [s for s in step["scans"] if s["element"] == "Ru"]
        ni_scans = [s for s in step["scans"] if s["element"] == "Ni"]

        if not ru_scans or not ni_scans:
            log(
                f"[WARN] Temp Step {step_idx} ({ref_temp:g} degC) is missing "
                f"{'Ru' if not ru_scans else 'Ni'} measurements; skipping step."
            )
            continue

        if len(ru_scans) >= 2 or len(ni_scans) >= 2:
            state_pairs = [
                ("Initial State", ru_scans[0], ni_scans[0]),
                ("Final State",   ru_scans[-1], ni_scans[-1]),
            ]
        else:
            state_pairs = [
                ("Measured State", ru_scans[0], ni_scans[0]),
            ]

        log(
            f"\n=== Temp Step {step_idx}/{len(selected_steps)}: {ref_temp:g} degC "
            f"(Ru scans: {[s['exp_num'] for s in ru_scans]}, Ni scans: {[s['exp_num'] for s in ni_scans]}) ==="
        )

        for state_label, ru_scan, ni_scan in state_pairs:
            for scan in (ru_scan, ni_scan):
                if "ratios" not in scan:
                    t_scan = time.perf_counter()
                    elem = scan["element"]
                    log(f"  [Load + LCF] Exp #{scan['exp_num']} ({elem}, T={scan['meta']['temperature']:g} degC)...")
                    exp_energies, data = load_tiff_stack(scan["tiff_dir"])
                    if exp_energies is None:
                        scan["ratios"] = None
                        continue
                    scan["ratios"] = compute_relative_lcf_maps(exp_energies, data, ref_configs[elem])
                    del data  # Free raw stack RAM immediately after computing LCF ratios
                    log(f"               Done in {time.perf_counter() - t_scan:.2f}s.")

            if ru_scan["ratios"] is None or ni_scan["ratios"] is None:
                log(f"  [WARN] LCF failed for {state_label} of Temp Step {step_idx}; skipping frame.")
                continue

            frame_counter += 1
            safe_state = state_label.lower().replace(" ", "_")
            out_file = os.path.join(
                frames_dir,
                f"frame_{frame_counter:03d}_step{step_idx}_{int(round(ref_temp))}C_{safe_state}.png",
            )
            save_4panel_frame(ru_scan, ni_scan, step_idx, ref_temp, state_label, out_file)
            exported_frames.append(out_file)
            log(
                f"  -> Exported Frame {frame_counter:03d}: {state_label} "
                f"(Ru #{ru_scan['exp_num']} + Ni #{ni_scan['exp_num']})"
            )

    log("\n================ EXPORT SUMMARY ================")
    log(f"Spot {TARGET_SPOT} temperature-selected frames exported: {len(exported_frames)}")
    if BUILD_VIDEO and exported_frames:
        video_out = os.path.join(OUTPUT_ROOT, f"spot_{TARGET_SPOT}_temp_steps_evolution.mp4")
        assemble_video(
            exported_frames,
            video_out,
            frame_duration_sec=FRAME_DURATION_SEC,
            fps=VIDEO_FPS,
        )

    log(f"Total runtime: {time.perf_counter() - t_start:.1f}s")

    if skipped_report:
        log(f"\nSkipped {len(skipped_report)} folders during initial filtering:")
        for exp_num, reason in skipped_report:
            log(f"  - Exp #{exp_num}: {reason}")


if __name__ == "__main__":
    main()