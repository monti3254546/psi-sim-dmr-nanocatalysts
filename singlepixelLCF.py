import os
import re
import sys
from pathlib import Path

# Ensure Windows terminals handle Unicode symbols cleanly
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import scipy.optimize as sp_opt
import tifffile as tiff


# ========================== CONFIGURATION ==========================
DATAPATH = r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real"
LIT_SPECTRA_DIR = r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\corrected_lit_spectra"
LABBOOK_CSV = r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\E-labbook_synchrotron_2026_09_19 final.csv"
OUTPUT_DIR = r"C:\Users\Samuel_Uni\psi-sim-dmr-nanocatalysts\LCF_single_pixel_presentation"

# Experiment to inspect (auto-detects Ru vs. Ni from photon energy)
EXP_NUMBER = 1808

# Pixel coordinates (row = PIXEL_Y, col = PIXEL_X).
# Leave either as None to automatically pick a representative mixed-species pixel,
# or set explicit integers, e.g. PIXEL_Y = 25, PIXEL_X = 30.
PIXEL_Y = None
PIXEL_X = None

# Peak window selection (True = M3 for Ru / L3 for Ni; False = M3+M2 / L3+L2)
ONLY_FIRST_PEAK = True

# Export formats for presentation slides & external plotting (Origin / Excel)
SAVE_PNG = True
SAVE_SVG = True          # Vector graphic for crisp scaling in PowerPoint / Illustrator
EXPORT_CSVS = True
FIGURE_DPI = 300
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

SPECIES_COLORS = {
    "Ni":      "#1d4ed8",  # Deep blue
    "NiO":     "#dc2626",  # Crimson red
    "Ni(OH)2": "#059669",  # Emerald green
    "Ru":      "#1d4ed8",  # Deep blue
    "RuO":     "#dc2626",  # Crimson red
}


def find_experiment_folder(datapath: str, exp_num: int) -> tuple[str, str]:
    """Locate the experiment folder matching `exp_num` (e.g., '20260919_1808_AbsortionSpectrum')."""
    target_str = f"{exp_num:04d}"
    for name in sorted(os.listdir(datapath)):
        full_path = os.path.join(datapath, name)
        if not os.path.isdir(full_path):
            continue
        m = re.search(r"\d{8}_(\d{4})_", name) or re.search(r"_(\d{4})(?:_|$)", name)
        if m and m.group(1) == target_str:
            return name, full_path
    raise FileNotFoundError(f"Could not find folder for experiment #{exp_num} in '{datapath}'.")


def load_labbook_entry(csv_path: str, exp_num: int) -> dict | None:
    """Optionally retrieve Spot, T, and gas pressures from the labbook CSV for figure annotations."""
    if not os.path.isfile(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path, sep=";", header=1, dtype=str, encoding="utf-8-sig")
        df.columns = [c.strip() for c in df.columns]
        spot_col = "spots" if "spots" in df.columns else "spot"
        for _, row in df.iterrows():
            raw_id = str(row.get("experiment number", "")).strip()
            if not raw_id:
                continue
            try:
                if int(float(raw_id)) == exp_num:
                    def _clean_p(v):
                        if pd.isna(v) or not str(v).strip():
                            return "0"
                        s = re.sub(r"([+-]?\d*\.?\d+)\s*[eE]10([+-]?\d+)", r"\1e\2", str(v).strip())
                        return s

                    return {
                        "spot": str(row.get(spot_col, "N/A")).strip(),
                        "temperature": str(row.get("temperature (C deg)", "N/A")).strip(),
                        "H2": _clean_p(row.get("H2")),
                        "CH4": _clean_p(row.get("CH4")),
                        "CO2": _clean_p(row.get("CO2")),
                    }
            except ValueError:
                continue
    except Exception as exc:
        print(f"[WARN] Could not read labbook metadata: {exc}")
    return None


def parse_energy_from_filename(fname: str) -> float:
    """Extract photon energy from TIFF filename stem."""
    stem = Path(fname).stem
    m = re.search(r"_(\d+(?:\.\d+)?)$", stem)
    if m:
        return float(m.group(1))
    return float(fname[-10:-5])


def load_tiff_stack(tiff_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Load and monotonically sort all energy-corrected TIFF frames."""
    if not os.path.isdir(tiff_dir):
        raise FileNotFoundError(f"Missing 'energy-corrected' directory: {tiff_dir}")

    datafiles = sorted(
        f for f in os.listdir(tiff_dir)
        if not f.startswith(".") and f.lower().endswith((".tif", ".tiff"))
    )
    if len(datafiles) < 5:
        raise RuntimeError(f"Fewer than 5 TIFF slices found in '{tiff_dir}'.")

    slices = []
    energies = []
    for fname in datafiles:
        try:
            e_val = parse_energy_from_filename(fname)
        except ValueError:
            print(f"[WARN] Skipping file with unparseable energy: {fname}")
            continue
        slices.append(tiff.imread(os.path.join(tiff_dir, fname)).astype(float))
        energies.append(e_val)

    data = np.asarray(slices)
    exp_energies = np.asarray(energies, dtype=float)
    sort_idx = np.argsort(exp_energies)
    return exp_energies[sort_idx], data[sort_idx, :, :]


def shift_range(bounds: tuple[float, float], shift: float) -> tuple[float, float]:
    return (bounds[0] + shift, bounds[1] + shift)


def load_reference_config(element: str, lit_dir: str, only_first_peak: bool = True) -> dict:
    """Load shifted reference spectra and peak windows matching the reference LCF script."""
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
        "shift": shift,
    }


def auto_select_mixed_pixel(A_matrix: np.ndarray, data_active: np.ndarray, ref_names: list[str]) -> tuple[int, int]:
    """
    Find a high-signal pixel where multiple reference species are simultaneously present
    (ideal for demonstrating linear combination decomposition in a presentation).
    """
    n_e, ny, nx = data_active.shape
    n_refs = A_matrix.shape[1]
    coeffs_map = np.zeros((n_refs, ny, nx), dtype=float)

    for m in range(ny):
        for n in range(nx):
            px = data_active[:, m, n]
            if np.all(np.isfinite(px)):
                coeffs_map[:, m, n], _ = sp_opt.nnls(A_matrix, px)

    total_c = np.sum(coeffs_map, axis=0)
    if np.max(total_c) <= 0:
        return ny // 2, nx // 2

    # Focus on pixels in the top 50% of total signal intensity
    strong_signal = total_c >= np.percentile(total_c[total_c > 0], 50)
    fractions = np.divide(coeffs_map, total_c, out=np.zeros_like(coeffs_map), where=(total_c > 0))

    # Score pixels by how balanced the active components are (prefer >= 2 non-trivial components)
    active_count = np.sum(fractions > 0.12, axis=0)
    mix_score = np.prod(np.maximum(fractions, 0.02), axis=0) * (total_c / np.max(total_c))
    mix_score[~strong_signal] = -1.0

    best_idx = np.unravel_index(np.argmax(mix_score), (ny, nx))

    # Print top 5 candidate mixed pixels so the user can inspect alternatives
    flat_order = np.argsort(mix_score.ravel())[::-1][:5]
    print("\nTop candidate mixed-species pixels (y, x):")
    for rank, idx in enumerate(flat_order, start=1):
        yy, xx = np.unravel_index(idx, (ny, nx))
        pct_str = ", ".join(
            f"{name}: {fractions[k, yy, xx] * 100:.1f}%" for k, name in enumerate(ref_names)
        )
        print(f"  {rank}. (y={yy}, x={xx}) -> {pct_str}  [active species={active_count[yy, xx]}]")

    return int(best_idx[0]), int(best_idx[1])


def plot_presentation_figure(
    exp_num: int,
    element: str,
    meta: dict | None,
    py: int,
    px: int,
    spatial_map: np.ndarray,
    exp_energies: np.ndarray,
    full_pixel_spectrum: np.ndarray,
    active_energies: np.ndarray,
    active_pixel_spectrum: np.ndarray,
    active_mask: np.ndarray,
    peak_ranges: list[tuple[float, float]],
    ref_names: list[str],
    coeffs: np.ndarray,
    aligned_active: dict[str, np.ndarray],
    lcf_total_active: np.ndarray,
    residuals: np.ndarray,
    smooth_energies: np.ndarray,
    aligned_smooth: dict[str, np.ndarray],
    lcf_total_smooth: np.ndarray,
    metrics: dict,
    out_base: str,
):
    """Create a clean, presentation-grade multi-panel figure showing pixel location + LCF decomposition."""
    fig = plt.figure(figsize=(13.2, 6.6), dpi=FIGURE_DPI)
    gs = GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.0, 1.85],
        height_ratios=[3.2, 1.05],
        left=0.06, right=0.97, top=0.84, bottom=0.11,
        wspace=0.25, hspace=0.14,
    )

    ax_map = fig.add_subplot(gs[:, 0])
    ax_spec = fig.add_subplot(gs[0, 1])
    ax_res = fig.add_subplot(gs[1, 1], sharex=ax_spec)

    # --- Left Panel: Spatial FOV Map with Selected Pixel Crosshair ---
    im = ax_map.imshow(spatial_map, cmap="viridis", origin="upper")
    ax_map.scatter(
        [px], [py],
        s=150, facecolors="none", edgecolors="#ff2a5f", linewidths=2.2, zorder=10,
    )
    ax_map.axhline(py, color="#ff2a5f", linestyle="--", linewidth=0.9, alpha=0.8)
    ax_map.axvline(px, color="#ff2a5f", linestyle="--", linewidth=0.9, alpha=0.8)
    ax_map.annotate(
        f"Pixel (x={px}, y={py})",
        xy=(px, py),
        xytext=(10, -14),
        textcoords="offset points",
        color="white",
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#111827", edgecolor="#ff2a5f", alpha=0.88),
        zorder=11,
    )
    ax_map.set_title(f"{element} Mean Absorption Intensity Map", fontsize=11.5, fontweight="bold", pad=8)
    ax_map.set_xlabel("X pixel", fontsize=10)
    ax_map.set_ylabel("Y pixel", fontsize=10)
    cbar = fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)
    cbar.set_label("Mean XAS intensity (a.u.)", fontsize=9.5)

    # --- Top-Right Panel: Measured Spectrum vs. LCF Total & Coefficient-Aligned Components ---
    for low, high in peak_ranges:
        ax_spec.axvspan(low, high, color="#e2e8f0", alpha=0.45, zorder=0, label="_nolegend_")

    # Plot full measured scan points (faded outside fit window, bold inside fit window)
    outside_mask = ~active_mask
    if np.any(outside_mask):
        ax_spec.scatter(
            exp_energies[outside_mask],
            full_pixel_spectrum[outside_mask],
            s=24, facecolors="none", edgecolors="#94a3b8", linewidths=1.1,
            label="Measured (outside fit window)", zorder=2,
        )

    ax_spec.scatter(
        active_energies,
        active_pixel_spectrum,
        s=34, color="#111827", label="Measured pixel spectrum", zorder=5,
    )

    total_c = float(np.sum(coeffs))
    fallback_palette = ["#2563eb", "#dc2626", "#059669", "#d97706"]

    # Plot smooth coefficient-aligned literature components (c_k * S_k(E))
    for k, name in enumerate(ref_names):
        c_val = coeffs[k]
        pct = (c_val / total_c * 100.0) if total_c > 0 else 0.0
        color = SPECIES_COLORS.get(name, fallback_palette[k % len(fallback_palette)])
        y_smooth = aligned_smooth[name]

        ax_spec.fill_between(smooth_energies, 0.0, y_smooth, color=color, alpha=0.14, zorder=1)
        ax_spec.plot(
            smooth_energies,
            y_smooth,
            color=color,
            linewidth=2.0,
            linestyle="-",
            label=f"{name}:  c = {c_val:.3f}  ({pct:.1f}%)",
            zorder=3,
        )

    # Plot total LCF reconstruction
    ax_spec.plot(
        smooth_energies,
        lcf_total_smooth,
        color="#111827",
        linewidth=2.3,
        linestyle="--",
        label=f"Total LCF fit  (R² = {metrics['r2']:.4f})",
        zorder=4,
    )

    # Focus x-axis neatly around the fitted energy window (with a small margin)
    fit_min, fit_max = active_energies.min(), active_energies.max()
    pad_e = max(1.5, 0.12 * (fit_max - fit_min))
    ax_spec.set_xlim(fit_min - pad_e, fit_max + pad_e)

    # Auto-scale y-axis based on values inside the displayed x-range
    vis_mask = (exp_energies >= fit_min - pad_e) & (exp_energies <= fit_max + pad_e)
    y_max_vis = max(
        float(np.max(full_pixel_spectrum[vis_mask])) if np.any(vis_mask) else 1.0,
        float(np.max(lcf_total_smooth)),
    )
    ax_spec.set_ylim(-0.04 * y_max_vis, 1.15 * y_max_vis)

    ax_spec.set_ylabel("Absorption Intensity (a.u.)", fontsize=10.5, fontweight="bold")
    ax_spec.set_title(
        f"Single-Pixel Linear Combination Fit  |  Pixel (x={px}, y={py})",
        fontsize=11.5, fontweight="bold", pad=8,
    )
    ax_spec.grid(True, linestyle=":", alpha=0.45)
    ax_spec.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2)
    plt.setp(ax_spec.get_xticklabels(), visible=False)

    # --- Bottom-Right Panel: Fit Residuals ---
    ax_res.axhline(0.0, color="#64748b", linewidth=1.1, linestyle="-")
    ax_res.vlines(active_energies, 0.0, residuals, color="#ef4444", linewidth=1.2, alpha=0.75)
    ax_res.scatter(active_energies, residuals, s=22, color="#b91c1c", zorder=4)

    res_lim = max(float(np.max(np.abs(residuals))) * 1.35, 1e-4)
    ax_res.set_ylim(-res_lim, res_lim)
    ax_res.set_ylabel("Residual\n(Meas - Fit)", fontsize=9.5, fontweight="bold")
    ax_res.set_xlabel("Photon Energy (eV)", fontsize=10.5, fontweight="bold")
    ax_res.grid(True, linestyle=":", alpha=0.45)
    ax_res.text(
        0.015, 0.80,
        f"R-factor = {metrics['r_factor']:.5f}   |   RMSE = {metrics['rmse']:.4f}",
        transform=ax_res.transAxes,
        fontsize=8.8,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # --- Overall Presentation Banner ---
    if meta is not None:
        subtitle = (
            f"Spot {meta['spot']}  |  T = {meta['temperature']} °C  |  "
            f"H₂: {meta['H2']} bar, CH₄: {meta['CH4']} bar, CO₂: {meta['CO2']} bar  |  "
            f"Ref shift: +{ENERGY_SHIFTS[element]:g} eV"
        )
    else:
        subtitle = f"Ref shift: +{ENERGY_SHIFTS[element]:g} eV"

    fig.suptitle(
        f"Exp #{exp_num} ({element} XAS) — Coefficient-Aligned Reference Spectra",
        fontsize=13.5, fontweight="bold", y=0.965,
    )
    fig.text(0.5, 0.912, subtitle, ha="center", va="center", fontsize=10.2, color="#334155")

    if SAVE_PNG:
        png_path = f"{out_base}.png"
        fig.savefig(png_path, dpi=FIGURE_DPI)
        print(f"[SAVED] Presentation figure (PNG): {png_path}")
    if SAVE_SVG:
        svg_path = f"{out_base}.svg"
        fig.savefig(svg_path)
        print(f"[SAVED] Vector figure (SVG):       {svg_path}")

    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Locate experiment folder and load sorted TIFF stack
    folder_name, folder_path = find_experiment_folder(DATAPATH, EXP_NUMBER)
    tiff_dir = os.path.join(folder_path, "energy-corrected")
    print(f"Loading Exp #{EXP_NUMBER} from: {tiff_dir}")

    exp_energies, data = load_tiff_stack(tiff_dir)
    element = "Ru" if float(np.median(exp_energies)) < 750.0 else "Ni"
    meta = load_labbook_entry(LABBOOK_CSV, EXP_NUMBER)
    print(f"Detected element: {element} | Stack shape: {data.shape} | Energy range: {exp_energies.min():.2f}–{exp_energies.max():.2f} eV")

    # 2. Load shifted literature reference spectra and build active fitting window
    ref_cfg = load_reference_config(element, LIT_SPECTRA_DIR, only_first_peak=ONLY_FIRST_PEAK)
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
    active_energies = exp_energies[active_mask]
    data_active = data[active_mask, :, :]

    if len(active_energies) == 0:
        raise RuntimeError(f"No measured energies overlap the shifted {element} peak window {peak_ranges}.")

    # Resample smooth references onto exact measured active energies: shape (N_active, N_refs)
    A_matrix = np.column_stack([
        np.interp(active_energies, shifted_ref_grid, corrected_spectra[name])
        for name in ref_names
    ])

    # 3. Choose target pixel (manual or automatic mixed-species pixel)
    ny, nx = data.shape[1], data.shape[2]
    if PIXEL_Y is None or PIXEL_X is None:
        py, px = auto_select_mixed_pixel(A_matrix, data_active, ref_names)
        print(f"\nAuto-selected representative pixel: (y={py}, x={px})")
    else:
        py, px = int(PIXEL_Y), int(PIXEL_X)
        if not (0 <= py < ny and 0 <= px < nx):
            raise ValueError(f"Pixel (y={py}, x={px}) is out of bounds for image shape ({ny}, {nx}).")
        print(f"\nUsing user-specified pixel: (y={py}, x={px})")

    # 4. Run NNLS on the selected pixel and compute coefficient-aligned spectra
    full_pixel_spectrum = data[:, py, px]
    active_pixel_spectrum = data_active[:, py, px]

    coeffs, _ = sp_opt.nnls(A_matrix, active_pixel_spectrum)
    total_c = float(np.sum(coeffs))
    fractions = (coeffs / total_c) if total_c > 0 else np.zeros_like(coeffs)

    # Coefficient-aligned individual spectra at measured energy points: c_k * S_k(E_active)
    aligned_active = {
        name: coeffs[k] * A_matrix[:, k]
        for k, name in enumerate(ref_names)
    }
    lcf_total_active = A_matrix @ coeffs
    residuals = active_pixel_spectrum - lcf_total_active

    # Dense smooth curves across the overlap region (for smooth plotting and CSV export)
    smooth_mask = (shifted_ref_grid >= overlap_min) & (shifted_ref_grid <= overlap_max)
    smooth_energies = shifted_ref_grid[smooth_mask]
    aligned_smooth = {
        name: coeffs[k] * corrected_spectra[name][smooth_mask]
        for k, name in enumerate(ref_names)
    }
    lcf_total_smooth = np.sum(np.column_stack([aligned_smooth[name] for name in ref_names]), axis=1)

    # Goodness-of-fit metrics
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((active_pixel_spectrum - np.mean(active_pixel_spectrum)) ** 2))
    ss_y = float(np.sum(active_pixel_spectrum ** 2))
    metrics = {
        "r2": 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "r_factor": ss_res / ss_y if ss_y > 0 else np.nan,
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
    }

    print("\n================ SINGLE-PIXEL LCF RESULTS ================")
    print(f"Experiment : #{EXP_NUMBER} ({folder_name})")
    print(f"Pixel      : y = {py}, x = {px}")
    for k, name in enumerate(ref_names):
        print(f"  {name:<10s} -> coeff c = {coeffs[k]:.6f}   ({fractions[k] * 100:5.1f}%)")
    print(f"Fit quality: R² = {metrics['r2']:.5f}, R-factor = {metrics['r_factor']:.6f}, RMSE = {metrics['rmse']:.5f}")

    # 5. Export CSV tables and presentation figure
    out_base = os.path.join(OUTPUT_DIR, f"Exp{EXP_NUMBER}_{element}_pixel_y{py}_x{px}")

    if EXPORT_CSVS:
        # Table A: Exact measured points + aligned components + total LCF + residual
        df_fit = pd.DataFrame({
            "energy_eV": active_energies,
            "measured_intensity": active_pixel_spectrum,
            "lcf_total_fit": lcf_total_active,
            "residual_meas_minus_fit": residuals,
        })
        for k, name in enumerate(ref_names):
            df_fit[f"c_times_{name}"] = aligned_active[name]
            df_fit[f"unit_ref_{name}"] = A_matrix[:, k]

        fit_csv = f"{out_base}_fit_points.csv"
        df_fit.to_csv(fit_csv, sep=";", index=False)
        print(f"\n[SAVED] Fit-point spectra CSV:     {fit_csv}")

        # Table B: Smooth dense shifted reference curves scaled by c_k
        df_smooth = pd.DataFrame({
            "energy_eV": smooth_energies,
            "lcf_total_smooth": lcf_total_smooth,
        })
        for name in ref_names:
            df_smooth[f"c_times_{name}_smooth"] = aligned_smooth[name]

        smooth_csv = f"{out_base}_smooth_aligned.csv"
        df_smooth.to_csv(smooth_csv, sep=";", index=False)
        print(f"[SAVED] Smooth aligned curves CSV: {smooth_csv}")

        # Table C: Summary of coefficients and fit metrics
        df_summary = pd.DataFrame({
            "component": ref_names,
            "nnls_coefficient_c": coeffs,
            "relative_fraction_pct": fractions * 100.0,
            "energy_shift_eV": ENERGY_SHIFTS[element],
            "pixel_y": py,
            "pixel_x": px,
            "R2": metrics["r2"],
            "R_factor": metrics["r_factor"],
            "RMSE": metrics["rmse"],
        })
        summary_csv = f"{out_base}_summary.csv"
        df_summary.to_csv(summary_csv, sep=";", index=False)
        print(f"[SAVED] Summary metrics CSV:       {summary_csv}")

    spatial_map = np.mean(data_active, axis=0)
    plot_presentation_figure(
        exp_num=EXP_NUMBER,
        element=element,
        meta=meta,
        py=py,
        px=px,
        spatial_map=spatial_map,
        exp_energies=exp_energies,
        full_pixel_spectrum=full_pixel_spectrum,
        active_energies=active_energies,
        active_pixel_spectrum=active_pixel_spectrum,
        active_mask=active_mask,
        peak_ranges=peak_ranges,
        ref_names=ref_names,
        coeffs=coeffs,
        aligned_active=aligned_active,
        lcf_total_active=lcf_total_active,
        residuals=residuals,
        smooth_energies=smooth_energies,
        aligned_smooth=aligned_smooth,
        lcf_total_smooth=lcf_total_smooth,
        metrics=metrics,
        out_base=out_base,
    )


if __name__ == "__main__":
    main()