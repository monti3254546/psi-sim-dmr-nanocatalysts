import os
import re
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as signal
import tifffile as tiff
from mpl_toolkits.axes_grid1 import make_axes_locatable


@dataclass
class DispersionPlane:
    """
    2D linear peak-energy model: E_peak(x, y) = a * x + b * y + c
    with x = column (left -> right), y = row (top -> bottom).

    Fiji-convention shift slopes:
        delta_E(x, y) = E_ref - E_peak(x, y) = a_corr * (x - xc) + b_corr * (y - yc)
        where a_corr = -a, b_corr = -b.
    """
    a: float
    b: float
    c: float
    e_ref: float
    xc: float
    yc: float
    r_squared: float
    rms_ev: float
    e_peak_global: float
    search_window: Tuple[float, float]
    pre_window: Tuple[float, float]
    bin_x: np.ndarray
    bin_y: np.ndarray
    bin_e: np.ndarray
    selected_bin_mask: np.ndarray

    @property
    def a_corr(self) -> float:
        return -self.a

    @property
    def b_corr(self) -> float:
        return -self.b

    def evaluate_peak(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.a * x + self.b * y + self.c

    def energy_offset(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Returns delta_E(x, y) = E_ref - E_peak(x, y); zero at detector center."""
        return self.e_ref - self.evaluate_peak(x, y)


def extract_energy_from_filename(filename: str, min_valid_ev: float = 200.0) -> Optional[float]:
    """Extracts photon energy (eV) from filenames like '..._860.0.tiff'."""
    match = re.search(r"_(\d+(?:\.\d+)?)\.tiff?$", filename, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        if val >= min_valid_ev:
            return val
    try:
        stem = os.path.splitext(filename)[0]
        val = float(stem[-5:])
        if val >= min_valid_ev:
            return val
    except ValueError:
        pass
    return None


def extract_sample_id(folder_name: str) -> str:
    """Extracts 4-digit sample ID (e.g., '1808') from standard folder names."""
    match = re.search(r"(?:^|_)(\d{4})(?:_|$)", folder_name)
    if match:
        return match.group(1)
    if len(folder_name) >= 13 and folder_name[9:13].isdigit():
        return folder_name[9:13]
    return folder_name


def select_measurement_folders(
    datapath: str,
    selection: Optional[Union[str, Sequence[str]]] = "all",
) -> List[str]:
    """Selects one sample ID, a list of IDs, interactive terminal choice, or all folders."""
    all_folders = sorted(
        name for name in os.listdir(datapath)
        if not name.startswith("._") and os.path.isdir(os.path.join(datapath, name))
    )
    if selection is None or (isinstance(selection, str) and selection.lower() == "all"):
        return all_folders

    if isinstance(selection, str) and selection.lower() == "interactive":
        print("Available measurement folders:")
        for idx, name in enumerate(all_folders):
            print(f"  [{idx:2d}] {name} (ID={extract_sample_id(name)})")
        raw = input("Enter indices/IDs separated by commas, or 'all': ").strip()
        if raw.lower() == "all":
            return all_folders
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
        chosen: List[str] = []
        for tok in tokens:
            if tok.isdigit() and int(tok) < len(all_folders):
                chosen.append(all_folders[int(tok)])
            else:
                chosen.extend(
                    f for f in all_folders if extract_sample_id(f) == tok or tok in f
                )
        return sorted(set(chosen))

    targets = [selection] if isinstance(selection, str) else list(selection)
    matched = [
        f for f in all_folders
        if any(extract_sample_id(f) == str(t) or str(t) in f for t in targets)
    ]
    if not matched:
        raise FileNotFoundError(f"No folders matched selection={selection!r} in {datapath}")
    return matched


def load_stack(
    folder_path: str,
    input_subfolder: str = "background-corrected",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads a (N_E, H, W) TIFF stack sorted by strictly ascending energy.
    Applies Keithley I0 normalization only when loading raw 'drift-correction' stacks.
    """
    tiff_dir = os.path.join(folder_path, input_subfolder)
    if not os.path.isdir(tiff_dir):
        raise FileNotFoundError(f"Input subfolder not found: {tiff_dir}")

    tiff_files = sorted(
        f for f in os.listdir(tiff_dir)
        if not f.startswith("._") and f.lower().endswith((".tif", ".tiff"))
    )
    if len(tiff_files) < 5:
        raise RuntimeError(f"Fewer than 5 TIFF frames in {tiff_dir}")

    frames: List[np.ndarray] = []
    parsed_energies: List[Optional[float]] = []
    for fname in tiff_files:
        frames.append(tiff.imread(os.path.join(tiff_dir, fname)).astype(np.float32))
        parsed_energies.append(extract_energy_from_filename(fname))

    stack = np.stack(frames, axis=0)
    scan_file = os.path.join(folder_path, "scan_1.txt")

    if all(e is not None for e in parsed_energies):
        energies = np.array(parsed_energies, dtype=np.float64)
    else:
        if not os.path.isfile(scan_file):
            raise FileNotFoundError(f"Cannot infer energies from filenames and missing {scan_file}")
        energies = np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=0, dtype=np.float64)
        n = min(len(stack), len(energies))
        stack = stack[:n]
        energies = energies[:n]

    if input_subfolder.lower() == "drift-correction" and os.path.isfile(scan_file):
        keithley = np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=4, dtype=np.float64)
        n = min(len(stack), len(energies), len(keithley))
        keithley = np.where(np.abs(keithley[:n]) > 1e-12, keithley[:n], np.nan)
        stack = (stack[:n] / keithley[:, None, None]).astype(np.float32)
        energies = energies[:n]

    # Sort ascending & deduplicate identical energies
    order = np.argsort(energies)
    energies = energies[order]
    stack = stack[order]

    if not np.all(np.diff(energies) > 0):
        unique_e, inv = np.unique(energies, return_inverse=True)
        dedup = np.empty((len(unique_e), stack.shape[1], stack.shape[2]), dtype=np.float32)
        for k in range(len(unique_e)):
            dedup[k] = np.nanmean(stack[inv == k], axis=0)
        energies, stack = unique_e, dedup

    return energies, stack


def compute_valid_mask(stack: np.ndarray, dead_left_cols: int = 10) -> np.ndarray:
    """Excludes NaN/Inf pixels, dead left detector columns, and drift-zero borders."""
    finite_mask = np.all(np.isfinite(stack), axis=0)
    any_zero = np.any(stack == 0, axis=0)
    all_zero = np.all(stack == 0, axis=0)

    if np.mean(finite_mask & ~any_zero) > 0.35:
        valid = finite_mask & ~any_zero
    else:
        valid = finite_mask & ~all_zero

    valid = ndimage.binary_fill_holes(valid) & finite_mask
    if dead_left_cols > 0:
        valid[:, :dead_left_cols] = False
    return valid


def bin_stack_spatial(
    stack: np.ndarray,
    valid_mask: np.ndarray,
    bin_size: int = 16,
    min_valid_fraction: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bins (N_E, H, W) into superpixels using valid pixels only and exact valid centroids."""
    n_e, h, w = stack.shape
    hb, wb = h // bin_size, w // bin_size
    hc, wc = hb * bin_size, wb * bin_size

    sub_s = stack[:, :hc, :wc].reshape(n_e, hb, bin_size, wb, bin_size)
    sub_m = valid_mask[:hc, :wc].reshape(hb, bin_size, wb, bin_size)

    counts = sub_m.sum(axis=(1, 3))
    bin_ok = counts >= (min_valid_fraction * bin_size * bin_size)
    denom = np.maximum(counts, 1).astype(np.float64)

    safe_s = np.where(sub_m[None, :, :, :, :], np.nan_to_num(sub_s, nan=0.0), 0.0)
    binned = (safe_s.sum(axis=(2, 4)) / denom[None, :, :]).astype(np.float64)
    binned[:, ~bin_ok] = np.nan

    yy_full, xx_full = np.mgrid[0:hc, 0:wc]
    xx_b = xx_full.reshape(hb, bin_size, wb, bin_size).astype(np.float64)
    yy_b = yy_full.reshape(hb, bin_size, wb, bin_size).astype(np.float64)
    gx = np.where(sub_m, xx_b, 0.0).sum(axis=(1, 3)) / denom
    gy = np.where(sub_m, yy_b, 0.0).sum(axis=(1, 3)) / denom

    return binned, bin_ok, gx, gy


def _parabolic_peak(energies: np.ndarray, spec: np.ndarray, k: int) -> float:
    """General 3-point quadratic peak refinement supporting non-uniform energy steps."""
    e0 = float(energies[k])
    if k <= 0 or k >= len(energies) - 1:
        return e0
    hm = float(energies[k - 1] - e0)
    hp = float(energies[k + 1] - e0)
    dm = float(spec[k - 1] - spec[k])
    dp = float(spec[k + 1] - spec[k])
    if abs(hm) < 1e-12 or abs(hp) < 1e-12 or abs(hp - hm) < 1e-12:
        return e0
    aa = (dp / hp - dm / hm) / (hp - hm)
    bb = dp / hp - aa * hp
    if aa >= -1e-12:
        return e0
    delta = float(np.clip(-bb / (2.0 * aa), 0.5 * hm, 0.5 * hp))
    return e0 + delta


def _otsu_threshold(values: np.ndarray, nbins: int = 128) -> float:
    """1D Otsu threshold on finite 1D values."""
    vals = values[np.isfinite(values)]
    if len(vals) < 4 or np.ptp(vals) < 1e-12:
        return float(np.median(vals)) if len(vals) else 0.0
    hist, edges = np.histogram(vals, bins=nbins)
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    idx = int(np.argmax(between))
    return float(centers[idx])


def detect_shifted_peak_window(
    energies: np.ndarray,
    binned: np.ndarray,
    bin_ok: np.ndarray,
    is_ni: bool,
) -> Tuple[float, Tuple[float, float], Tuple[float, float]]:
    """
    Data-driven, shift-invariant white-line detection (works even if the beamline
    shifted the spectrum by several eV or >10 eV).

    Returns:
        e_peak_global: Detected global primary L3 (Ni) or M3 (Ru) peak energy (eV)
        search_window: (w_lo, w_hi) around e_peak_global
        pre_window:    (pre_lo, pre_hi) baseline energy interval before the edge
    """
    valid_specs = binned[:, bin_ok]  # (N_E, N_valid_bins)
    if valid_specs.shape[1] == 0:
        raise RuntimeError("No valid binned superpixels found in valid_mask.")

    # Use top 15% highest-contrast bins across the ENTIRE energy scan so sparse Ni
    # particles dominate over empty substrate regardless of peak energy position.
    trim = 2 if len(energies) > 12 else 0
    core_specs = valid_specs[trim:len(energies) - trim] if trim else valid_specs
    bin_contrast = np.nanpercentile(core_specs, 95, axis=0) - np.nanpercentile(core_specs, 15, axis=0)
    finite_c = np.isfinite(bin_contrast)
    if not np.any(finite_c):
        raise RuntimeError("All binned spectra contain non-finite values.")

    top_thresh = np.percentile(bin_contrast[finite_c], 85.0)
    top_sel = finite_c & (bin_contrast >= top_thresh)
    rep_spec = np.nanmean(valid_specs[:, top_sel], axis=1)

    # Smooth gently to suppress single-frame spikes without moving the peak
    de_med = float(np.median(np.diff(energies)))
    sigma_pts = max(0.8, min(2.0, 0.25 / max(de_med, 1e-6)))
    smooth = ndimage.gaussian_filter1d(rep_spec, sigma=sigma_pts, mode="nearest")

    # Exclude secondary L2 / M2 edge (~17-22 eV higher) if the scan is wide enough
    e_span = float(energies[-1] - energies[0])
    e_upper_primary = energies[0] + 0.62 * e_span if e_span > 25.0 else energies[-1]
    primary_mask = (energies >= energies[0] + 1.5 * de_med) & (energies <= e_upper_primary)
    if int(np.sum(primary_mask)) < 5:
        primary_mask = np.ones(len(energies), dtype=bool)

    dyn_range = float(np.nanpercentile(smooth[primary_mask], 98) - np.nanpercentile(smooth[primary_mask], 10))
    peaks, props = signal.find_peaks(smooth, prominence=max(0.15 * dyn_range, 1e-9))

    # Keep peaks strictly inside the primary edge region
    prim_peaks = [p for p in peaks if primary_mask[p] and (1 <= p <= len(energies) - 2)]
    if prim_peaks:
        prom_map = {int(p): float(pr) for p, pr in zip(peaks, props["prominences"])}
        max_prom = max(prom_map[p] for p in prim_peaks)
        strong = [p for p in prim_peaks if prom_map[p] >= 0.35 * max_prom]
        if is_ni:
            # Lowest-energy strong peak in the L3 region locks onto the main L3 peak
            # rather than the ~2 eV higher Ni2+ multiplet.
            k_best = min(strong)
        else:
            # Dominant M3 peak for Ru
            k_best = max(strong, key=lambda p: prom_map[p])
    else:
        # Fallback: argmax inside primary region
        prim_idx = np.where(primary_mask)[0]
        k_best = int(prim_idx[int(np.argmax(smooth[prim_idx]))])

    e_peak_global = _parabolic_peak(energies, smooth, k_best)

    # Build search window relative to the detected peak
    if is_ni:
        w_lo = max(float(energies[0]), e_peak_global - 2.5)
        w_hi = min(float(energies[-1]), e_peak_global + 1.8)
    else:
        w_lo = max(float(energies[0]), e_peak_global - 4.0)
        w_hi = min(float(energies[-1]), e_peak_global + 4.0)

    # Build pre-edge baseline window relative to the detected peak
    pre_lo = max(float(energies[0]), e_peak_global - 10.0)
    pre_hi = max(pre_lo + 3.0 * de_med, e_peak_global - 3.5)
    pre_mask = (energies >= pre_lo) & (energies <= pre_hi)
    if int(np.sum(pre_mask)) < 4:
        # Fallback if the shifted peak sits very close to the scan's lower boundary:
        # use the lowest-energy 15% of frames (at least 4 frames)
        n_pre = max(4, int(0.15 * len(energies)))
        pre_lo = float(energies[0])
        pre_hi = float(energies[min(n_pre - 1, len(energies) - 1)])

    return float(e_peak_global), (float(w_lo), float(w_hi)), (float(pre_lo), float(pre_hi))


def _find_bin_peak_padded(
    energies: np.ndarray,
    spec: np.ndarray,
    search_window: Tuple[float, float],
    is_ni: bool,
    pad_ev: float = 2.5,
) -> float:
    """
    Smooths a padded energy slice BEFORE searching inside search_window so
    neighboring shoulders (like Ni2+) cannot create fake boundary maxima.
    """
    pad_mask = (energies >= search_window[0] - pad_ev) & (energies <= search_window[1] + pad_ev)
    idx_pad = np.where(pad_mask)[0]
    if len(idx_pad) < 5:
        return np.nan

    e_pad = energies[idx_pad]
    s_pad = spec[idx_pad]
    if not np.all(np.isfinite(s_pad)):
        return np.nan

    de_med = float(np.median(np.diff(e_pad)))
    sigma_pts = max(0.8, min(2.0, (0.25 if is_ni else 0.45) / max(de_med, 1e-6)))
    s_smooth = ndimage.gaussian_filter1d(s_pad, sigma=sigma_pts, mode="nearest")

    in_win = (e_pad >= search_window[0]) & (e_pad <= search_window[1])
    peaks, props = signal.find_peaks(s_smooth, prominence=1e-9)
    win_peaks = [
        (int(p), float(pr))
        for p, pr in zip(peaks, props["prominences"])
        if in_win[p] and (1 <= p <= len(e_pad) - 2)
    ]

    if not win_peaks:
        return np.nan

    if is_ni:
        # Prefer the lowest-energy strong peak inside the L3 window (avoids Ni2+ pull)
        max_pr = max(pr for _, pr in win_peaks)
        strong = [p for p, pr in win_peaks if pr >= 0.35 * max_pr]
        k_best = min(strong)
    else:
        k_best = max(win_peaks, key=lambda item: item[1])[0]

    return _parabolic_peak(e_pad, s_smooth, k_best)


def fit_dispersion_plane_fiji_style(
    energies: np.ndarray,
    stack: np.ndarray,
    valid_mask: np.ndarray,
    bin_size: int = 16,
    mad_clip: float = 3.5,
    min_bins_required: int = 6,
) -> DispersionPlane:
    """
    Shift-invariant particle selection + 2D linear plane fit anchored at detector center.
    - Ni (> 600 eV): Log-Otsu particle selection on the dynamically detected L3 jump.
    - Ru (<= 600 eV): Unconstrained valid FOV bins around the dynamically detected M3 peak.
    """
    _, h, w = stack.shape
    xc, yc = 0.5 * w, 0.5 * h
    is_ni = float(np.mean(energies)) > 600.0

    binned, bin_ok, gx, gy = bin_stack_spatial(stack, valid_mask, bin_size=bin_size)

    # 1. Shift-invariant white-line & pre-edge detection
    e_peak_global, base_win, pre_win = detect_shifted_peak_window(energies, binned, bin_ok, is_ni=is_ni)
    pre_mask = (energies >= pre_win[0]) & (energies <= pre_win[1])
    jump_band = (energies >= e_peak_global - (2.5 if is_ni else 4.0)) & (
        energies <= e_peak_global + (3.5 if is_ni else 4.5)
    )
    if not np.any(jump_band):
        jump_band = np.ones(len(energies), dtype=bool)

    # 2. Bin selection (Log-Otsu for Ni particles, full valid FOV for Ru)
    pre_level = np.nanmedian(binned[pre_mask], axis=0)
    peak_level = np.nanmax(binned[jump_band], axis=0)
    jump_map = peak_level - pre_level

    # Noise estimate from pre-edge (or full scan fallback)
    noise_src = binned[pre_mask] if int(np.sum(pre_mask)) >= 5 else binned
    diffs = np.diff(noise_src, axis=0)
    mad_d = np.nanmedian(np.abs(diffs - np.nanmedian(diffs, axis=0, keepdims=True)), axis=0)
    sigma_map = np.maximum((mad_d / 0.6745) / np.sqrt(2.0), 1e-12)
    snr_map = jump_map / sigma_map

    if is_ni:
        pos_mask = bin_ok & np.isfinite(jump_map) & (jump_map > 0)
        if not np.any(pos_mask):
            raise RuntimeError(
                f"No positive absorption jump detected around auto-detected peak {e_peak_global:.2f} eV."
            )
        log_jump = np.log1p(np.maximum(jump_map, 0.0))
        otsu_t = _otsu_threshold(log_jump[pos_mask])
        sel_mask = pos_mask & (log_jump >= otsu_t) & (snr_map >= 3.0)

        # Fallback if Log-Otsu is overly aggressive on sparse or very bright outliers
        if int(np.sum(sel_mask)) < max(min_bins_required, 10):
            cand = pos_mask & (snr_map >= 3.0)
            if int(np.sum(cand)) >= min_bins_required:
                p_cut = np.percentile(jump_map[cand], 70.0)
                sel_mask = cand & (jump_map >= p_cut)
            else:
                # Last resort: top 25 valid bins by jump
                valid_idx = np.where(pos_mask)
                order = np.argsort(jump_map[valid_idx])[::-1][:max(min_bins_required, 25)]
                sel_mask = np.zeros_like(bin_ok, dtype=bool)
                sel_mask[valid_idx[0][order], valid_idx[1][order]] = True
    else:
        sel_mask = bin_ok & np.isfinite(jump_map) & (jump_map > 0) & (snr_map >= 2.0)
        if int(np.sum(sel_mask)) < min_bins_required:
            sel_mask = bin_ok & np.isfinite(jump_map)

    # 3. Per-bin peak detection with automatic window widening if dispersion shift is wide
    candidate_windows: List[Tuple[float, float]] = [base_win]
    if is_ni:
        candidate_windows.extend([
            (max(float(energies[0]), e_peak_global - 3.5), min(float(energies[-1]), e_peak_global + 2.8)),
            (max(float(energies[0]), e_peak_global - 5.0), min(float(energies[-1]), e_peak_global + 4.0)),
        ])
    else:
        candidate_windows.extend([
            (max(float(energies[0]), e_peak_global - 6.0), min(float(energies[-1]), e_peak_global + 6.0)),
            (max(float(energies[0]), e_peak_global - 8.0), min(float(energies[-1]), e_peak_global + 8.0)),
        ])

    rs, cs = np.where(sel_mask)
    best_pts: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
        np.array([]), np.array([]), np.array([]), np.array([], dtype=int), np.array([], dtype=int)
    )
    used_win = base_win

    for win in candidate_windows:
        xs_l, ys_l, es_l, rr_l, cc_l = [], [], [], [], []
        for r, c in zip(rs, cs):
            ep = _find_bin_peak_padded(energies, binned[:, r, c], win, is_ni=is_ni)
            if np.isfinite(ep):
                xs_l.append(gx[r, c])
                ys_l.append(gy[r, c])
                es_l.append(ep)
                rr_l.append(r)
                cc_l.append(c)
        if len(es_l) > len(best_pts[2]):
            best_pts = (
                np.asarray(xs_l, dtype=np.float64),
                np.asarray(ys_l, dtype=np.float64),
                np.asarray(es_l, dtype=np.float64),
                np.asarray(rr_l, dtype=int),
                np.asarray(cc_l, dtype=int),
            )
            used_win = win
        if len(es_l) >= max(min_bins_required, 12):
            break

    x_pts, y_pts, e_pts, r_pts, c_pts = best_pts
    if len(e_pts) < min_bins_required:
        raise RuntimeError(
            f"Only {len(e_pts)} valid peak bins detected around {e_peak_global:.2f} eV "
            f"(window {used_win[0]:.2f}-{used_win[1]:.2f} eV; scan {energies[0]:.2f}-{energies[-1]:.2f} eV)."
        )

    # 4. 2D linear plane fit + MAD outlier rejection
    design = np.column_stack([x_pts, y_pts, np.ones_like(x_pts)])
    if np.linalg.matrix_rank(design) < 3:
        raise RuntimeError("Detected bins are collinear; cannot determine a 2D dispersion plane.")

    coeffs, _, _, _ = np.linalg.lstsq(design, e_pts, rcond=None)
    resid = e_pts - design @ coeffs
    med_r = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med_r)))

    inlier_mask = np.ones(len(e_pts), dtype=bool)
    if mad > 1e-9:
        cand_inliers = np.abs(resid - med_r) <= (mad_clip * 1.4826 * mad)
        if int(np.sum(cand_inliers)) >= min_bins_required and np.linalg.matrix_rank(design[cand_inliers]) == 3:
            inlier_mask = cand_inliers
            coeffs, _, _, _ = np.linalg.lstsq(design[inlier_mask], e_pts[inlier_mask], rcond=None)

    x_in = x_pts[inlier_mask]
    y_in = y_pts[inlier_mask]
    e_in = e_pts[inlier_mask]
    r_in = r_pts[inlier_mask]
    c_in = c_pts[inlier_mask]

    a, b, c = [float(v) for v in coeffs]
    e_pred = a * x_in + b * y_in + c
    ss_res = float(np.sum((e_in - e_pred) ** 2))
    ss_tot = float(np.sum((e_in - np.mean(e_in)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    rms_ev = float(np.sqrt(np.mean((e_in - e_pred) ** 2)))

    # Anchor delta_E = 0 at the geometric detector center (W/2, H/2)
    e_ref = float(a * xc + b * yc + c)

    final_bin_mask = np.zeros_like(bin_ok, dtype=bool)
    final_bin_mask[r_in, c_in] = True

    return DispersionPlane(
        a=a,
        b=b,
        c=c,
        e_ref=e_ref,
        xc=xc,
        yc=yc,
        r_squared=r_squared,
        rms_ev=rms_ev,
        e_peak_global=e_peak_global,
        search_window=used_win,
        pre_window=pre_win,
        bin_x=x_in,
        bin_y=y_in,
        bin_e=e_in,
        selected_bin_mask=final_bin_mask,
    )


def align_stack_linear_trimmed(
    energies: np.ndarray,
    stack: np.ndarray,
    plane: DispersionPlane,
    valid_mask: np.ndarray,
    edge_mode: Literal["crop", "clamp", "nan"] = "crop",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized linear interpolation along the energy axis.
    At target energy e_t, samples raw stack at e_need = e_t - delta_E(x, y).
    """
    n_e, h, w = stack.shape
    yy, xx = np.mgrid[0:h, 0:w]
    delta_e = plane.energy_offset(xx, yy)

    active_delta = delta_e[valid_mask] if np.any(valid_mask) else delta_e
    if edge_mode == "crop":
        e_low = float(energies[0] + np.max(active_delta))
        e_high = float(energies[-1] + np.min(active_delta))
        target_energies = energies[(energies >= e_low - 1e-9) & (energies <= e_high + 1e-9)]
        if len(target_energies) < 2:
            raise ValueError(
                f"Cropped range [{e_low:.2f}, {e_high:.2f}] eV leaves < 2 frames "
                f"(delta_E span: [{np.min(active_delta):.2f}, {np.max(active_delta):.2f}] eV)."
            )
    else:
        target_energies = energies.copy()

    aligned = np.empty((len(target_energies), h, w), dtype=np.float32)
    for k, e_t in enumerate(target_energies):
        e_need = e_t - delta_e
        out_low = e_need < (energies[0] - 1e-9)
        out_high = e_need > (energies[-1] + 1e-9)

        idx_hi = np.clip(np.searchsorted(energies, e_need, side="right"), 1, n_e - 1)
        idx_lo = idx_hi - 1

        e_lo = energies[idx_lo]
        e_hi = energies[idx_hi]
        wt = np.clip((e_need - e_lo) / np.maximum(e_hi - e_lo, 1e-12), 0.0, 1.0)

        v_lo = stack[idx_lo, yy, xx]
        v_hi = stack[idx_hi, yy, xx]
        slc = v_lo + wt * (v_hi - v_lo)

        if edge_mode == "nan":
            slc[out_low | out_high] = np.nan
        elif edge_mode == "clamp":
            slc[out_low] = stack[0][out_low]
            slc[out_high] = stack[-1][out_high]

        aligned[k] = slc.astype(np.float32)

    aligned[:, ~valid_mask] = 0.0
    return target_energies, aligned


def _upsample_bin_mask(bin_mask: np.ndarray, bin_size: int, h: int, w: int) -> np.ndarray:
    up = np.repeat(np.repeat(bin_mask, bin_size, axis=0), bin_size, axis=1)
    out = np.zeros((h, w), dtype=bool)
    out[:up.shape[0], :up.shape[1]] = up
    return out


def plot_qc(
    sample_id: str,
    element: str,
    energies_raw: np.ndarray,
    stack_raw: np.ndarray,
    energies_corr: np.ndarray,
    stack_corr: np.ndarray,
    plane: DispersionPlane,
    valid_mask: np.ndarray,
    bin_size: int = 16,
    save_path: Optional[str] = None,
    show_plot: bool = True,
) -> Tuple[float, float, float, float]:
    """
    4-panel QC figure:
      1. Peak-energy frame + selected cyan bins
      2. Relative Peak Energy (E_peak - E_ref): red = higher peak, blue = lower peak
      3. High-E vs Low-E end spectra before alignment
      4. High-E vs Low-E end spectra after alignment
    Returns (e_hi_before, e_lo_before, e_hi_after, e_lo_after).
    """
    _, h, w = stack_raw.shape
    yy, xx = np.mgrid[0:h, 0:w]
    peak_rel = np.where(valid_mask, plane.evaluate_peak(xx, yy) - plane.e_ref, np.nan)

    # Build High-E and Low-E end pixel masks from the top/bottom 20% of selected bins
    sel_px = _upsample_bin_mask(plane.selected_bin_mask, bin_size, h, w) & valid_mask
    proj = plane.evaluate_peak(xx, yy)
    vals = proj[sel_px]
    p20, p80 = np.nanpercentile(vals, [20.0, 80.0])
    hi_mask = sel_px & (proj >= p80)
    lo_mask = sel_px & (proj <= p20)

    spec_hi_raw = np.nanmean(stack_raw[:, hi_mask], axis=1)
    spec_lo_raw = np.nanmean(stack_raw[:, lo_mask], axis=1)
    spec_hi_cor = np.nanmean(stack_corr[:, hi_mask], axis=1)
    spec_lo_cor = np.nanmean(stack_corr[:, lo_mask], axis=1)

    is_ni = (element == "Ni")
    e_hi_b = _find_bin_peak_padded(energies_raw, spec_hi_raw, plane.search_window, is_ni=is_ni)
    e_lo_b = _find_bin_peak_padded(energies_raw, spec_lo_raw, plane.search_window, is_ni=is_ni)
    e_hi_a = _find_bin_peak_padded(energies_corr, spec_hi_cor, plane.search_window, is_ni=is_ni)
    e_lo_a = _find_bin_peak_padded(energies_corr, spec_lo_cor, plane.search_window, is_ni=is_ni)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    fig.subplots_adjust(hspace=0.32, wspace=0.28)

    # Panel 1: Single frame at detected peak energy + selected bins
    k_frame = int(np.argmin(np.abs(energies_raw - plane.e_peak_global)))
    frame_img = np.where(valid_mask, stack_raw[k_frame], np.nan)
    vmin, vmax = np.nanpercentile(frame_img[valid_mask], [2, 99])
    im0 = axes[0, 0].imshow(frame_img, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 0].scatter(plane.bin_x, plane.bin_y, s=10, c="cyan", edgecolors="none", alpha=0.85)
    axes[0, 0].set_title(
        f"{sample_id} | {element} Frame at {energies_raw[k_frame]:.2f} eV\n"
        f"Selected bins: {len(plane.bin_e)}"
    )
    axes[0, 0].set_xlabel("X (px)")
    axes[0, 0].set_ylabel("Y (px)")
    div0 = make_axes_locatable(axes[0, 0])
    plt.colorbar(im0, cax=div0.append_axes("right", size="4%", pad=0.08), label="Intensity (a.u.)")

    # Panel 2: Relative Peak Energy Map (E_peak - E_ref), 0..1 relative axes
    vmax_abs = max(float(np.nanpercentile(np.abs(peak_rel[valid_mask]), 99)), 0.05)
    im1 = axes[0, 1].imshow(
        peak_rel, cmap="coolwarm", vmin=-vmax_abs, vmax=+vmax_abs, extent=[0.0, 1.0, 1.0, 0.0]
    )
    axes[0, 1].set_title(
        f"Measured Peak Energy (E_peak - E_ref) | R2={plane.r_squared:.3f}, RMS={plane.rms_ev:.3f} eV\n"
        f"Fiji shift: a={plane.a_corr:+.6f}, b={plane.b_corr:+.6f} eV/px"
    )
    axes[0, 1].set_xlabel("Relative X")
    axes[0, 1].set_ylabel("Relative Y")
    div1 = make_axes_locatable(axes[0, 1])
    plt.colorbar(im1, cax=div1.append_axes("right", size="4%", pad=0.08), label="E_peak - E_ref (eV)")

    # Zoom spectral panels around the detected peak
    zoom_lo = max(float(energies_raw[0]), plane.e_peak_global - (6.0 if is_ni else 10.0))
    zoom_hi = min(float(energies_raw[-1]), plane.e_peak_global + (8.0 if is_ni else 12.0))

    # Panel 3: Before alignment
    axes[1, 0].plot(energies_raw, spec_hi_raw, label=f"High-E end (pk={e_hi_b:.2f} eV)", color="tab:red")
    axes[1, 0].plot(energies_raw, spec_lo_raw, label=f"Low-E end (pk={e_lo_b:.2f} eV)", color="tab:blue")
    axes[1, 0].axvline(plane.e_ref, color="black", linestyle="--", lw=1.0, label=f"Center E_ref={plane.e_ref:.2f} eV")
    axes[1, 0].set_xlim(zoom_lo, zoom_hi)
    axes[1, 0].set_title("Before Alignment")
    axes[1, 0].set_xlabel("Nominal Energy (eV)")
    axes[1, 0].set_ylabel("Intensity (a.u.)")
    axes[1, 0].legend(fontsize=8.5)
    axes[1, 0].grid(alpha=0.25)

    # Panel 4: After alignment
    axes[1, 1].plot(energies_corr, spec_hi_cor, label=f"High-E end (pk={e_hi_a:.2f} eV)", color="tab:red")
    axes[1, 1].plot(energies_corr, spec_lo_cor, label=f"Low-E end (pk={e_lo_a:.2f} eV)", color="tab:blue")
    axes[1, 1].axvline(plane.e_ref, color="black", linestyle="--", lw=1.0, label=f"Center E_ref={plane.e_ref:.2f} eV")
    axes[1, 1].set_xlim(zoom_lo, zoom_hi)
    axes[1, 1].set_title("After Alignment")
    axes[1, 1].set_xlabel("Aligned Energy (eV)")
    axes[1, 1].set_ylabel("Intensity (a.u.)")
    axes[1, 1].legend(fontsize=8.5)
    axes[1, 1].grid(alpha=0.25)

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return e_hi_b, e_lo_b, e_hi_a, e_lo_a


def run_energy_alignment(
    datapath: str,
    selection: Optional[Union[str, Sequence[str]]] = "1808",
    input_subfolder: str = "background-corrected",
    output_subfolder: str = "energy-corrected",
    bin_size: int = 16,
    edge_mode: Literal["crop", "clamp", "nan"] = "crop",
    save_qc: bool = True,
    show_plots: Optional[bool] = None,
) -> None:
    """Runs shift-invariant Fiji-style 2D dispersion alignment on selected folders."""
    folders = select_measurement_folders(datapath, selection=selection)
    if show_plots is None:
        show_plots = (len(folders) == 1)

    for folder_name in folders:
        folder_path = os.path.join(datapath, folder_name)
        sample_id = extract_sample_id(folder_name)
        try:
            energies, stack = load_stack(folder_path, input_subfolder=input_subfolder)
            element = "Ni" if float(np.mean(energies)) > 600.0 else "Ru"
            valid_mask = compute_valid_mask(stack, dead_left_cols=10)

            plane = fit_dispersion_plane_fiji_style(
                energies=energies,
                stack=stack,
                valid_mask=valid_mask,
                bin_size=bin_size,
            )

            e_corr, s_corr = align_stack_linear_trimmed(
                energies=energies,
                stack=stack,
                plane=plane,
                valid_mask=valid_mask,
                edge_mode=edge_mode,
            )

            out_dir = os.path.join(folder_path, output_subfolder)
            os.makedirs(out_dir, exist_ok=True)
            np.savetxt(
                os.path.join(out_dir, "energies_aligned.txt"),
                e_corr,
                header="Energy_eV",
                fmt="%.6f",
            )
            for idx, (e_val, frame) in enumerate(zip(e_corr, s_corr)):
                out_name = f"{sample_id}_ecorr_{idx:03d}_{e_val:.1f}.tiff"
                tiff.imwrite(os.path.join(out_dir, out_name), frame.astype(np.float32))

            qc_path = os.path.join(out_dir, f"{sample_id}_dispersion_qc.png") if save_qc else None
            e_hi_b, e_lo_b, e_hi_a, e_lo_a = plot_qc(
                sample_id=sample_id,
                element=element,
                energies_raw=energies,
                stack_raw=stack,
                energies_corr=e_corr,
                stack_corr=s_corr,
                plane=plane,
                valid_mask=valid_mask,
                bin_size=bin_size,
                save_path=qc_path,
                show_plot=show_plots,
            )

            print(
                f"[{sample_id}] {element} | Auto-peak={plane.e_peak_global:.2f} eV "
                f"(win={plane.search_window[0]:.2f}-{plane.search_window[1]:.2f} eV, "
                f"pre={plane.pre_window[0]:.2f}-{plane.pre_window[1]:.2f} eV) | "
                f"bins={len(plane.bin_e)}"
            )
            print(
                f"[{sample_id}] Fiji shift: a={plane.a_corr:+.6f}, b={plane.b_corr:+.6f} eV/px | "
                f"Center E_ref={plane.e_ref:.2f} eV | R2={plane.r_squared:.4f} | RMS={plane.rms_ev:.4f} eV | "
                f"Frames: {len(energies)} -> {len(e_corr)} ({e_corr[0]:.2f}-{e_corr[-1]:.2f} eV)"
            )
            print(
                f"[{sample_id}] Peak check: Before {e_hi_b:.2f} vs {e_lo_b:.2f} eV "
                f"(gap={e_hi_b - e_lo_b:+.2f} eV) -> After {e_hi_a:.2f} vs {e_lo_a:.2f} eV "
                f"(gap={e_hi_a - e_lo_a:+.2f} eV)"
            )
        except Exception as exc:
            print(f"[{sample_id}] ERROR ({folder_name}): {exc}")


if __name__ == "__main__":
    run_energy_alignment(
        datapath=r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real",
        selection="1808",           # Change to "all" once 1808 is verified
        input_subfolder="background-corrected",
        output_subfolder="energy-corrected",
        bin_size=16,
        edge_mode="crop",
    )