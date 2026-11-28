import os
import re
import warnings
from typing import List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as signal
import tifffile as tiff


def sample_id_from_name(name: str) -> str:
    base = os.path.basename(os.path.normpath(name))
    m = re.match(r"^\d{8}_(\d{4})(?:_|$)", base)
    return m.group(1) if m else base


def _natural_key(text: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", text)]


def select_folders(
    datapath: str,
    selection: Optional[Union[str, int, Sequence[Union[str, int]]]] = "all",
) -> List[str]:
    folders = sorted(
        f for f in os.listdir(datapath)
        if not f.startswith("._") and os.path.isdir(os.path.join(datapath, f))
    )
    if selection is None or (isinstance(selection, str) and selection.strip().lower() == "all"):
        return folders

    if isinstance(selection, str) and selection.strip().lower() == "interactive":
        for i, f in enumerate(folders, 1):
            print(f"  [{i:2d}] {sample_id_from_name(f)} | {f}")
        raw = input("Enter 'all', sample IDs (e.g. 1756, 1779), or list numbers: ").strip()
        if not raw or raw.lower() == "all":
            return folders
        tokens: List[Union[str, int]] = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tokens = [selection] if isinstance(selection, (str, int)) else list(selection)

    chosen, seen = [], set()
    for t in tokens:
        s = str(t).strip()
        hits = [f for f in folders if sample_id_from_name(f) == s or f == s]
        if not hits and s.isdigit() and 1 <= int(s) <= len(folders):
            hits = [folders[int(s) - 1]]
        for h in hits:
            if h not in seen:
                chosen.append(h)
                seen.add(h)
    if not chosen:
        raise ValueError(f"No folders matched selection={selection!r} in '{datapath}'.")
    return chosen


def load_stack(folder_path: str, input_subfolder: str) -> Tuple[np.ndarray, np.ndarray]:
    tiff_dir = os.path.join(folder_path, input_subfolder)
    if not os.path.isdir(tiff_dir):
        raise FileNotFoundError(f"missing '{input_subfolder}' folder")

    files = sorted(
        (f for f in os.listdir(tiff_dir) if not f.startswith("._") and f.lower().endswith((".tif", ".tiff"))),
        key=_natural_key,
    )
    imgs, energies_fn, valid_idx = [], [], []
    for idx, fname in enumerate(files):
        fpath = os.path.join(tiff_dir, fname)
        if os.path.getsize(fpath) == 0:
            continue
        try:
            imgs.append(tiff.imread(fpath).astype(np.float32))
        except Exception:
            continue
        valid_idx.append(idx)
        m = re.search(r"_(\d+(?:\.\d+)?)\.tiff?$", fname, re.IGNORECASE)
        if m and float(m.group(1)) >= 200.0:
            energies_fn.append(float(m.group(1)))

    if len(imgs) < 7:
        raise ValueError("< 7 valid TIFF frames")

    stack = np.asarray(imgs, dtype=np.float32)
    scan_file = os.path.join(folder_path, "scan_1.txt")

    if len(energies_fn) == len(imgs):
        energies = np.asarray(energies_fn, dtype=np.float64)
        idx_used = valid_idx
    else:
        if not os.path.isfile(scan_file):
            raise FileNotFoundError("cannot parse energies and scan_1.txt is missing")
        e_all = np.atleast_1d(np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=0))
        idx_used = [i for i in valid_idx if i < len(e_all)]
        energies, stack = e_all[idx_used], stack[: len(idx_used)]

    if input_subfolder == "drift-correction" and os.path.isfile(scan_file):
        k_all = np.atleast_1d(np.loadtxt(scan_file, delimiter=";", skiprows=1, usecols=4))
        idx_k = [i for i in idx_used if i < len(k_all)]
        k_vals = k_all[idx_k].astype(np.float32)
        if len(k_vals) >= 7 and not np.any(k_vals == 0):
            energies, stack = energies[: len(k_vals)], stack[: len(k_vals)] / k_vals[:, None, None]

    order = np.argsort(energies)
    energies, stack = energies[order], stack[order]
    if not np.all(np.diff(energies) > 0):
        uniq_e, inv = np.unique(energies, return_inverse=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stack = np.stack([np.nanmean(stack[inv == i], axis=0) for i in range(len(uniq_e))]).astype(np.float32)
        energies = uniq_e

    return energies, stack


def valid_pixel_mask(stack: np.ndarray, dead_left_cols: int = 10) -> np.ndarray:
    finite = np.all(np.isfinite(stack), axis=0)
    any_zero = np.any(stack == 0, axis=0)
    mask = (finite & ~any_zero) if np.mean(finite & ~any_zero) > 0.4 else (finite & ~np.all(stack == 0, axis=0))
    mask = ndimage.binary_fill_holes(mask) & finite
    if dead_left_cols > 0:
        mask[:, :dead_left_cols] = False
    return mask


def _parabolic_peak(e: np.ndarray, y: np.ndarray, k: int) -> float:
    """3-point parabolic sub-slice refinement around the snapped maximum index k."""
    e0 = float(e[k])
    if k <= 0 or k >= len(e) - 1:
        return e0
    hm, hp = float(e[k - 1] - e0), float(e[k + 1] - e0)
    if hm >= 0 or hp <= 0:
        return e0
    dm, dp = float(y[k - 1] - y[k]), float(y[k + 1] - y[k])
    a = (dp / hp - dm / hm) / (hp - hm)
    if a >= -1e-12:
        return e0
    b = dp / hp - a * hp
    return e0 + float(np.clip(-b / (2.0 * a), 0.5 * hm, 0.5 * hp))


def _log_otsu_threshold(values: np.ndarray) -> float:
    """Automatic log-compressed Otsu threshold separating Ni particles from background."""
    pos = values[np.isfinite(values) & (values > 0)]
    if len(pos) < 10:
        return 0.0
    scale = max(float(np.median(pos)), 1e-12)
    z = np.log1p(pos / scale)
    hist, edges = np.histogram(z, bins=128)
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])

    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return float(np.median(pos))
    mu0 = np.where(valid, m0 / np.maximum(w0, 1e-12), 0.0)
    mu1 = np.where(valid, (m0[-1] - m0) / np.maximum(w1, 1e-12), 0.0)
    z_thresh = float(centers[int(np.argmax(w0 * w1 * (mu0 - mu1) ** 2))])
    return float(scale * np.expm1(z_thresh))


def _find_seed_peak(energies: np.ndarray, spec: np.ndarray, is_ni: bool) -> float:
    """Finds the primary L3 (Ni) or M3 (Ru) peak on a center-averaged spectrum."""
    de = 0.02
    e_fine = np.arange(float(energies[0]), float(energies[-1]) + 1e-9, de)
    sigma = (0.18 if is_ni else 0.35) / de
    s_fine = ndimage.gaussian_filter1d(np.interp(e_fine, energies, spec), sigma=sigma, mode="nearest")
    detrend = s_fine - np.interp(e_fine, [e_fine[0], e_fine[-1]], [s_fine[0], s_fine[-1]])

    interior = (e_fine >= e_fine[0] + 1.5) & (e_fine <= e_fine[-1] - 1.5)
    idx_int = np.where(interior)[0] if np.any(interior) else np.arange(len(e_fine))
    dyn = float(np.max(detrend[idx_int]) - np.min(detrend[idx_int]))

    peaks, _ = signal.find_peaks(detrend, prominence=0.12 * dyn, distance=int(round(1.0 / de)))
    peaks = peaks[interior[peaks]]
    if not len(peaks):
        k_main = int(idx_int[int(np.argmax(detrend[idx_int]))])
    else:
        k_max = int(peaks[int(np.argmax(detrend[peaks]))])
        k_main = k_max
        if is_ni:
            h_max = float(detrend[k_max])
            lower = [
                int(kp) for kp in peaks
                if 1.2 <= (e_fine[k_max] - e_fine[kp]) <= 3.2 and detrend[kp] >= 0.40 * h_max
            ]
            if lower:
                k_main = max(lower, key=lambda kp: detrend[kp])
    return _parabolic_peak(e_fine, detrend, k_main)


def _snap_peak_energy(
    energies: np.ndarray,
    spec: np.ndarray,
    win_lo: float,
    win_hi: float,
    is_ni: bool,
    subslice_refine: bool = True,
) -> float:
    """Snaps to maximum intensity within [win_lo, win_hi], rejecting boundary hits."""
    idx = np.where((energies >= win_lo) & (energies <= win_hi))[0]
    if len(idx) < 3:
        return np.nan
    sub_e = energies[idx]
    if is_ni:
        sub_y = spec[idx]
    else:
        step = max(float(np.median(np.diff(energies))), 1e-3)
        sub_y = ndimage.gaussian_filter1d(spec, sigma=0.25 / step, mode="nearest")[idx]

    k = int(np.argmax(sub_y))
    if k == 0 or k == len(sub_e) - 1:
        return np.nan
    return _parabolic_peak(sub_e, sub_y, k) if subslice_refine else float(sub_e[k])


def _fit_plane_with_mad(
    x: np.ndarray, y: np.ndarray, e: np.ndarray, mad_clip: float = 2.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Unweighted least-squares 2D linear plane E = a*x + b*y + c with 1-pass MAD clipping."""
    design = np.column_stack([x, y, np.ones_like(x)])
    coeffs, _, _, _ = np.linalg.lstsq(design, e, rcond=None)
    res = e - design @ coeffs
    med_r = float(np.median(res))
    mad = float(np.median(np.abs(res - med_r)))
    inliers = np.ones(len(e), dtype=bool)
    if mad > 1e-9:
        inl = np.abs(res - med_r) <= mad_clip * 1.4826 * mad
        if int(np.sum(inl)) >= 4 and np.linalg.matrix_rank(design[inl]) == 3:
            inliers = inl
            coeffs, _, _, _ = np.linalg.lstsq(design[inl], e[inl], rcond=None)
    return coeffs, inliers


def fit_dispersion_plane(
    energies: np.ndarray,
    stack: np.ndarray,
    valid_mask: np.ndarray,
    is_ni: bool,
    bin_size: int = 16,
    subslice_refine: bool = True,
    mad_clip: float = 2.5,
) -> dict:
    """
    Replicates Fiji's Energy Shift Calibration (PEEM) without manual ROI selection:
      - Ni: auto-selects particle bins via log-Otsu on (L3 peak - pre-edge) with intensity-weighted centers.
      - Ru: uses all valid FOV bins (unconstrained to particles).
      - Fits measured peak plane E_peak(x, y) = a_peak*x + b_peak*y + c_peak via 2-pass max-intensity snap.
      - Stores both E_peak slopes and Fiji's correction-shift convention (a_corr = -a_peak, b_corr = -b_peak),
        where delta_E(x, y) = E_ref - E_peak(x, y) = a_corr*(x - xc) + b_corr*(y - yc).
    """
    n_e, h, w = stack.shape
    hb, wb = h // bin_size, w // bin_size
    hc, wc = hb * bin_size, wb * bin_size

    sub_s = stack[:, :hc, :wc].reshape(n_e, hb, bin_size, wb, bin_size)
    sub_m = valid_mask[:hc, :wc].reshape(hb, bin_size, wb, bin_size)
    counts = sub_m.sum(axis=(1, 3))
    bin_ok = counts >= 0.5 * bin_size * bin_size

    safe = np.where(sub_m[None, :, :, :, :], np.nan_to_num(sub_s, nan=0.0), 0.0)
    binned = (safe.sum(axis=(2, 4)) / np.maximum(counts[None, :, :], 1)).astype(np.float64)

    yy_full, xx_full = np.mgrid[0:hc, 0:wc]
    xx_b = xx_full.reshape(hb, bin_size, wb, bin_size).astype(np.float64)
    yy_b = yy_full.reshape(hb, bin_size, wb, bin_size).astype(np.float64)
    denom = np.maximum(counts, 1)
    gx = np.where(sub_m, xx_b, 0.0).sum(axis=(1, 3)) / denom
    gy = np.where(sub_m, yy_b, 0.0).sum(axis=(1, 3)) / denom

    xc, yc = 0.5 * w, 0.5 * h

    # Step 1: Locate primary peak near detector center
    r_norm = np.hypot((gx - xc) / (0.5 * w), (gy - yc) / (0.5 * h))
    seed_mask = (bin_ok & (r_norm <= 0.45)) if int(np.sum(bin_ok & (r_norm <= 0.45))) >= 12 else bin_ok
    seed_specs = binned[:, seed_mask]
    if is_ni:
        seed_ptp = np.ptp(seed_specs, axis=0)
        top_seed = seed_ptp >= np.percentile(seed_ptp, 75)
        center_med = np.median(seed_specs[:, top_seed if np.sum(top_seed) >= 4 else slice(None)], axis=1)
    else:
        center_med = np.median(seed_specs, axis=1)
    e_seed = _find_seed_peak(energies, center_med, is_ni=is_ni)

    # Step 2: Calibration bin selection (Ni = auto particles; Ru = all valid FOV bins)
    lo_j, hi_j = (2.2, 1.4) if is_ni else (4.0, 4.0)
    peak_band = (energies >= e_seed - lo_j) & (energies <= e_seed + hi_j)
    pre_mask = energies < (e_seed - (3.0 if is_ni else 5.0))
    if int(np.sum(pre_mask)) < 3:
        pre_mask = energies < (e_seed - lo_j)
    if not np.any(pre_mask):
        pre_mask = ~peak_band

    auto_thresh = np.nan
    if is_ni:
        bin_jump = np.full((hb, wb), np.nan)
        bin_snr = np.full((hb, wb), np.nan)
        for r, c in zip(*np.where(bin_ok)):
            sp = binned[:, r, c]
            if not np.all(np.isfinite(sp)):
                continue
            bg = float(np.median(sp[pre_mask]))
            jump = float(np.max(sp[peak_band])) - bg
            diffs = np.diff(sp[pre_mask]) if int(np.sum(pre_mask)) >= 3 else np.diff(sp)
            sigma = (float(np.median(np.abs(diffs - np.median(diffs)))) / 0.6745) / np.sqrt(2.0)
            bin_jump[r, c] = jump
            bin_snr[r, c] = jump / max(sigma, 1e-12)

        valid_j = bin_ok & np.isfinite(bin_jump) & (bin_jump > 0)
        if not np.any(valid_j):
            raise RuntimeError("No positive Ni L3 absorption jump detected.")
        auto_thresh = _log_otsu_threshold(bin_jump[valid_j])
        selected_bins = valid_j & (bin_jump >= auto_thresh) & (bin_snr >= 4.0)
        if int(np.sum(selected_bins)) < 12:
            auto_thresh = float(np.percentile(bin_jump[valid_j], 85))
            selected_bins = valid_j & (bin_jump >= auto_thresh)

        # Intensity-weighted (X, Y) particle center inside each Ni bin
        l3_img = np.nanmax(stack[peak_band], axis=0) - np.nanmedian(stack[pre_mask], axis=0)
        w_pix = np.where(
            sub_m,
            np.maximum(np.nan_to_num(l3_img[:hc, :wc], nan=0.0).reshape(hb, bin_size, wb, bin_size), 0.0),
            0.0,
        )
        w_sum = w_pix.sum(axis=(1, 3))
        gx = np.where(w_sum > 0, (w_pix * xx_b).sum(axis=(1, 3)) / np.maximum(w_sum, 1e-12), gx)
        gy = np.where(w_sum > 0, (w_pix * yy_b).sum(axis=(1, 3)) / np.maximum(w_sum, 1e-12), gy)
    else:
        selected_bins = bin_ok.copy()

    rows_s, cols_s = np.where(selected_bins)
    n_selected = len(rows_s)
    if n_selected < 4:
        raise RuntimeError(f"Only {n_selected} calibration bins available (< 4 needed).")

    # Step 3: Pass 1 - Snap to maximum intensity in primary window & fit initial plane
    win_lo, win_hi = e_seed - lo_j, e_seed + hi_j
    x1, y1, e1 = [], [], []
    for r, c in zip(rows_s, cols_s):
        ep = _snap_peak_energy(energies, binned[:, r, c], win_lo, win_hi, is_ni=is_ni, subslice_refine=subslice_refine)
        if np.isfinite(ep):
            x1.append(gx[r, c])
            y1.append(gy[r, c])
            e1.append(ep)
    if len(e1) < 4:
        raise RuntimeError(f"Only {len(e1)}/{n_selected} bins had an interior peak in [{win_lo:.2f}, {win_hi:.2f}] eV.")

    coeffs1, _ = _fit_plane_with_mad(np.asarray(x1), np.asarray(y1), np.asarray(e1), mad_clip=mad_clip)

    # Step 4: Pass 2 - Re-snap each bin around its Pass 1 plane prediction & refit
    tight_hw = 0.9 if is_ni else 2.0
    x2, y2, e2, rc2 = [], [], [], []
    for r, c in zip(rows_s, cols_s):
        x_c, y_c = float(gx[r, c]), float(gy[r, c])
        e_pred = float(coeffs1[0] * x_c + coeffs1[1] * y_c + coeffs1[2])
        ep = _snap_peak_energy(
            energies, binned[:, r, c], e_pred - tight_hw, e_pred + tight_hw,
            is_ni=is_ni, subslice_refine=subslice_refine,
        )
        if np.isfinite(ep):
            x2.append(x_c)
            y2.append(y_c)
            e2.append(ep)
            rc2.append((r, c))

    if len(e2) < 4:
        raise RuntimeError(f"Pass-2 peak snap kept only {len(e2)} bins (< 4 needed).")

    x_arr, y_arr, e_arr = np.asarray(x2), np.asarray(y2), np.asarray(e2)
    coeffs, inliers = _fit_plane_with_mad(x_arr, y_arr, e_arr, mad_clip=mad_clip)

    # Measured peak energy plane: E_peak(x, y) = a_peak*x + b_peak*y + c_peak
    a_peak, b_peak, c_peak = map(float, coeffs)
    # Fiji correction-shift convention: delta_E(x, y) = E_ref - E_peak(x, y) = a_corr*(x - xc) + b_corr*(y - yc)
    a_corr, b_corr = -a_peak, -b_peak

    x_in, y_in, e_in = x_arr[inliers], y_arr[inliers], e_arr[inliers]
    residuals = e_in - (a_peak * x_in + b_peak * y_in + c_peak)
    ss_tot = float(np.sum((e_in - np.mean(e_in)) ** 2))
    r2 = 1.0 - float(np.sum(residuals ** 2)) / ss_tot if ss_tot > 0 else 1.0
    rms_ev = float(np.sqrt(np.mean(residuals ** 2)))
    e_ref = a_peak * xc + b_peak * yc + c_peak

    inlier_bins = np.zeros((hb, wb), dtype=bool)
    for keep_flag, (r, c) in zip(inliers, rc2):
        if keep_flag:
            inlier_bins[r, c] = True
    pmask = np.zeros((h, w), dtype=bool)
    up = np.repeat(np.repeat(inlier_bins, bin_size, axis=0), bin_size, axis=1)
    pmask[: up.shape[0], : up.shape[1]] = up
    pmask &= valid_mask

    k_bg = int(np.argmin(np.abs(energies - e_ref)))
    return {
        "a_peak": a_peak, "b_peak": b_peak, "c_peak": c_peak,
        "a_corr": a_corr, "b_corr": b_corr,
        "xc": xc, "yc": yc, "e_ref": float(e_ref),
        "r2": float(r2), "rms_ev": rms_ev,
        "used_x": x_in, "used_y": y_in, "used_e": e_in, "residuals": residuals,
        "pmask": pmask, "window": (win_lo, win_hi),
        "bg_frame": np.where(valid_mask, stack[k_bg], np.nan),
        "bg_energy": float(energies[k_bg]), "n_selected": n_selected, "auto_thresh": auto_thresh,
    }


def align_stack_linear_trimmed(
    energies: np.ndarray, stack: np.ndarray, plane: dict, valid_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Linear spectral interpolation with trimmed valid overlap energy range:
      - delta_E(x, y) = E_ref - E_peak(x, y) = a_corr*(x - xc) + b_corr*(y - yc)
      - Aligned pixel intensity at target energy E_t is sampled at E_nom = E_t - delta_E(x, y)
        = E_t + (E_peak(x, y) - E_ref), bringing every pixel's peak directly to E_ref.
    """
    n_e, h, w = stack.shape
    yy, xx = np.mgrid[0:h, 0:w]
    delta_e = plane["a_corr"] * (xx - plane["xc"]) + plane["b_corr"] * (yy - plane["yc"])

    e_min_trim = float(energies[0] + np.nanmax(delta_e[valid_mask]))
    e_max_trim = float(energies[-1] + np.nanmin(delta_e[valid_mask]))
    keep_e = (energies >= e_min_trim - 1e-9) & (energies <= e_max_trim + 1e-9)
    energies_out = energies[keep_e]
    if len(energies_out) < 7:
        raise RuntimeError(
            f"Trimmed range [{e_min_trim:.2f}, {e_max_trim:.2f}] eV left < 7 frames "
            f"(a_corr={plane['a_corr']:.6f}, b_corr={plane['b_corr']:.6f})."
        )

    aligned = np.empty((len(energies_out), h, w), dtype=np.float32)
    for k, e_t in enumerate(energies_out):
        e_need = e_t - delta_e
        i_hi = np.clip(np.searchsorted(energies, e_need, side="right"), 1, n_e - 1)
        i_lo = i_hi - 1
        wt = np.clip((e_need - energies[i_lo]) / (energies[i_hi] - energies[i_lo]), 0.0, 1.0)
        aligned[k] = stack[i_lo, yy, xx] + wt * (stack[i_hi, yy, xx] - stack[i_lo, yy, xx])

    aligned[:, ~valid_mask] = 0.0
    return energies_out, aligned


def verify_alignment_peaks(
    energies_raw: np.ndarray,
    energies_corr: np.ndarray,
    s_raw: np.ndarray,
    s_corr: np.ndarray,
    plane: dict,
    valid_mask: np.ndarray,
    is_ni: bool,
) -> dict:
    """Measures High-E vs. Low-E particle peak energies before and after alignment as a sanity check."""
    _, h, w = s_raw.shape
    yy, xx = np.mgrid[0:h, 0:w]
    peak_rel = plane["a_peak"] * (xx - plane["xc"]) + plane["b_peak"] * (yy - plane["yc"])
    pmask = plane["pmask"] if np.any(plane["pmask"]) else valid_mask
    hi_m = pmask & (peak_rel >= np.percentile(peak_rel[pmask], 80))
    lo_m = pmask & (peak_rel <= np.percentile(peak_rel[pmask], 20))

    w0, w1 = plane["window"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hi_raw_spec, lo_raw_spec = np.nanmean(s_raw[:, hi_m], axis=1), np.nanmean(s_raw[:, lo_m], axis=1)
        hi_cor_spec, lo_cor_spec = np.nanmean(s_corr[:, hi_m], axis=1), np.nanmean(s_corr[:, lo_m], axis=1)

    e_hi_raw = _snap_peak_energy(energies_raw, hi_raw_spec, w0, w1, is_ni=is_ni, subslice_refine=True)
    e_lo_raw = _snap_peak_energy(energies_raw, lo_raw_spec, w0, w1, is_ni=is_ni, subslice_refine=True)
    e_hi_cor = _snap_peak_energy(energies_corr, hi_cor_spec, w0, w1, is_ni=is_ni, subslice_refine=True)
    e_lo_cor = _snap_peak_energy(energies_corr, lo_cor_spec, w0, w1, is_ni=is_ni, subslice_refine=True)

    return {
        "hi_m": hi_m, "lo_m": lo_m,
        "hi_raw_spec": hi_raw_spec, "lo_raw_spec": lo_raw_spec,
        "hi_cor_spec": hi_cor_spec, "lo_cor_spec": lo_cor_spec,
        "e_hi_raw": e_hi_raw, "e_lo_raw": e_lo_raw,
        "e_hi_cor": e_hi_cor, "e_lo_cor": e_lo_cor,
    }


def plot_qc(
    sid: str, element: str, energies_raw: np.ndarray, energies_corr: np.ndarray,
    plane: dict, valid_mask: np.ndarray, check: dict,
    save_path: Optional[str] = None, show: bool = False,
) -> None:
    h, w = valid_mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # Plot measured peak energy relative to center: E_peak(x, y) - E_ref
    # Positive (red) = higher measured peak energy (e.g. top-right); Negative (blue) = lower (e.g. bottom-left)
    peak_rel_map = np.where(
        valid_mask,
        plane["a_peak"] * (xx - plane["xc"]) + plane["b_peak"] * (yy - plane["yc"]),
        np.nan,
    )
    window = plane["window"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.0))

    # Top-left: Single L3/M3 measurement frame at E_ref behind selected calibration centers
    bg = plane["bg_frame"]
    vmin, vmax = np.nanpercentile(bg, [2, 99])
    im0 = axes[0, 0].imshow(bg, cmap="inferno", vmin=vmin, vmax=vmax)
    lbl = f"Auto Ni particles ({len(plane['used_x'])})" if element == "Ni" else f"Valid FOV bins ({len(plane['used_x'])})"
    axes[0, 0].scatter(plane["used_x"], plane["used_y"], c="cyan", edgecolors="k", lw=0.25, s=14, label=lbl)
    axes[0, 0].set(xlabel="X (px)", ylabel="Y (px)")
    axes[0,0].set_title(f"{element} Frame at {plane['bg_energy']:.2f} eV & Pixel Centers", fontsize=10, pad=13)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    cax0 = make_axes_locatable(axes[0, 0]).append_axes("right", size="3%", pad=0.15)
    fig.colorbar(im0, cax=cax0).set_label("Intensity (a.u.)")

    # Top-right: Relative peak energy plane (E_peak - E_ref) with 0-1 relative X/Y axes (same image orientation)
    vlim = max(float(np.nanmax(np.abs(peak_rel_map))), 1e-3)
    im1 = axes[0, 1].imshow(peak_rel_map, cmap="coolwarm", vmin=-vlim, vmax=vlim, extent=[0.0, 1.0, 1.0, 0.0])
    axes[0, 1].scatter((plane["used_x"] + 0.5) / w, (plane["used_y"] + 0.5) / h, c="black", s=6, alpha=0.35)
    axes[0, 1].set(xlabel="Relative X", ylabel="Relative Y")
    axes[0, 1].set_title(
        f"Measured Peak Energy Plane ({element}) | $R^2$={plane['r2']:.4f} | RMS={plane['rms_ev']:.4f} eV\n"
        f"a={plane['a_corr']:+.6f}, b={plane['b_corr']:+.6f} eV/px",
        fontsize=10.2,
    )
    cax1 = make_axes_locatable(axes[0, 1]).append_axes("right", size="5%", pad=0.10)
    fig.colorbar(im1, cax=cax1).set_label(f"$E_{{peak}} - E_{{ref}}$ (eV, 0 at center {plane['e_ref']:.2f} eV)")

    # Bottom row: Before vs After alignment spectra
    for ax, e_ax, hi_sp, lo_sp, e_hi, e_lo, title, aligned in [
        (axes[1, 0], energies_raw, check["hi_raw_spec"], check["lo_raw_spec"], check["e_hi_raw"], check["e_lo_raw"],
         "Before Alignment", False),
        (axes[1, 1], energies_corr, check["hi_cor_spec"], check["lo_cor_spec"], check["e_hi_cor"], check["e_lo_cor"],
         f"After Alignment (Trimmed {energies_corr[0]:.2f}-{energies_corr[-1]:.2f} eV)", True),
    ]:
        ax.plot(e_ax, hi_sp, lw=1.6, label=f"High-E end (peak {e_hi:.2f} eV)")
        ax.plot(e_ax, lo_sp, lw=1.6, label=f"Low-E end (peak {e_lo:.2f} eV)")
        if not aligned:
            ax.axvspan(window[0], window[1], color="orange", alpha=0.18, label=f"Initial search ({window[0]:.1f}-{window[1]:.1f} eV)")
        else:
            ax.axvline(plane["e_ref"], color="red", ls="--", lw=1.2, label=f"Center $E_{{ref}}$ ({plane['e_ref']:.2f} eV)")
        ax.set(title=title, xlabel="Energy (eV)", ylabel="Intensity (a.u.)")
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(fontsize=8)

    fig.suptitle(f"Sample {sid} ({element}) - XAS Linear Plane Energy Alignment", fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.07, right=0.95, bottom=0.07, top=0.90, wspace=0.30, hspace=0.32)
    if save_path:
        fig.savefig(os.path.abspath(os.path.join(save_path, os.pardir)), dpi=200, bbox_inches="tight")
    plt.show() if show else plt.close(fig)


def run_energy_alignment(
    datapath: str,
    selection: Optional[Union[str, int, Sequence[Union[str, int]]]] = "all",
    input_subfolder: str = "background-corrected",
    output_subfolder: str = "energy-corrected",
    bin_size: int = 16,
    subslice_refine: bool = True,
    save_plots: bool = True,
    show_plots: Optional[bool] = None,
) -> None:
    folders = select_folders(datapath, selection)
    if show_plots is None:
        show_plots = len(folders) <= 3
    print(f"Selected {len(folders)} measurement(s): {[sample_id_from_name(f) for f in folders]}")

    for folder in folders:
        path = os.path.join(datapath, folder)
        sid = sample_id_from_name(folder)
        print(f"\nProcessing {sid} ({folder})...")
        try:
            energies, stack = load_stack(path, input_subfolder)
            vmask = valid_pixel_mask(stack, dead_left_cols=10)
            is_ni = float(np.mean(energies)) > 600.0
            element = "Ni" if is_ni else "Ru"

            plane = fit_dispersion_plane(
                energies, stack, vmask, is_ni=is_ni, bin_size=bin_size, subslice_refine=subslice_refine
            )
            energies_out, aligned = align_stack_linear_trimmed(energies, stack, plane, vmask)
            check = verify_alignment_peaks(energies, energies_out, stack, aligned, plane, vmask, is_ni=is_ni)
        except Exception as exc:
            print(f"[{sid}] Skipped: {exc}")
            continue

        # raw_diff = check["e_hi_raw"] - check["e_lo_raw"]
        # cor_diff = check["e_hi_cor"] - check["e_lo_cor"]
        # print(
        #     f"[{sid}] {element} | bins={len(plane['used_x'])}/{plane['n_selected']} | "
        #     f"Fiji-convention shift: a={plane['a_corr']:+.6f}, b={plane['b_corr']:+.6f} eV/px "
        #     f"(E_peak slopes: {plane['a_peak']:+.6f}, {plane['b_peak']:+.6f})\n"
        #     f"       R^2={plane['r2']:.4f} | RMS={plane['rms_ev']:.4f} eV | "
        #     f"Center E_ref={plane['e_ref']:.2f} eV | "
        #     f"Trimmed={energies_out[0]:.3f}-{energies_out[-1]:.3f} eV ({len(energies_out)}/{len(energies)} frames)\n"
        #     f"       Peak check: High-E {check['e_hi_raw']:.2f}->{check['e_hi_cor']:.2f} eV | "
        #     f"Low-E {check['e_lo_raw']:.2f}->{check['e_lo_cor']:.2f} eV | "
        #     f"Gap: {raw_diff:+.3f} -> {cor_diff:+.3f} eV"
        # )

        out_dir = os.path.join(path, output_subfolder)
        os.makedirs(out_dir, exist_ok=True)
        for old_f in os.listdir(out_dir):
            if old_f.startswith(f"{sid}_") and old_f.lower().endswith((".tif", ".tiff")):
                os.remove(os.path.join(out_dir, old_f))

        step = float(np.min(np.diff(energies_out))) if len(energies_out) > 1 else 0.1
        dec = 3 if step < 0.01 else (2 if step < 0.1 else 1)
        for ev, frame in zip(energies_out, aligned):
            tiff.imwrite(os.path.join(out_dir, f"{sid}_{ev:.{dec}f}.tiff"), frame)
        np.savetxt(os.path.join(os.path.abspath(os.path.join(out_dir, os.pardir)), "energies_aligned_from_shift.txt"), energies_out, fmt="%.4f", header="Energy_eV")

        if save_plots or show_plots:
            plot_qc(
                sid, element, energies, energies_out, plane, vmask, check,
                save_path=os.path.join(out_dir, f"{sid}_dispersion_qc.png") if save_plots else None,
                show=show_plots,
            )


if __name__ == "__main__":
    run_energy_alignment(
        datapath=r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real",
        selection="all",            # Verify on "1756" (and a Ru scan), then switch to "all"
        bin_size=16,
        subslice_refine=True,
    )