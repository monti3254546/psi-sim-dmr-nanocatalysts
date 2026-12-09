"""
White Line Ratios (WLR):
Calculates L3/L2 and L2/L3 white-line integral ratios for Ni and Ru XAS/EELS stacks.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tiff
import matplotlib.pyplot as plt

# -------------------- #
#  CONFIGURATION
# -------------------- #
BASE_DIR = Path("/Users/moritz/Library/Mobile Documents/com~apple~CloudDocs/Studium/Semester 5/Schlussprojekt")
REF_DIR = BASE_DIR / "psi-sim-dmr-nanocatalysts/activeRefs"
DATA_DIR = BASE_DIR / "20260918_Ni_Ru_AbsorptionSpectrum v5-real"
OUT_DIR = Path("WLR_images")
OUT_DIR.mkdir(exist_ok=True)

SEP_ENERGIES = {"ni": 864.0, "ru": 479.0}
PROBE_PIXELS = [(355, 245), (257, 254), (211, 131), (107, 17)]


# -------------------- #
#  HELPER FUNCTIONS
# -------------------- #
def normalize_spectrum(intensity: np.ndarray) -> np.ndarray:
    shifted = intensity - np.min(intensity)
    peak = np.max(shifted)
    return shifted / peak if peak > 0 else shifted


def load_references(element: str) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Loads CTM4XAS .txt references (and EELS CSV columns for Ni)."""
    energies_list, specs_list, names = [], [], []

    for txt_path in sorted(REF_DIR.glob("*.txt")):
        if element in txt_path.name.lower():
            data = np.loadtxt(txt_path, delimiter=",")
            energies_list.append(data[:, 0])
            specs_list.append(normalize_spectrum(data[:, 1]))
            names.append(txt_path.stem)

    csv_path = REF_DIR / "Reference_EELS_spectra.csv"
    if element == "ni" and csv_path.exists():
        df = pd.read_csv(csv_path, delimiter=";")
        for col in range(2, df.shape[1] - 1, 2):
            pair = df.iloc[:, [col, col + 1]].dropna().to_numpy()
            energies_list.append(pair[:, 0])
            specs_list.append(normalize_spectrum(pair[:, 1]))
            names.append(df.columns[col + 1])

    return energies_list, specs_list, names


def save_experiment_plots(sample_id: str, element: str, energies: np.ndarray,
                          data_corr: np.ndarray, wlr_l3_l2: np.ndarray, wlr_l2_l3: np.ndarray,
                          sep_e: float):
    """Saves per-experiment maps and pixel spectra directly to disk without opening windows."""
    # 1. WLR comparison map
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, wlr, title in zip(
        axes,
        [wlr_l3_l2, wlr_l2_l3],
        ["White Line Ratio (L3/L2)", "White Line Ratio (L2/L3)"]
    ):
        vmin, vmax = np.nanpercentile(wlr, [2, 98])
        im = ax.imshow(wlr, vmin=vmin, vmax=vmax, cmap="viridis")
        ax.axis("off")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"WLR Experiment {sample_id} ({element.upper()})")
    fig.savefig(OUT_DIR / f"WLR_{sample_id}_{element}_comparison.png", dpi=200)
    plt.close(fig)

    # 2. Pixel spectra probe
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, (px, py) in zip(axes.flat, PROBE_PIXELS):
        if px < data_corr.shape[1] and py < data_corr.shape[2]:
            ax.plot(energies, data_corr[:, px, py])
            ax.axvline(x=sep_e, color="r", linestyle="--")
            ax.set_title(f"Spectrum @ pixel ({px}, {py})")
            ax.set_xlabel("Energy (eV)")
    fig.suptitle(f"Experiment {sample_id} ({element.upper()}) - Probe Spectra")
    fig.savefig(OUT_DIR / f"Spectra_{sample_id}_{element}.png", dpi=200)
    plt.close(fig)


def plot_summary_grid(maps: list[dict], element: str):
    """Displays and saves a single clean grid for all experiments of one element."""
    if not maps:
        return

    n = len(maps)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.2 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes).flat

    for ax, item in zip(axes, maps):
        im = ax.imshow(item["map"], vmin=item["vmin"], vmax=item["vmax"], cmap="viridis")
        ax.axis("off")
        ax.set_title(f"Exp {item['id']}", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in list(axes)[n:]:
        ax.axis("off")

    fig.suptitle(f"All {element.upper()} WLR Maps (L3/L2)", fontsize=14)
    fig.savefig(OUT_DIR / f"All_WLR_maps_{element}.png", dpi=300)
    plt.show()


# -------------------- #
#  MAIN PROCESSING
# -------------------- #
refs_by_element = {el: load_references(el) for el in ("ni", "ru")}
summary_maps = {"ni": [], "ru": []}

for exp_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
    sample_id = exp_dir.name[9:13]
    tiff_dir = exp_dir / "background-corrected"

    if not tiff_dir.exists():
        print(f"[{sample_id}] Skipping: no drift/background correction folder.")
        continue

    raw_tiffs = [
        f for f in tiff_dir.iterdir()
        if not f.name.startswith(".") and f.suffix.lower() in {".tif", ".tiff"}
    ]
    if len(raw_tiffs) < 5:
        print(f"[{sample_id}] Skipping: scan aborted (< 5 frames).")
        continue

    pairs = sorted((float(f.stem.rsplit("_", 1)[-1]), f) for f in raw_tiffs)
    energies = np.array([e for e, _ in pairs])
    data_corr = np.array([tiff.imread(f).astype(float) for _, f in pairs])

    # Clean switch between Ni (> 600 eV) and Ru (<= 600 eV)
    element = "ni" if np.max(energies) > 600 else "ru"
    sep_e = SEP_ENERGIES[element]
    print(f"[{sample_id}] Detected {element.upper()} (max energy: {np.max(energies):.1f} eV, sepE: {sep_e} eV)")

    # Calculate White Line Ratios (no intensity threshold mask)
    edge3_map = np.nansum(data_corr[energies < sep_e], axis=0)
    edge2_map = np.nansum(data_corr[energies > sep_e], axis=0)

    wlr_l3_l2 = np.divide(
        edge3_map, edge2_map,
        out=np.full(edge3_map.shape, np.nan, dtype=float),
        where=edge2_map > 0
    )

    wlr_l2_l3 = np.divide(
        edge2_map, edge3_map,
        out=np.full(edge3_map.shape, np.nan, dtype=float),
        where=edge3_map > 0
    )

    save_experiment_plots(sample_id, element, energies, data_corr, wlr_l3_l2, wlr_l2_l3, sep_e)

    vmin, vmax = np.nanpercentile(wlr_l3_l2, [2, 98])
    summary_maps[element].append({"id": sample_id, "map": wlr_l3_l2, "vmin": vmin, "vmax": vmax})

# Open at most two summary windows at the very end (one for Ru, one for Ni)
for element in ("ru", "ni"):
    plot_summary_grid(summary_maps[element], element)

print("Done.")