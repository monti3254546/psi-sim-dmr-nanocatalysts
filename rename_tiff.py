import re
import shutil
from pathlib import Path

# ================= CONFIGURATION =================
FOLDER_PATH = r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real\20260918_1756_AbsortionSpectrum\background-corrected_renamed_processed"
OUTPUT_FOLDER = r"E:\20260918_Ni_Ru_AbsorptionSpectrum v5-real\20260918_1756_AbsortionSpectrum\background-corrected_processed"
DRY_RUN = False  # Preview first; set to False to copy and rename files

# Choose renaming mode: "trim_end", "replace", "affix", or "sequential"
MODE = "replace"

# Mode 0: "trim_end" -> deletes the last N characters from the filename stem
TRIM_END_CHARS = 6

# Mode 1: "replace" -> builds "<stack_id>b-cor-p_<index>_<energy>"
START_ENERGY = 860.4
ENERGY_STEP = 0.2
START_INDEX = 0
ZERO_PAD = 3

# Mode 2: "affix" -> adds PREFIX before and/or SUFFIX after the filename stem
PREFIX = ""
SUFFIX = "_renamed"

# Mode 3: "sequential" -> renames to <BASE_NAME>_000.tiff, <BASE_NAME>_001.tiff, ...
BASE_NAME = "slice"
# =================================================


def natural_sort_key(path: Path):
    """Sort filenames naturally (e.g., slice_2 before slice_10)."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def extract_stack_id(folder_path: Path) -> str:
    """Extract the 4-digit stack number (e.g., '1756') from the folder path."""
    for part in reversed(folder_path.parts):
        match = re.search(r"\d{8}_(\d{4})_", part)
        if match:
            return match.group(1)
    raise ValueError(f"Could not find a 4-digit stack ID in path: {folder_path}")


def generate_new_name(file_path: Path, index: int, energy: float, stack_id: str) -> str:
    stem = file_path.stem
    ext = file_path.suffix  # preserves original .tif or .tiff extension

    if MODE == "trim_end":
        if TRIM_END_CHARS > 0:
            if len(stem) <= TRIM_END_CHARS:
                raise ValueError(
                    f"Cannot remove {TRIM_END_CHARS} chars from '{stem}' (only {len(stem)} chars long)."
                )
            new_stem = stem[:-TRIM_END_CHARS]
        else:
            new_stem = stem
    elif MODE == "replace":
        new_stem = f"{stack_id}b-corr_{index:0{ZERO_PAD}d}_{energy:.1f}"
    elif MODE == "affix":
        new_stem = f"{PREFIX}{stem}{SUFFIX}"
    elif MODE == "sequential":
        new_stem = f"{BASE_NAME}_{index:0{ZERO_PAD}d}"
    else:
        raise ValueError(f"Unknown MODE: {MODE}")

    return f"{new_stem}{ext}"


def copy_and_rename_tiff_stack(
    src_folder: str,
    dst_folder: str,
    start_energy: float = START_ENERGY,
    energy_step: float = ENERGY_STEP,
    dry_run: bool = True,
):
    src_path = Path(src_folder)
    dst_path = Path(dst_folder)

    if not src_path.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src_path}")
    stack_id = extract_stack_id(src_path)

    # Filter for .tif/.tiff files and skip macOS ._ files
    tiff_files = [
        f for f in src_path.iterdir()
        if f.is_file()
        and not f.name.startswith("._")
        and f.suffix.lower() in (".tif", ".tiff")
    ]
    tiff_files.sort(key=natural_sort_key)

    if not tiff_files:
        print("No valid .tif/.tiff files found.")
        return

    copy_plan = []
    for step_idx, src in enumerate(tiff_files):
        idx = START_INDEX + step_idx
        energy = start_energy + step_idx * energy_step
        new_name = generate_new_name(src, idx, energy, stack_id)
        copy_plan.append((src, dst_path / new_name))

    # Check for duplicate destination names
    destinations = [dst for _, dst in copy_plan]
    if len(set(destinations)) != len(destinations):
        raise RuntimeError("Aborted: renaming rules produce duplicate filenames.")

    # Check for collisions with existing files in OUTPUT_FOLDER
    for _, dst in copy_plan:
        if dst.exists():
            raise FileExistsError(f"Aborted: target file already exists ({dst}).")

    print(f"Detected stack ID: {stack_id}")
    print(f"Found {len(copy_plan)} TIFF files in: {src_path}")
    print(f"Target folder: {dst_path}\n")
    for src, dst in copy_plan:
        print(f"  {src.name}  ->  {dst.name}")

    if dry_run:
        print("\nDRY RUN complete. No folder created and no files copied. Set DRY_RUN = False to run.")
        return

    dst_path.mkdir(parents=True, exist_ok=True)
    for src, dst in copy_plan:
        shutil.copy2(src, dst)

    print(f"\nCopied and renamed {len(copy_plan)} files into: {dst_path}")


if __name__ == "__main__":
    copy_and_rename_tiff_stack(
        FOLDER_PATH,
        OUTPUT_FOLDER,
        start_energy=START_ENERGY,
        energy_step=ENERGY_STEP,
        dry_run=DRY_RUN,
    )