"""
Convert gif to mp4
Tim, written by Gemini on 28.11.2026
"""
import os
import imageio.v3 as iio
import numpy as np

gif_path = r"C:\Users\Tim Elsener ETHZ\OneDrive\Dokumente\04_Studium\2_Vorlesungen\Projekte & Praktika\PSI-Projekt (Sem5)\20260918_1751 brightness corrected 40ms.gif"
out_path = r"C:\Users\Tim Elsener ETHZ\OneDrive\Dokumente\04_Studium\2_Vorlesungen\Projekte & Praktika\PSI-Projekt (Sem5)\20260918_1751 brightness corrected 40ms_hq.mp4"

# 1. Read all frames at native GIF resolution
frames = iio.imread(gif_path)

# 2. Convert to uint8 RGB without losing resolution
if frames.ndim == 3:
    frames = np.repeat(frames[..., None], 3, axis=-1)
elif frames.shape[-1] == 4:
    frames = frames[..., :3]

frames = frames.astype(np.uint8)

# Only trim 1 px if a dimension is odd (required by H.264 yuv420p)
_, h, w, _ = frames.shape
if h % 2 or w % 2:
    frames = frames[:, : h - (h % 2), : w - (w % 2), :]

# 3. Encode with low CRF (near-lossless visual quality) and explicit fps=25 (40 ms/frame)
iio.imwrite(
    out_path,
    frames,
    extension=".mp4",
    fps=25,
    codec="libx264",
    pixelformat="yuv420p",
    output_params=["-crf", "12", "-preset", "slow"],
)