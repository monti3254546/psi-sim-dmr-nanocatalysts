import imageio.v3 as iio

frames = iio.imread(r"C:\Users\Tim Elsener ETHZ\OneDrive\Dokumente\04_Studium\2_Vorlesungen\Projekte & Praktika\PSI-Projekt (Sem5)\20260918_1751 brightness corrected 40ms.gif")
iio.imwrite("20260918_1751 brightness corrected 40ms.mp4", frames)