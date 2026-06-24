import cv2
import os
import numpy as np
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

# =====================================
# PILIH 1 GAMBAR
# =====================================
image_path = "Orange/image_6.jpg"   # ganti sesuai nama file

img = cv2.imread(image_path)

if img is None:
    print("Gambar tidak ditemukan!")
    exit()

# =====================================
# BUAT FOLDER OUTPUT
# =====================================
output_folder = "hasil_visualisasi"
os.makedirs(output_folder, exist_ok=True)

# =====================================
# SIMPAN CITRA ASLI
# =====================================
cv2.imwrite(f"{output_folder}/1_asli.png", img)

# =====================================
# GRAYSCALE
# =====================================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite(f"{output_folder}/2_grayscale.png", gray)

# =====================================
# HSV
# =====================================
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

h = hsv[:, :, 0]
s = hsv[:, :, 1]
v = hsv[:, :, 2]

cv2.imwrite(f"{output_folder}/3_hue.png", h)
cv2.imwrite(f"{output_folder}/4_saturation.png", s)
cv2.imwrite(f"{output_folder}/5_value.png", v)

# =====================================
# EKSTRAKSI WARNA
# =====================================
mean_h, std_h, skew_h = np.mean(h), np.std(h), skew(h.flatten())
mean_s, std_s, skew_s = np.mean(s), np.std(s), skew(s.flatten())
mean_v, std_v, skew_v = np.mean(v), np.std(v), skew(v.flatten())

b, g, r = cv2.split(img)

mean_r, mean_g, mean_b = np.mean(r), np.mean(g), np.mean(b)
std_r, std_g, std_b = np.std(r), np.std(g), np.std(b)

# =====================================
# GLCM
# =====================================
glcm = graycomatrix(
    gray,
    distances=[1],
    angles=[0],
    levels=256,
    symmetric=True,
    normed=True
)

contrast = graycoprops(glcm, 'contrast')[0,0]
correlation = graycoprops(glcm, 'correlation')[0,0]
energy = graycoprops(glcm, 'energy')[0,0]
homogeneity = graycoprops(glcm, 'homogeneity')[0,0]
dissimilarity = graycoprops(glcm, 'dissimilarity')[0,0]
asm = graycoprops(glcm, 'ASM')[0,0]

# =====================================
# LBP
# =====================================
lbp = local_binary_pattern(
    gray,
    P=8,
    R=1,
    method='uniform'
)

lbp_img = (lbp / lbp.max() * 255).astype(np.uint8)

cv2.imwrite(f"{output_folder}/6_lbp.png", lbp_img)

# =====================================
# BENTUK
# =====================================
_, thresh = cv2.threshold(
    gray,
    127,
    255,
    cv2.THRESH_BINARY
)

contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

contour_img = img.copy()

if len(contours) > 0:

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)

    perimeter = cv2.arcLength(
        cnt,
        True
    )

    circularity = (
        4 * np.pi * area /
        (perimeter**2 + 1e-6)
    )

    cv2.drawContours(
        contour_img,
        [cnt],
        -1,
        (0,255,0),
        3
    )

else:

    area = 0
    perimeter = 0
    circularity = 0

cv2.imwrite(
    f"{output_folder}/7_contour.png",
    contour_img
)

# =====================================
# HU MOMENTS
# =====================================
moments = cv2.moments(gray)

hu = cv2.HuMoments(
    moments
).flatten()

# =====================================
# HASIL FITUR
# =====================================
print("\n========== FITUR WARNA ==========")

print(f"Mean H : {mean_h:.4f}")
print(f"Std H  : {std_h:.4f}")
print(f"Skew H : {skew_h:.4f}")

print(f"Mean S : {mean_s:.4f}")
print(f"Std S  : {std_s:.4f}")
print(f"Skew S : {skew_s:.4f}")

print(f"Mean V : {mean_v:.4f}")
print(f"Std V  : {std_v:.4f}")
print(f"Skew V : {skew_v:.4f}")

print("\n========== FITUR GLCM ==========")

print(f"Contrast      : {contrast:.4f}")
print(f"Correlation   : {correlation:.4f}")
print(f"Energy        : {energy:.4f}")
print(f"Homogeneity   : {homogeneity:.4f}")
print(f"Dissimilarity : {dissimilarity:.4f}")
print(f"ASM           : {asm:.4f}")

print("\n========== HU MOMENTS ==========")

for i, value in enumerate(hu):
    print(f"Hu{i+1} : {value}")

print("\n========== FITUR BENTUK ==========")

print(f"Area        : {area:.2f}")
print(f"Perimeter   : {perimeter:.2f}")
print(f"Circularity : {circularity:.4f}")

print("\nSemua gambar berhasil disimpan di folder:")
print(output_folder)