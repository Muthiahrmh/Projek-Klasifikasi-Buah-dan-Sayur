import cv2
import os
import numpy as np
import pandas as pd
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.preprocessing import StandardScaler

dataset_paths = {
    "Blueberry": "Blueberry",
    "Broccoli": "Broccoli",
    "Orange": "Orange",
    "Peas": "Peas"
}

warna_data = []
tekstur_data = []
bentuk_data = []
gabungan_data = []

# ======================
# NAMA KOLOM GLCM & LBP
# ======================
glcm_names = []
for prop in ['contrast','correlation','energy','homogeneity','dissimilarity','ASM']:
    for d in [1,2]:
        for a in ['0','45','90','135']:
            glcm_names.append(f"{prop}_d{d}_a{a}")

lbp_names = [f"lbp_{i}" for i in range(10)]

# ======================
# LOOP DATA
# ======================
for label, folder in dataset_paths.items():
    for file in os.listdir(folder):

        path = os.path.join(folder, file)
        img = cv2.imread(path)

        if img is None:
            continue

        # ======================
        # WARNA
        # ======================
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]

        mean_h, std_h, skew_h = np.mean(h), np.std(h), skew(h.flatten())
        mean_s, std_s, skew_s = np.mean(s), np.std(s), skew(s.flatten())
        mean_v, std_v, skew_v = np.mean(v), np.std(v), skew(v.flatten())

        skew_h = np.nan_to_num(skew_h)
        skew_s = np.nan_to_num(skew_s)
        skew_v = np.nan_to_num(skew_v)

        b,g,r = cv2.split(img)
        mean_r, mean_g, mean_b = np.mean(r), np.mean(g), np.mean(b)
        std_r, std_g, std_b = np.std(r), np.std(g), np.std(b)

        warna_data.append([
            mean_h,std_h,skew_h,
            mean_s,std_s,skew_s,
            mean_v,std_v,skew_v,
            mean_r,mean_g,mean_b,
            std_r,std_g,std_b,
            label
        ])

        # ======================
        # TEKSTUR
        # ======================
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        glcm = graycomatrix(
            gray,
            distances=[1,2],
            angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
            levels=256,
            symmetric=True,
            normed=True
        )

        contrast = graycoprops(glcm,'contrast').flatten()
        correlation = graycoprops(glcm,'correlation').flatten()
        energy = graycoprops(glcm,'energy').flatten()
        homogeneity = graycoprops(glcm,'homogeneity').flatten()
        dissimilarity = graycoprops(glcm,'dissimilarity').flatten()
        asm = graycoprops(glcm,'ASM').flatten()

        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        hist_lbp, _ = np.histogram(lbp.ravel(), bins=np.arange(0,11), range=(0,10))
        hist_lbp = hist_lbp.astype("float")
        hist_lbp /= (hist_lbp.sum() + 1e-6)

        tekstur_data.append([
            *contrast,*correlation,*energy,
            *homogeneity,*dissimilarity,*asm,
            *hist_lbp,
            label
        ])

        # ======================
        # BENTUK
        # ======================
        moments = cv2.moments(gray)
        hu = cv2.HuMoments(moments).flatten()

        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) > 0:
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4 * np.pi * area / (perimeter**2 + 1e-6)
        else:
            area, perimeter, circularity = 0,0,0

        bentuk_data.append([
            *hu,
            area, perimeter, circularity,
            label
        ])

        # ======================
        # GABUNGAN
        # ======================
        gabungan = [
            mean_h,std_h,skew_h,
            mean_s,std_s,skew_s,
            mean_v,std_v,skew_v,
            mean_r,mean_g,mean_b,
            std_r,std_g,std_b,

            *contrast,*correlation,*energy,
            *homogeneity,*dissimilarity,*asm,
            *hist_lbp,

            *hu,
            area, perimeter, circularity,

            label
        ]

        gabungan_data.append(gabungan)

# ======================
# DATAFRAME
# ======================
df_warna = pd.DataFrame(warna_data, columns=[
    'mean_H','std_H','skew_H',
    'mean_S','std_S','skew_S',
    'mean_V','std_V','skew_V',
    'mean_R','mean_G','mean_B',
    'std_R','std_G','std_B',
    'label'
])

df_tekstur = pd.DataFrame(tekstur_data, columns=[
    *glcm_names,
    *lbp_names,
    'label'
])

df_bentuk = pd.DataFrame(bentuk_data, columns=[
    'hu1','hu2','hu3','hu4','hu5','hu6','hu7',
    'area','perimeter','circularity',
    'label'
])

df_all = pd.DataFrame(gabungan_data, columns=[
    'mean_H','std_H','skew_H',
    'mean_S','std_S','skew_S',
    'mean_V','std_V','skew_V',
    'mean_R','mean_G','mean_B',
    'std_R','std_G','std_B',
    *glcm_names,
    *lbp_names,
    'hu1','hu2','hu3','hu4','hu5','hu6','hu7',
    'area','perimeter','circularity',
    'label'
])

# ======================
# SCALING
# ======================
X = df_all.drop("label", axis=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

df_scaled = pd.DataFrame(X_scaled, columns=X.columns)
df_scaled["label"] = df_all["label"]

# ======================
# SAVE EXCEL
# ======================
with pd.ExcelWriter("hasil_ekstraksi.xlsx") as writer:
    df_warna.to_excel(writer, sheet_name="warna", index=False)
    df_tekstur.to_excel(writer, sheet_name="tekstur", index=False)
    df_bentuk.to_excel(writer, sheet_name="bentuk", index=False)
    df_scaled.to_excel(writer, sheet_name="scaling", index=False)

print(" EKSTRAKSI SELESAI")