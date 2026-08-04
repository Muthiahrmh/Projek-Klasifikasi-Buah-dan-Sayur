[README_klasifikasi-buah-sayur.md](https://github.com/user-attachments/files/30692989/README_klasifikasi-buah-sayur.md)
# 🍇 Klasifikasi Buah dan Sayur

Proyek klasifikasi citra buah dan sayur (Blueberry, Broccoli, Orange, Peas) menggunakan pendekatan *feature extraction* klasik (warna, tekstur, bentuk) yang dibandingkan performanya di berbagai model machine learning dan deep learning.

Proyek ini dibuat untuk mengeksplorasi dan membandingkan pendekatan *hand-crafted features* (GLCM, LBP, Hu Moments) dengan pendekatan deep learning (Transfer Learning berbasis autoencoder & 1D CNN) pada data citra buah dan sayur.

## 📦 Dataset

4 kelas citra buah/sayur:

| Kelas     | Jumlah Gambar |
|-----------|---------------|
| Blueberry | 347           |
| Broccoli  | 667           |
| Orange    | 872           |
| Peas      | 528           |

## 🔍 Alur Proyek

1. **Ekstraksi Fitur** (`code.py`) — dari tiap gambar diekstrak 3 kelompok fitur:
   - **Warna**: mean, std, skewness kanal H/S/V (HSV) dan mean/std kanal R/G/B
   - **Tekstur**: GLCM (contrast, correlation, energy, homogeneity, dissimilarity, ASM pada 2 jarak × 4 sudut) dan LBP (Local Binary Pattern)
   - **Bentuk**: Hu Moments, luas area, keliling (perimeter), dan circularity dari kontur objek

   Seluruh fitur ini digabung, di-*scale* dengan `StandardScaler`, lalu disimpan ke `hasil_ekstraksi.xlsx` (sheet `warna`, `tekstur`, `bentuk`, `scaling`).

2. **Machine Learning** (`training.py`) — melatih dan membandingkan:
   - **SVM** (dengan `GridSearchCV` untuk tuning `C`, `gamma`, `kernel`)
   - **Random Forest** (400 estimators)

   Evaluasi memakai accuracy, F1-score (weighted), confusion matrix, classification report, dan 10-fold cross-validation. Hasil disimpan ke sheet `SVM_Confusion`, `SVM_Report`, `RF_Confusion`, `RF_Report`, `Perbandingan_Model`.

3. **Deep Learning** (`deep_learning.py`, PyTorch) — melatih dan membandingkan:
   - **Transfer Learning**: autoencoder (fitur tabular → latent 64 dim) dipakai sebagai encoder beku, lalu ditambah *fully-connected head* untuk klasifikasi
   - **1D CNN**: menerapkan konvolusi 1D langsung pada vektor fitur tabular

   Masing-masing metode dijalankan 3 kali (untuk melihat konsistensi hasil), lalu dibandingkan berdasarkan accuracy, F1-score, dan waktu training. Hasil disimpan ke sheet `DL_Perbandingan_Semua`.

4. **Visualisasi** (`visualisasi.py`, `visualisasi_RF.py`, `visualisasi_cnn.py`, `visualisasi_DL.py`, `visualisasi_transfer_learning.py`) — menghasilkan plot perbandingan performa model serta visualisasi tahapan ekstraksi fitur (citra asli → grayscale → hue → saturation → value → LBP → contour), tersimpan di folder `hasil_visualisasi/`.

## 🛠️ Tech Stack

- **Python**
- **OpenCV** (`cv2`) — pengolahan citra & ekstraksi fitur bentuk
- **scikit-image** — GLCM & LBP
- **scikit-learn** — SVM, Random Forest, preprocessing, evaluasi
- **PyTorch** — Autoencoder (Transfer Learning) & 1D CNN
- **pandas / openpyxl** — penyimpanan hasil ke Excel
- **matplotlib** — visualisasi

## 📁 Struktur Proyek

```
Projek-Klasifikasi-Buah-dan-Sayur/
├── Blueberry/ Broccoli/ Orange/ Peas/   # dataset citra per kelas
├── code.py                              # ekstraksi fitur warna, tekstur, bentuk
├── training.py                          # training & evaluasi SVM + Random Forest
├── deep_learning.py                     # training & evaluasi Transfer Learning + 1D CNN (PyTorch)
├── visualisasi.py                       # visualisasi tahapan ekstraksi fitur
├── visualisasi_RF.py                    # visualisasi performa Random Forest
├── visualisasi_svm.py                   # visualisasi performa SVM
├── visualisasi_cnn.py                   # visualisasi performa CNN
├── visualisasi_DL.py                    # visualisasi perbandingan deep learning
├── visualisasi_transfer_learning.py     # visualisasi performa Transfer Learning
├── hasil_visualisasi/                   # output visualisasi tahap ekstraksi fitur
└── hasil_ekstraksi.xlsx                 # seluruh hasil fitur, evaluasi, dan perbandingan model
```

## 🚀 Cara Menjalankan

### 1. Clone repo

```bash
git clone https://github.com/Muthiahrmh/Projek-Klasifikasi-Buah-dan-Sayur.git
cd Projek-Klasifikasi-Buah-dan-Sayur
```

### 2. Install dependencies

```bash
pip install opencv-python numpy pandas scipy scikit-image scikit-learn openpyxl matplotlib torch
```

### 3. Jalankan tahapan secara berurutan

```bash
python code.py            # ekstraksi fitur → hasil_ekstraksi.xlsx
python training.py        # training SVM & Random Forest
python deep_learning.py   # training Transfer Learning & 1D CNN
python visualisasi.py     # (opsional) visualisasi tambahan
```

Seluruh hasil evaluasi (akurasi, F1-score, confusion matrix, dsb.) akan tersimpan otomatis di `hasil_ekstraksi.xlsx` pada sheet masing-masing.

## 👩‍💻 Dibuat oleh

**Muthiah Rahma Pasaribu**
D-IV Teknik Informatika, Politeknik Negeri Lhokseumawe
