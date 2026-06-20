import pandas as pd
import matplotlib.pyplot as plt

# ==========================
# LOAD DATA
# ==========================
df = pd.read_excel(
    "hasil_ekstraksi.xlsx",
    sheet_name="DL_Perbandingan_Semua"
)

# ==========================
# PILIH METODE
# ==========================
print("Pilih metode yang ingin ditampilkan:")
print("1 = Transfer Learning")
print("2 = CNN")
print("3 = MLP")

pilih = input("Masukkan pilihan (1/2/3): ")

if pilih == "1":
    metode = "Transfer Learning"

elif pilih == "2":
    metode = "CNN"

elif pilih == "3":
    metode = "MLP"

else:
    print("Pilihan tidak valid")
    exit()

# ==========================
# FILTER DATA
# ==========================
data = df[df["Metode"] == metode]

models = data["Model"]
accs   = data["Test Accuracy"]
times  = data["Waktu Training (s)"]

# ==========================
# VISUALISASI 1
# AKURASI
# ==========================
plt.figure(figsize=(10,6))

bars = plt.bar(models, accs)

plt.title(f"Perbandingan Akurasi Model - {metode}")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bar in bars:
    y = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        y + 0.01,
        f"{y:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.show()

# ==========================
# VISUALISASI 2
# WAKTU TRAINING
# ==========================
plt.figure(figsize=(10,6))

bars = plt.bar(models, times)

plt.title(f"Perbandingan Waktu Training - {metode}")
plt.ylabel("Detik")
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bar in bars:
    y = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        y + 0.5,
        f"{y:.1f}s",
        ha="center"
    )

plt.tight_layout()
plt.show()