import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================
# LOAD DATA
# ==========================
df = pd.read_excel("hasil_ekstraksi.xlsx", sheet_name="Perbandingan_Model")

models = df["Model"]
accs = df["Accuracy"]
f1s = df["F1 Score"]

# ==========================
# PLOT
# ==========================
x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(10,6))

plt.bar(x - width/2, accs, width, label='Accuracy')
plt.bar(x + width/2, f1s, width, label='F1 Score')

plt.xticks(x, models)
plt.title("Perbandingan Performa Model")
plt.ylabel("Score")
plt.ylim(0,1)

plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()