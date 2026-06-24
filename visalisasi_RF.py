import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)

# ==========================
# LOAD DATA
# ==========================
EXCEL_FILE = "hasil_ekstraksi.xlsx"
SHEET_NAME = "scaling"

df = pd.read_excel(EXCEL_FILE, sheet_name=SHEET_NAME)

X = df.drop("label", axis=1)
y = df["label"]

# Encode label
le = LabelEncoder()
y = le.fit_transform(y)
labels = le.classes_

# Normalisasi
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# RANDOM FOREST
# ==========================
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

pred = rf.predict(X_test)

# ==========================
# METRIK
# ==========================
acc = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, average="weighted")

print(f"Accuracy : {acc*100:.2f}%")
print(f"F1 Score : {f1*100:.2f}%")

# ==========================
# VISUALISASI
# ==========================
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# --------------------------
# Accuracy vs F1 Score
# --------------------------
metrics = ["Accuracy", "F1-Score"]
values = [acc * 100, f1 * 100]

bars = ax[0].bar(
    metrics,
    values,
    color=["royalblue", "seagreen"]
)

ax[0].set_title("Performa Model Random Forest")
ax[0].set_ylabel("Persentase (%)")
ax[0].set_ylim(0, 100)

for bar in bars:
    ax[0].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 1,
        f"{bar.get_height():.2f}%",
        ha="center"
    )

# --------------------------
# Confusion Matrix
# --------------------------
cm = confusion_matrix(y_test, pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    ax=ax[1]
)

ax[1].set_title("Confusion Matrix Random Forest")
ax[1].set_xlabel("Predicted")
ax[1].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("visualisasi_random_forest.png", dpi=300)
plt.show()