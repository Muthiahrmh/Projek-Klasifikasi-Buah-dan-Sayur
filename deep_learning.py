# ============================================================
# FULL CODE (PERBAIKAN)
# METODE 3 DIGANTI MENJADI MLP (4 MODEL)
# ============================================================

import pandas as pd
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# ==========================
# KONFIGURASI
# ==========================
EXCEL_FILE   = "hasil_ekstraksi.xlsx"
SHEET_NAME   = "scaling"
EPOCHS       = 150
BATCH_SIZE   = 32
LR           = 5e-4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_STATE = 42

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("Device:", DEVICE)

# ==========================
# LOAD DATA
# ==========================
df = pd.read_excel(EXCEL_FILE, sheet_name=SHEET_NAME)

X_raw = df.drop("label", axis=1).values.astype(np.float32)
y_raw = df["label"].values

le = LabelEncoder()
y_enc = le.fit_transform(y_raw)
labels = le.classes_.tolist()

NUM_CLASSES = len(labels)
INPUT_DIM   = X_raw.shape[1]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw).astype(np.float32)

X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_scaled, y_enc,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y_enc
)

X_train_t = torch.tensor(X_train_np)
X_test_t  = torch.tensor(X_test_np)
y_train_t = torch.tensor(y_train_np, dtype=torch.long)
y_test_t  = torch.tensor(y_test_np, dtype=torch.long)

train_ds = TensorDataset(X_train_t, y_train_t)
test_ds  = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE)

# ==========================
# HELPER
# ==========================
def train_model(model, optimizer, criterion, epochs=EPOCHS):
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()
            output = model(xb)
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()


def evaluate(model):
    model.eval()

    preds = []
    trues = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE)
            out = model(xb)

            preds.extend(out.argmax(1).cpu().numpy())
            trues.extend(yb.numpy())

    return np.array(preds), np.array(trues)


def run_experiment(model, name):
    model = model.to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    t0 = time.time()
    train_model(model, optimizer, criterion)
    waktu = time.time() - t0

    preds, trues = evaluate(model)

    acc = accuracy_score(trues, preds)
    f1  = f1_score(trues, preds, average="weighted")
    cm  = confusion_matrix(trues, preds)
    rep = classification_report(
        trues, preds,
        target_names=labels,
        output_dict=True
    )

    print(f"[{name}] Acc: {acc:.4f} | F1: {f1:.4f} | Waktu: {waktu:.1f}s")

    return {
        "name": name,
        "acc": acc,
        "f1": f1,
        "waktu": waktu,
        "cm": cm,
        "report": rep
    }

# ============================================================
# METODE 1 : TRANSFER LEARNING
# ============================================================
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, latent_dim), nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

print("\n=== METODE 1 : TRANSFER LEARNING ===")

ae = Autoencoder(INPUT_DIM, 64).to(DEVICE)
opt = optim.Adam(ae.parameters(), lr=LR)
crit = nn.MSELoss()

for _ in range(150):
    for xb, _ in train_loader:
        xb = xb.to(DEVICE)
        opt.zero_grad()
        loss = crit(ae(xb), xb)
        loss.backward()
        opt.step()

class TL_Model(nn.Module):
    def __init__(self, encoder, latent_dim):
        super().__init__()

        self.encoder = encoder
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, NUM_CLASSES)
        )

    def forward(self, x):
        return self.fc(self.encoder(x))

tl1 = run_experiment(TL_Model(ae.encoder, 64), "TL-1")
tl2 = run_experiment(TL_Model(ae.encoder, 64), "TL-2")
tl3 = run_experiment(TL_Model(ae.encoder, 64), "TL-3")

metode1_results = [tl1, tl2, tl3]

# ============================================================
# METODE 2 : CNN 1D
# ============================================================
class CNN1D(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        flat = 64 * (input_dim // 4)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        return self.fc(self.conv(x))

print("\n=== METODE 2 : CNN ===")

cnn1 = run_experiment(CNN1D(INPUT_DIM), "CNN-1")
cnn2 = run_experiment(CNN1D(INPUT_DIM), "CNN-2")
cnn3 = run_experiment(CNN1D(INPUT_DIM), "CNN-3")

metode2_results = [cnn1, cnn2, cnn3]

# ============================================================
# SIMPAN KE EXCEL
# ============================================================
all_results = metode1_results + metode2_results

perbandingan = pd.DataFrame([
    {
        "Metode":
            "Transfer Learning" if "TL" in r["name"]
            else "CNN",

        "Model": r["name"],
        "Test Accuracy": round(r["acc"], 4),
        "F1 Score": round(r["f1"], 4),
        "Waktu Training (s)": round(r["waktu"], 2)
    }
    for r in all_results
])

with pd.ExcelWriter(
    EXCEL_FILE,
    mode="a",
    engine="openpyxl",
    if_sheet_exists="replace"
) as writer:

    perbandingan.to_excel(
        writer,
        sheet_name="DL_Perbandingan_Semua",
        index=False
    )

print("\n=== SELESAI ===")
print(perbandingan.to_string(index=False))
print(f"\nHasil disimpan ke {EXCEL_FILE}")    