import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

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
RUNS         = 3

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

COLORS = {
    "primary":   "#2563EB",
    "secondary": "#10B981",
    "accent":    "#F59E0B",
    "danger":    "#EF4444",
    "bg":        "#F8FAFC",
    "card":      "#FFFFFF",
    "text":      "#1E293B",
    "muted":     "#94A3B8",
    "runs":      ["#2563EB", "#10B981", "#F59E0B"],
}

plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
    "figure.facecolor":   COLORS["bg"],
    "axes.facecolor":     COLORS["card"],
})

# ==========================
# LOAD DATA
# ==========================
df      = pd.read_excel(EXCEL_FILE, sheet_name=SHEET_NAME)
X_raw   = df.drop("label", axis=1).values.astype(np.float32)
y_raw   = df["label"].values
le      = LabelEncoder()
y_enc   = le.fit_transform(y_raw)
labels  = le.classes_.tolist()
NUM_CLASSES = len(labels)
INPUT_DIM   = X_raw.shape[1]

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_raw).astype(np.float32)

X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_scaled, y_enc, test_size=0.2,
    random_state=RANDOM_STATE, stratify=y_enc
)

X_train_t = torch.tensor(X_train_np)
X_test_t  = torch.tensor(X_test_np)
y_train_t = torch.tensor(y_train_np, dtype=torch.long)
y_test_t  = torch.tensor(y_test_np,  dtype=torch.long)

train_ds     = TensorDataset(X_train_t, y_train_t)
test_ds      = TensorDataset(X_test_t,  y_test_t)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

# ==========================
# MODEL CNN 1D
# ==========================
class CNN1D(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
        )
        flat = 64 * (input_dim // 4)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 128), nn.ReLU(),
            nn.Linear(128, NUM_CLASSES),
        )
    def forward(self, x):
        return self.fc(self.conv(x.unsqueeze(1)))

# ==========================
# TRAINING + TRACKING
# ==========================
def train_and_track(model, epochs=EPOCHS):
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    train_acc_hist, train_loss_hist = [], []

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct    += (out.argmax(1) == yb).sum().item()
            total      += len(yb)
        train_loss_hist.append(total_loss / total)
        train_acc_hist.append(correct / total)

    # Evaluasi
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            out = model(xb.to(DEVICE))
            preds.extend(out.argmax(1).cpu().numpy())
            trues.extend(yb.numpy())

    return (
        np.array(train_acc_hist),
        np.array(train_loss_hist),
        np.array(preds),
        np.array(trues),
    )

# ==========================
# JALANKAN 3 RUN
# ==========================
print("Training CNN (3 runs)...")
all_acc, all_loss, all_preds, all_trues = [], [], [], []

for i in range(RUNS):
    print(f"  Run {i+1}...")
    acc_h, loss_h, preds, trues = train_and_track(CNN1D(INPUT_DIM))
    all_acc.append(acc_h)
    all_loss.append(loss_h)
    all_preds.append(preds)
    all_trues.append(trues)

test_accs = [accuracy_score(t, p) for t, p in zip(all_trues, all_preds)]
test_f1s  = [f1_score(t, p, average="weighted") for t, p in zip(all_trues, all_preds)]
best_run  = int(np.argmax(test_accs))
print(f"  Best run: CNN-{best_run+1} | Acc: {test_accs[best_run]:.4f} | F1: {test_f1s[best_run]:.4f}")

# ==========================
# PLOT
# ==========================
fig = plt.figure(figsize=(18, 14), facecolor=COLORS["bg"])
fig.suptitle("CNN 1D — Analisis Performa", fontsize=18, fontweight="bold",
                color=COLORS["text"], y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── 1. Training Accuracy per Epoch ──────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
for i, acc in enumerate(all_acc):
    ax1.plot(acc, color=COLORS["runs"][i], linewidth=1.8,
                label=f"CNN-{i+1} ({test_accs[i]*100:.1f}%)",
                alpha=0.85 if i != best_run else 1.0,
                linestyle="--" if i != best_run else "-")
ax1.set_title("Training Accuracy per Epoch", fontsize=11, fontweight="bold", color=COLORS["text"])
ax1.set_xlabel("Epoch", color=COLORS["muted"])
ax1.set_ylabel("Accuracy", color=COLORS["muted"])
ax1.legend(fontsize=8)
ax1.set_ylim(0, 1.05)

# ── 2. Training Loss per Epoch ───────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
for i, loss in enumerate(all_loss):
    ax2.plot(loss, color=COLORS["runs"][i], linewidth=1.8,
                label=f"CNN-{i+1}",
                alpha=0.85 if i != best_run else 1.0,
                linestyle="--" if i != best_run else "-")
ax2.set_title("Training Loss per Epoch", fontsize=11, fontweight="bold", color=COLORS["text"])
ax2.set_xlabel("Epoch", color=COLORS["muted"])
ax2.set_ylabel("Loss", color=COLORS["muted"])
ax2.legend(fontsize=8)

# ── 3. Perbandingan Accuracy & F1 Score ─────────────────────
ax3 = fig.add_subplot(gs[0, 2])
x       = np.arange(RUNS)
width   = 0.35
bars1   = ax3.bar(x - width/2, [a*100 for a in test_accs], width,
                    label="Accuracy", color=COLORS["primary"], alpha=0.85)
bars2   = ax3.bar(x + width/2, [f*100 for f in test_f1s], width,
                    label="F1-Score", color=COLORS["secondary"], alpha=0.85)
ax3.set_title("Accuracy & F1-Score per Run", fontsize=11, fontweight="bold", color=COLORS["text"])
ax3.set_xticks(x)
ax3.set_xticklabels([f"CNN-{i+1}" for i in range(RUNS)])
ax3.set_ylabel("Score (%)", color=COLORS["muted"])
ax3.set_ylim(0, 110)
ax3.legend(fontsize=8)
for bar in list(bars1) + list(bars2):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                fontsize=7.5, color=COLORS["text"])

# ── 4. Confusion Matrix — Best Run ───────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
cm   = confusion_matrix(all_trues[best_run], all_preds[best_run])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax4,
            xticklabels=labels, yticklabels=labels,
            linewidths=0.5, linecolor="#E2E8F0",
            annot_kws={"size": 10, "weight": "bold"})
ax4.set_title(f"Confusion Matrix — CNN-{best_run+1} (Best Run)",
                fontsize=11, fontweight="bold", color=COLORS["text"])
ax4.set_xlabel("Predicted", color=COLORS["muted"])
ax4.set_ylabel("Actual", color=COLORS["muted"])
ax4.tick_params(axis="x", rotation=30)
ax4.tick_params(axis="y", rotation=0)

# ── 5. Per-Class F1 Score — Best Run ─────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
from sklearn.metrics import classification_report
rep  = classification_report(all_trues[best_run], all_preds[best_run],
                                target_names=labels, output_dict=True)
cls_f1    = [rep[l]["f1-score"] for l in labels]
cls_prec  = [rep[l]["precision"] for l in labels]
cls_rec   = [rep[l]["recall"] for l in labels]
xc        = np.arange(len(labels))
w         = 0.25
ax5.bar(xc - w,   cls_prec, w, label="Precision", color=COLORS["primary"],   alpha=0.85)
ax5.bar(xc,       cls_rec,  w, label="Recall",    color=COLORS["secondary"], alpha=0.85)
ax5.bar(xc + w,   cls_f1,   w, label="F1-Score",  color=COLORS["accent"],    alpha=0.85)
ax5.set_title(f"Per-Class Metrics — CNN-{best_run+1}",
                fontsize=11, fontweight="bold", color=COLORS["text"])
ax5.set_xticks(xc)
ax5.set_xticklabels(labels, rotation=15)
ax5.set_ylabel("Score", color=COLORS["muted"])
ax5.set_ylim(0, 1.15)
ax5.legend(fontsize=8)

# ── 6. Ringkasan Statistik ───────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis("off")
summary_data = [
    ["Run", "Accuracy", "F1-Score"],
    *[[f"CNN-{i+1}", f"{test_accs[i]*100:.2f}%", f"{test_f1s[i]*100:.2f}%"]
        for i in range(RUNS)],
    ["─"*6, "─"*8, "─"*8],
    ["Best",  f"{max(test_accs)*100:.2f}%", f"{test_f1s[best_run]*100:.2f}%"],
    ["Mean",  f"{np.mean(test_accs)*100:.2f}%", f"{np.mean(test_f1s)*100:.2f}%"],
    ["Std",   f"{np.std(test_accs)*100:.2f}%",  f"{np.std(test_f1s)*100:.2f}%"],
]
tbl = ax6.table(cellText=summary_data[1:], colLabels=summary_data[0],
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.8)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#E2E8F0")
    if r == 0:
        cell.set_facecolor(COLORS["primary"])
        cell.set_text_props(color="white", fontweight="bold")
    elif r == len(summary_data) - 3:
        cell.set_facecolor("#F1F5F9")
    elif r > len(summary_data) - 4:
        cell.set_facecolor("#EFF6FF")
    else:
        cell.set_facecolor(COLORS["card"])
ax6.set_title("Ringkasan Performa CNN", fontsize=11,
                fontweight="bold", color=COLORS["text"], pad=10)

plt.savefig("visualisasi_cnn.png", dpi=150, bbox_inches="tight",
            facecolor=COLORS["bg"])
print("Tersimpan: visualisasi_cnn.png")
plt.show()
