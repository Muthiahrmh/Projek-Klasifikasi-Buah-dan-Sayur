import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# ==========================
# LOAD DATA
# ==========================
df = pd.read_excel("hasil_ekstraksi.xlsx", sheet_name="scaling")

X = df.drop("label", axis=1)
y = df["label"]

labels = sorted(y.unique())

# ==========================
# SPLIT DATA
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# 🔥 SVM (PIPELINE + GRID SEARCH)
# ==========================
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC())
])

param_grid = {
    'svm__C': [0.1, 1, 10, 50, 100],
    'svm__gamma': [1, 0.1, 0.01, 0.001],
    'svm__kernel': ['rbf']
}

grid_svm = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    n_jobs=-1
)

grid_svm.fit(X_train, y_train)
svm_best = grid_svm.best_estimator_

pred_svm = svm_best.predict(X_test)
acc_svm = accuracy_score(y_test, pred_svm)
f1_svm = f1_score(y_test, pred_svm, average='weighted')

cm_svm_df = pd.DataFrame(
    confusion_matrix(y_test, pred_svm),
    index=labels,
    columns=labels
)

report_svm = pd.DataFrame(
    classification_report(y_test, pred_svm, output_dict=True)
).transpose()

# ==========================
# 🌲 RANDOM FOREST
# ==========================
rf = RandomForestClassifier(
    n_estimators=400,
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, pred_rf)
f1_rf = f1_score(y_test, pred_rf, average='weighted')

cm_rf_df = pd.DataFrame(
    confusion_matrix(y_test, pred_rf),
    index=labels,
    columns=labels
)

report_rf = pd.DataFrame(
    classification_report(y_test, pred_rf, output_dict=True)
).transpose()

# ==========================
# 🔁 CROSS VALIDATION
# ==========================
cv_svm = cross_val_score(svm_best, X, y, cv=10)
cv_rf = cross_val_score(rf, X, y, cv=10)

# ==========================
# 📊 PERBANDINGAN
# ==========================
perbandingan = pd.DataFrame({
    "Model": ["SVM", "Random Forest"],
    "Test Accuracy": [acc_svm, acc_rf],
    "F1 Score": [f1_svm, f1_rf],
    "CV Accuracy": [cv_svm.mean(), cv_rf.mean()]
})

# ==========================
# 💾 SIMPAN FILE
# ==========================
with pd.ExcelWriter(
    "hasil_ekstraksi.xlsx",
    mode="a",
    engine="openpyxl",
    if_sheet_exists="replace"
) as writer:

    cm_svm_df.to_excel(writer, sheet_name="SVM_Confusion")
    report_svm.to_excel(writer, sheet_name="SVM_Report")

    cm_rf_df.to_excel(writer, sheet_name="RF_Confusion")
    report_rf.to_excel(writer, sheet_name="RF_Report")

    perbandingan.to_excel(
        writer,
        sheet_name="Perbandingan_Model",
        index=False
    )

# ==========================
# OUTPUT
# ==========================
print("🔥 Training selesai")
print("Akurasi SVM:", acc_svm)
print("Akurasi RF:", acc_rf)

print("CV SVM:", cv_svm.mean())
print("CV RF:", cv_rf.mean())

print("Best SVM Params:", grid_svm.best_params_)