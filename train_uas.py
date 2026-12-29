import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree


SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance.csv"
FEATURES = ["gpa", "attendance_rate", "study_hours_per_week", "assignment_score"]
TARGET = "graduation_status"
MODEL_PATH = BASE_DIR / "model_kelulusan_dt.joblib"
CONFIG_PATH = BASE_DIR / "config.json"


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"File dataset '{DATA_PATH.name}' tidak ditemukan. "
            "Letakkan file tersebut di direktori yang sama dengan skrip ini."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"Jumlah data awal       : {len(df)} baris, {df.shape[1]} kolom")

    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing_columns)}")

    df = df.drop_duplicates()
    print(f"Jumlah data pasca-dedup: {len(df)} baris")
    print("Missing values per kolom:")
    print(df[required_columns].isna().sum())

    df = df.dropna(subset=[TARGET]).copy()
    try:
        numeric_targets = pd.to_numeric(df[TARGET], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Kolom '{TARGET}' harus berisi nilai numerik 0 atau 1.") from exc

    if not numeric_targets.isin([0, 1]).all():
        invalid_values = numeric_targets[~numeric_targets.isin([0, 1])].unique().tolist()
        raise ValueError(
            f"Kolom '{TARGET}' hanya boleh berisi 0 atau 1. Nilai tidak valid: {invalid_values}"
        )

    try:
        features = df[FEATURES].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Semua kolom fitur harus berisi nilai numerik atau kosong.") from exc

    if features.isna().all(axis=0).any():
        empty_features = features.columns[features.isna().all()].tolist()
        raise ValueError(
            "Kolom fitur berikut seluruh nilainya kosong sehingga median tidak dapat "
            f"dihitung: {', '.join(empty_features)}"
        )

    return features, numeric_targets.astype(int)


def main() -> None:
    X, y = load_dataset()

    class_counts = y.value_counts()
    if len(class_counts) != 2:
        raise ValueError(
            f"Target harus memiliki kedua kelas (0 dan 1); ditemukan: {class_counts.to_dict()}"
        )
    if class_counts.min() < 5:
        raise ValueError(
            "Setiap kelas memerlukan minimal 5 data agar pembagian stratified dan "
            f"5-fold cross-validation dapat dilakukan. Jumlah kelas: {class_counts.to_dict()}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    train_class_counts = y_train.value_counts()
    if train_class_counts.min() < 5:
        raise ValueError(
            "Setiap kelas harus memiliki minimal 5 data pada data train untuk "
            f"5-fold cross-validation. Jumlah kelas train: {train_class_counts.to_dict()}"
        )
    print(f"\nUkuran Data Train: {len(X_train)} | Ukuran Data Test: {len(X_test)}")

    pipe_dt = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(random_state=SEED)),
        ]
    )
    param_grid = {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [3, 4, 5, 6, None],
        "clf__min_samples_split": [2, 5, 10],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid_dt = GridSearchCV(
        estimator=pipe_dt,
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    grid_dt.fit(X_train, y_train)

    best_dt = grid_dt.best_estimator_
    print("\n=== HASIL TUNING DECISION TREE (5-Fold CV pada Train) ===")
    print("Parameter Terbaik      :", grid_dt.best_params_)
    print("F1-Score CV Terbaik    :", round(grid_dt.best_score_, 4))

    y_pred_dt = best_dt.predict(X_test)
    acc_dt = accuracy_score(y_test, y_pred_dt)
    prec_dt = precision_score(y_test, y_pred_dt, zero_division=0)
    rec_dt = recall_score(y_test, y_pred_dt, zero_division=0)
    f1_dt = f1_score(y_test, y_pred_dt, zero_division=0)
    cm_dt = confusion_matrix(y_test, y_pred_dt, labels=[0, 1])

    print("\n=== EVALUASI DECISION TREE (DATA TEST) ===")
    print(f"Accuracy  : {acc_dt:.4f}")
    print(f"Precision : {prec_dt:.4f}")
    print(f"Recall    : {rec_dt:.4f}")
    print(f"F1-Score  : {f1_dt:.4f} (Metrik Utama)")
    print("Confusion Matrix:")
    print(cm_dt)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred_dt,
            labels=[0, 1],
            target_names=["Terlambat (0)", "Tepat Waktu (1)"],
            zero_division=0,
        )
    )

    pipe_rf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ]
    )
    pipe_rf.fit(X_train, y_train)
    y_pred_rf = pipe_rf.predict(X_test)

    print("=== PEMBANDING: RANDOM FOREST (DATA TEST) ===")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred_rf):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred_rf, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred_rf, zero_division=0):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred_rf, zero_division=0):.4f}")

    sample_df = X_test.copy()
    sample_df["Aktual"] = y_test
    sample_df["Prediksi"] = y_pred_dt
    sample_df["Status"] = np.where(
        sample_df["Aktual"] == sample_df["Prediksi"], "Benar", "Salah"
    )
    print("\n=== 3 CONTOH PREDIKSI (DATA TEST) ===")
    print(sample_df.head(3).to_string())

    confusion_matrix_path = BASE_DIR / "confusion_matrix_dt.png"
    tree_visualization_path = BASE_DIR / "decision_tree_viz.png"

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_dt,
        display_labels=["Terlambat (0)", "Tepat Waktu (1)"],
    )
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix - Decision Tree (Test Set)")
    plt.tight_layout()
    plt.savefig(confusion_matrix_path, dpi=150)
    plt.close()

    plt.figure(figsize=(14, 8))
    plot_tree(
        best_dt.named_steps["clf"],
        feature_names=FEATURES,
        class_names=["Terlambat", "Tepat Waktu"],
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Visualisasi Pohon Keputusan (Best Model)")
    plt.tight_layout()
    plt.savefig(tree_visualization_path, dpi=150)
    plt.close()

    joblib.dump(best_dt, MODEL_PATH)
    config = {
        "seed": SEED,
        "dataset": DATA_PATH.name,
        "features": FEATURES,
        "target": TARGET,
        "best_params": grid_dt.best_params_,
        "cv_f1_score": round(float(grid_dt.best_score_), 4),
        "test_metrics_dt": {
            "accuracy": round(float(acc_dt), 4),
            "precision": round(float(prec_dt), 4),
            "recall": round(float(rec_dt), 4),
            "f1_score": round(float(f1_dt), 4),
        },
    }
    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print(f"\nModel & preprocessing tersimpan di: {MODEL_PATH.name}")
    print(f"Konfigurasi tersimpan di          : {CONFIG_PATH.name}")
    print(
        "Grafik tersimpan di               : "
        f"{confusion_matrix_path.name}, {tree_visualization_path.name}"
    )


if __name__ == "__main__":
    main()
