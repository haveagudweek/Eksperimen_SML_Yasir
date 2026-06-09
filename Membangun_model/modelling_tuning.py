import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import mlflow
import dagshub
import warnings
from mlflow.models import infer_signature
import time

warnings.filterwarnings('ignore')

# 1. Inisialisasi DagsHub (Sesuai dengan repo kamu)
dagshub.init(repo_owner='haveagudweek', repo_name='SML_Project', mlflow=True)
mlflow.set_experiment("Eksperimen_SML_Advance")

def train_and_log_model():
    print("Memuat dataset bersih...")
    # Pastikan data_bersih.csv sudah ada di folder yang sama
    df = pd.read_csv('data_bersih.csv')
    
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Setup Hyperparameter Tuning
    rf = RandomForestClassifier(random_state=42)
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10, 20]
    }
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, scoring='accuracy', n_jobs=-1)

    # 3. Memulai MLflow Run dengan Manual Logging
    with mlflow.start_run(run_name="RandomForest_Tuning_Advance"):
        print("Melakukan Hyperparameter Tuning... (Tunggu sebentar)")
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)

        # Hitung Metrik Evaluasi
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        print(f"Model terbaik ditemukan dengan akurasi: {acc:.4f}")
        print("Menyimpan log, metrik, dan artefak ke DagsHub...")

        # -- LOGGING MANUAL PARAMETER & METRIK --
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        })

        # -- LOGGING MODEL --
      # -- LOGGING MODEL --
        print("Menyimpan model ke MLflow...")
        # Membuat signature agar MLflow tahu format data kita
        signature = infer_signature(X_train, best_model.predict(X_train))

        mlflow.sklearn.log_model(
            sk_model=best_model, 
            artifact_path="model",
            signature=signature
        )

        # -- ARTEFAK TAMBAHAN 1: Confusion Matrix Plot --
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path) # Upload artefak ke MLflow

        # -- ARTEFAK TAMBAHAN 2: Classification Report txt --
        report = classification_report(y_test, y_pred)
        report_path = "classification_report.txt"
        with open(report_path, "w") as f:
            f.write(report)
        mlflow.log_artifact(report_path) # Upload artefak ke MLflow

        print("Sedang mengunggah model ke DagsHub (proses ini butuh waktu)...")
        time.sleep(15) # Memberi jeda 15 detik agar koneksi tidak terputus sebelum upload selesai
        print("✅ Model dan artifacts berhasil disimpan ke MLflow / DagsHub!")


if __name__ == "__main__":
    train_and_log_model()