import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings

# Mengabaikan warnings agar log terminal tetap bersih
warnings.filterwarnings('ignore')

def run_preprocessing():
    print("Memulai otomatisasi preprocessing...")
    
    # 1. Setup Path
    # Script ini diasumsikan berjalan dari dalam folder 'preprocessing'
    input_path = '../dataset_raw/data_mentah.csv'
    output_dir = 'dataset_preprocessing'
    output_path = os.path.join(output_dir, 'data_bersih.csv')
    
    # 2. Load Dataset
    try:
        df = pd.read_csv(input_path)
        print(f"✅ Dataset mentah berhasil dimuat: {df.shape[0]} baris.")
    except FileNotFoundError:
        print(f"❌ Error: File tidak ditemukan di {input_path}")
        return

    # 3. Preprocessing Logic (Sama persis dengan Notebook Eksperimen)
    df_clean = df.dropna().copy()
    df_clean = df_clean.drop_duplicates()

    # Encoding data kategorikal
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col])

    # Standarisasi fitur numerik
    X = df_clean.iloc[:, :-1]
    y = df_clean.iloc[:, -1]

    scaler = StandardScaler()
    X_scaled_array = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled_array, columns=X.columns)

    # Menggabungkan kembali fitur dan target
    df_ready = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)

    # 4. Save Dataset Bersih
    os.makedirs(output_dir, exist_ok=True)
    df_ready.to_csv(output_path, index=False)
    print(f"✅ Otomatisasi Selesai! Data bersih disimpan di: {output_path}")

if __name__ == "__main__":
    run_preprocessing()