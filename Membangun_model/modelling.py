import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

def train_basic_model():
    print("Memuat dataset bersih...")
    df = pd.read_csv('data_bersih.csv')
    
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="Basic_RandomForest_Autolog"):
        print("Melatih model dasar...")
        rf = RandomForestClassifier(random_state=42)
        rf.fit(X_train, y_train)
        
        score = rf.score(X_test, y_test)
        print(f"Model dasar selesai dilatih dengan akurasi: {score:.4f}")

if __name__ == "__main__":
    train_basic_model()