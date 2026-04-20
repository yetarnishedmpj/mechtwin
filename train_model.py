import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from pathlib import Path

def train_lightweight_model(max_samples=1000):
    """Trains a CPU-only model on a limited subset of data to save resources."""
    
    data_path = Path("outputs/simulated_rotating_system_data.csv")
    if not data_path.exists():
        print("Error: No data found! Run 'python main.py' first.")
        return

    # Load data and limit samples immediately to save RAM
    df = pd.read_csv(data_path).head(max_samples)
    
    # Feature selection
    features = ["rpm", "load", "temperature_c", "vibration_g"]
    X = df[features]

    print(f"Training CPU-based model on ONLY {len(X)} samples (Resource Safe)...")
    
    # IsolationForest runs on CPU, NOT GPU. n_jobs=1 ensures it uses only 1 CPU core.
    model = IsolationForest(contamination=0.1, random_state=42, n_jobs=1) 
    model.fit(X)

    # Save the model
    model_dir = Path("ml/saved_models")
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "anomaly_detector.joblib")
    
    print(f"Success: Model saved to {model_dir / 'anomaly_detector.joblib'}")

if __name__ == "__main__":
    train_lightweight_model()
