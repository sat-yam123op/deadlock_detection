import joblib
import pandas as pd

from simulator_engine import SimulatorEngine
from graph_builder import build_wait_for_graph
from deadlock_checker import detect_deadlock
from feature_extractor import extract_features, feature_names


MODEL_FILE = "deadlock_model.pkl"


class DeadlockPredictor:

    def __init__(self, model_path=MODEL_FILE):
        print("Loading model...")
        self.model = joblib.load(model_path)
        print("Model loaded")

    # ---------------------------------
    def predict_from_snapshot(self, total, alloc, req, avail):

        G = build_wait_for_graph(alloc, req, avail)

        feats = extract_features(total, alloc, req, avail, G)

        X = pd.DataFrame([feats], columns=feature_names())

        prob = self.model.predict_proba(X)[0][1]
        pred = self.model.predict(X)[0]

        classical_deadlock, cycle = detect_deadlock(G)

        result = {
            "ml_prediction": int(pred),
            "ml_deadlock_probability": float(prob),
            "classical_deadlock": classical_deadlock,
            "cycle": cycle,
            "graph": G,
            "features": feats
        }

        return result


# ---------------------------------
# Quick test mode
# ---------------------------------
if __name__ == "__main__":

    sim = SimulatorEngine(5, 3, 5)
    total, alloc, req, avail = sim.generate_snapshot()

    predictor = DeadlockPredictor()

    res = predictor.predict_from_snapshot(total, alloc, req, avail)

    print("\n=== SNAPSHOT ===")
    print("Total:", total)
    print("\nAllocation:\n", alloc)
    print("\nRequest:\n", req)
    print("\nAvailable:", avail)

    print("\n=== RESULTS ===")
    print("ML Prediction:", res["ml_prediction"])
    print("ML Deadlock Probability:", round(res["ml_deadlock_probability"], 3))
    print("Classical Deadlock:", res["classical_deadlock"])
