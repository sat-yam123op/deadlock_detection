import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from feature_extractor import feature_names


DATA_FILE = "deadlock_dataset.csv"
MODEL_FILE = "deadlock_model.pkl"


def main():

    print("Loading dataset...")
    df = pd.read_csv(DATA_FILE)

    X = df[feature_names()]
    y = df["label"]

    print("\nDataset size:", len(df))

    # -------------------------
    # Train / Test Split
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Train size:", len(X_train))
    print("Test size:", len(X_test))

    # -------------------------
    # Model
    # -------------------------
    print("\nTraining RandomForest model...")

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    # -------------------------
    # Evaluation
    # -------------------------
    print("\nEvaluating...")

    pred = model.predict(X_test)

    print("\nClassification Report:\n")
    print(classification_report(y_test, pred))

    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, pred))

    # -------------------------
    # Feature Importance
    # -------------------------
    print("\nFeature Importance:\n")

    for name, val in zip(feature_names(), model.feature_importances_):
        print(f"{name:25s} {val:.3f}")

    # -------------------------
    # Save model
    # -------------------------
    joblib.dump(model, MODEL_FILE)

    print("\nModel saved to:", MODEL_FILE)


# ---------------------------------
if __name__ == "__main__":
    main()
