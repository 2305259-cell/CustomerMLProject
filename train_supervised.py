# ==========================================================
# Customer Purchase Prediction
# Train and Compare Supervised Learning Models
# ==========================================================

import os
import warnings
import joblib
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================================
# Create folders
# ==========================================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

data = pd.read_csv("dataset/cleaned_online_shoppers.csv")

print(data.head())

# ==========================================================
# Features and Target
# ==========================================================

X = data.drop("Revenue", axis=1)
y = data["Revenue"]

# ==========================================================
# Split Dataset
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================================
# Feature Scaling
# ==========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "models/scaler.pkl")

print("\nScaler Saved!")

# ==========================================================
# Create Models
# ==========================================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

    "XGBoost":
        XGBClassifier(
            random_state=42,
            eval_metric="logloss"
        )

}

# ==========================================================
# Train Models
# ==========================================================

results = []

for name, model in models.items():

    print("\n")
    print("=" * 60)
    print(name)
    print("=" * 60)

    # Train model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # Print Results

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    # Save model

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        model,
        os.path.join("models", filename)
    )

    # Save results

    results.append({

        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1

    })

# ==========================================================
# Comparison Table
# ==========================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(comparison)

comparison.to_csv(
    "outputs/supervised_results.csv",
    index=False
)

# ==========================================================
# Best Model
# ==========================================================

best = comparison.iloc[0]

print("\n")
print("=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Model     :", best["Model"])
print("Accuracy  :", round(best["Accuracy"], 4))
print("Precision :", round(best["Precision"], 4))
print("Recall    :", round(best["Recall"], 4))
print("F1 Score  :", round(best["F1 Score"], 4))

print("\nAll models saved successfully!")
print("Comparison CSV saved successfully!")
print("Project Step Completed!")