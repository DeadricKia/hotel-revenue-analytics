import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss


# 1. Load dataset

df = pd.read_csv("data/hotels_prepared.csv")


# 2. Define input features and target

features = [
    "hotel",
    "lead_time",
    "market_segment",
    "distribution_channel"
]

X = df[features]
y = df["is_canceled"]


# 3. Reconstruct booking dates

months = {
    "January": 1, "February": 2, "March": 3,
    "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9,
    "October": 10, "November": 11, "December": 12
}

df["arrival_date"] = pd.to_datetime({
    "year": df["arrival_date_year"],
    "month": df["arrival_date_month"].map(months),
    "day": df["arrival_date_day_of_month"]
})

df["booking_date"] = (
    df["arrival_date"]
    - pd.to_timedelta(df["lead_time"], unit="D")
)

df["outcome_date"] = pd.to_datetime(df["reservation_status_date"])


# 4. Define experimental dates

cutoff = pd.Timestamp("2017-01-01")

validation_start = pd.Timestamp("2016-01-01")
validation_end = pd.Timestamp("2016-09-01")

buffer = pd.Timedelta(days=70)


# 5. Create training, development, validation and test masks

train_mask = (
    (df["booking_date"] < cutoff)
    & (df["arrival_date"] < cutoff - buffer)
    & (df["outcome_date"] < cutoff)
)

development_mask = (
    train_mask
    & (df["booking_date"] < validation_start)
    & (df["arrival_date"] < validation_start - buffer)
    & (df["outcome_date"] < validation_start)
)

validation_mask = (
    train_mask
    & (df["booking_date"] >= validation_start)
    & (df["booking_date"] < validation_end)
    & (df["arrival_date"] < validation_end)
)

test_mask = df["booking_date"] >= cutoff


# 6. Create datasets

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_dev = X.loc[development_mask]
y_dev = y.loc[development_mask]

X_val = X.loc[validation_mask]
y_val = y.loc[validation_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]


# 7. Dataset comparison

split_summary = pd.DataFrame({
    "Dataset": ["Development", "Validation", "Full training", "Test"],

    "Reservations": [
        len(y_dev), len(y_val), len(y_train), len(y_test)
    ],

    "Cancellation rate (%)": [
        y_dev.mean() * 100,
        y_val.mean() * 100,
        y_train.mean() * 100,
        y_test.mean() * 100
    ],

    "Average lead time": [
        X_dev["lead_time"].mean(),
        X_val["lead_time"].mean(),
        X_train["lead_time"].mean(),
        X_test["lead_time"].mean()
    ]
})

print("\n--- Dataset Comparison ---")
print(split_summary.round(2).to_string(index=False))


# 8. Validate development cohort

future_arrivals = df.loc[
    development_mask
    & (df["arrival_date"] >= validation_start)
]

print("\n--- Data Bias Validation ---")
print("Future arrival reservations:", len(future_arrivals))


# 9. Prepare features

categorical_features = [
    "hotel",
    "market_segment",
    "distribution_channel"
]

numerical_features = ["lead_time"]

preprocessor = ColumnTransformer([
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("numbers", StandardScaler(), numerical_features)
])


# 10. Define models

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# 11. Compare models using validation data

results = []

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    candidate = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", clone(classifier))
    ])

    candidate.fit(X_dev, y_dev)

    probabilities = candidate.predict_proba(X_val)[:, 1]

    results.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "Brier score": brier_score_loss(y_val, probabilities)
    })

comparison = pd.DataFrame(results).sort_values("Brier score")

print("\n--- Model Comparison ---")
print(comparison.round(4).to_string(index=False))


# 12. Validation baseline

baseline_prob = [y_dev.mean()] * len(y_val)

baseline_brier = brier_score_loss(y_val, baseline_prob)

print(f"\nValidation baseline Brier score: {baseline_brier:.4f}")

# 13. Final model training

selected_name = comparison.iloc[0]["Model"]

final_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("classifier", clone(models[selected_name]))
])

final_model.fit(X_train, y_train)

print(f"\nSelected model: {selected_name}")


# 14. Test set evaluation

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_auc = roc_auc_score(y_test, test_probabilities)
test_brier = brier_score_loss(y_test, test_probabilities)

test_baseline = brier_score_loss(
    y_test,
    [y_train.mean()] * len(y_test)
)

print("\n--- Final Model Evaluation ---")

print(f"Test ROC-AUC: {test_auc:.4f}")
print(f"Test Brier score: {test_brier:.4f}")
print(f"Baseline Brier score: {test_baseline:.4f}")

print(f"Average predicted cancellation rate: {test_probabilities.mean():.2%}")
print(f"Actual cancellation rate: {y_test.mean():.2%}")

# 15. Probability calibration

prediction_results = pd.DataFrame({
    "predicted_probability": test_probabilities,
    "actual_outcome": y_test.to_numpy()
})

prediction_results["risk_band"] = pd.cut(
    prediction_results["predicted_probability"],
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
    include_lowest=True
)

calibration = prediction_results.groupby(
    "risk_band", observed=True
).agg(
    bookings=("actual_outcome", "size"),
    predicted_rate=("predicted_probability", "mean"),
    actual_rate=("actual_outcome", "mean")
)

calibration[["predicted_rate", "actual_rate"]] *= 100

calibration["difference_pp"] = (
    calibration["actual_rate"]
    - calibration["predicted_rate"]
)

print("\n--- Probability Calibration ---")
print(calibration.round(2))

# 16. Export prediction results

prediction_export = X_test.copy()

prediction_export["arrival_date"] = df.loc[
    X_test.index, "arrival_date"
]

prediction_export["booking_date"] = df.loc[
    X_test.index, "booking_date"
]

prediction_export["actual_cancellation"] = y_test
prediction_export["predicted_probability"] = test_probabilities

prediction_export.to_csv(
    "data/test_predictions.csv",
    index=False
)

print("\nPredictions exported successfully!")

# 17. Export model results for Power BI

from pathlib import Path

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

model_metrics = pd.DataFrame([{
    "model": selected_name,
    "test_reservations": len(y_test),
    "roc_auc": test_auc,
    "brier_score": test_brier,
    "baseline_brier_score": test_baseline,
    "predicted_cancellation_pct": test_probabilities.mean() * 100,
    "actual_cancellation_pct": y_test.mean() * 100
}])

comparison.to_csv("outputs/model_comparison.csv", index=False)

calibration.reset_index().to_csv(
    "outputs/model_calibration.csv", index=False
)

model_metrics.to_csv("outputs/model_metrics.csv", index=False)

split_summary.to_csv("outputs/dataset_comparison.csv", index=False)

print("\nModel results exported successfully!")