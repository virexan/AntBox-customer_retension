
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve

base = Path(__file__).resolve().parent.parent
out = base / "outputs"

df = pd.read_csv(out / "backtest_data.csv")

train = df[df["cutoff"] == "2011-03-01"].copy()
test = df[df["cutoff"] == "2011-06-01"].copy()

features = [
    "recency",
    "frequency",
    "monetary",
    "total_qty",
    "avg_order"
]

x_train = train[features].copy()
x_test = test[features].copy()

for col in features:
    x_train[col] = np.log1p(x_train[col].clip(lower=0))
    x_test[col] = np.log1p(x_test[col].clip(lower=0))

x_train = x_train.replace([np.inf, -np.inf], np.nan).fillna(0)
x_test = x_test.replace([np.inf, -np.inf], np.nan).fillna(0)

y_train = train["churn"]
y_test = test["churn"]

model = Pipeline([
    ("scale", StandardScaler()),
    ("lr", LogisticRegression(C=1.0, max_iter=1000))
])

model.fit(x_train, y_train)

ml_prob = model.predict_proba(x_test)[:, 1]

base_prob = np.clip(test["recency"].values / 180, 0.01, 0.99)

results = []

for name, prob in [
    ("Recency Baseline", base_prob),
    ("Logistic Regression", ml_prob)
]:
    results.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, prob),
        "PR-AUC": average_precision_score(y_test, prob),
        "Brier Score": brier_score_loss(y_test, prob)
    })

metrics = pd.DataFrame(results)
metrics.to_csv(out / "model_metrics.csv", index=False)

pred = test[["customer_id", "churn", "recency", "monetary"]].copy()
pred["baseline_probability"] = base_prob
pred["ml_probability"] = ml_prob
pred.to_csv(out / "predictions.csv", index=False)

plt.figure(figsize=(7, 5))

for name, prob in [
    ("Recency Baseline", base_prob),
    ("Logistic Regression", ml_prob)
]:
    actual, predicted = calibration_curve(
        y_test, prob, n_bins=10, strategy="quantile"
    )
    plt.plot(predicted, actual, marker="o", label=name)

plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect Calibration")
plt.xlabel("Mean Predicted Churn Probability")
plt.ylabel("Actual Churn Rate")
plt.title("Model Calibration")
plt.legend()
plt.tight_layout()
plt.savefig(out / "calibration.png", dpi=300)
plt.close()

print("\nModel Evaluation")
print(metrics.round(4).to_string(index=False))
print("\nSaved:")
print("outputs/model_metrics.csv")
print("outputs/predictions.csv")
print("outputs/calibration.png")
