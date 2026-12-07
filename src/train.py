"""Train and evaluate missed-appointment models, then write metrics and figures to reports/.

Run from the project root:  python -m src.train
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.prepare import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_dataset, time_split

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CALL_SHARE = 0.20  # the clinic can phone the 20% of patients with the highest risk


def logistic_model():
    """Interpretable baseline."""
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))])


def boosting_model():
    """Gradient-boosted trees, which capture interactions such as lead time x age."""
    pre = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    n_num = len(NUMERIC_FEATURES)
    categorical_mask = [False] * n_num + [True] * len(CATEGORICAL_FEATURES)
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        categorical_features=categorical_mask,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    return Pipeline([("pre", pre), ("model", model)])


def capture_rate(y_true, scores, share=CALL_SHARE):
    """Share of all no-shows found if the clinic contacts the top `share` of patients by risk."""
    y_true = np.asarray(y_true)
    n_call = max(1, int(round(len(scores) * share)))
    top = np.argsort(-np.asarray(scores))[:n_call]
    return float(y_true[top].sum() / max(1, y_true.sum()))


def evaluate(y_true, scores):
    return {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 3),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 3),
        "brier": round(float(brier_score_loss(y_true, scores)), 4),
        f"no_shows_caught_calling_top_{int(CALL_SHARE * 100)}pct": round(capture_rate(y_true, scores), 3),
    }


def age_group(age):
    return pd.cut(age, bins=[-1, 17, 39, 64, 200], labels=["0-17", "18-39", "40-64", "65+"])


def subgroup_report(test, scores):
    """Check the model works similarly across age groups and genders."""
    frame = test[[TARGET, "age", "gender"]].copy()
    frame["score"] = scores
    frame["age_group"] = age_group(frame["age"])
    rows = []
    for column in ["age_group", "gender"]:
        for value, part in frame.groupby(column, observed=True):
            if part[TARGET].nunique() < 2:
                continue
            rows.append(
                {
                    "group": f"{column}={value}",
                    "appointments": int(len(part)),
                    "no_show_rate": round(float(part[TARGET].mean()), 3),
                    "roc_auc": round(float(roc_auc_score(part[TARGET], part["score"])), 3),
                }
            )
    return rows


def plot_calibration(y_true, scores, path):
    prob_true, prob_pred = calibration_curve(y_true, scores, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    ax.plot(prob_pred, prob_true, marker="o", label="Gradient boosting")
    ax.set_xlabel("Predicted probability of a no-show")
    ax.set_ylabel("Observed no-show rate")
    ax.set_title("Calibration on the test period")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_no_show_by_lead_time(df, path):
    bins = [-1, 0, 2, 7, 14, 30, 60, 400]
    labels = ["Same day", "1-2", "3-7", "8-14", "15-30", "31-60", "60+"]
    rates = df.groupby(pd.cut(df["lead_days"], bins=bins, labels=labels), observed=True)[TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rates.index.astype(str), rates.values, color="#3b6ea5")
    ax.set_xlabel("Days between booking and appointment")
    ax.set_ylabel("No-show rate (%)")
    ax.set_title("No-show rate by days between booking and appointment")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    train, test, cutoff = time_split(df)

    results = {
        "data": {
            "appointments_after_cleaning": int(len(df)),
            "patients": int(df["patient_id"].nunique()),
            "overall_no_show_rate": round(float(df[TARGET].mean()), 3),
            "train_appointments": int(len(train)),
            "test_appointments": int(len(test)),
            "test_period_starts": str(cutoff.date()),
        },
        "models": {},
    }

    best_scores = None
    for name, model in [("logistic_regression", logistic_model()), ("gradient_boosting", boosting_model())]:
        model.fit(train[FEATURES], train[TARGET])
        scores = model.predict_proba(test[FEATURES])[:, 1]
        results["models"][name] = evaluate(test[TARGET], scores)
        if name == "gradient_boosting":
            best_scores = scores

    results["subgroups_gradient_boosting"] = subgroup_report(test, best_scores)

    plot_calibration(test[TARGET], best_scores, FIGURES / "calibration.png")
    plot_no_show_by_lead_time(df, FIGURES / "no_show_by_lead_time.png")

    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
