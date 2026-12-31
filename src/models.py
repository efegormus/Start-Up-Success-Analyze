"""Predict exits from what was known at the first round.

The models learn from startups first funded in 2005-2008 and are scored on 2009-2010,
the way a forecast would be used. Settings are chosen by cross-validation on the older group only.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import FEATURES

SEED = 42
SPLIT = 2008  # last training year
LATER = ["funding_total_usd", "funding_rounds"]  # only known years after the first round


def candidates():
    fill = lambda: SimpleImputer(strategy="median", add_indicator=True)
    return {
        "Logistic regression": GridSearchCV(
            make_pipeline(fill(), StandardScaler(), LogisticRegression(max_iter=2000)),
            {"logisticregression__C": [0.01, 0.1, 1]}, scoring="roc_auc", cv=folds()),
        "Random forest": GridSearchCV(
            make_pipeline(fill(), RandomForestClassifier(300, random_state=SEED, n_jobs=-1)),
            {"randomforestclassifier__min_samples_leaf": [5, 20, 50]}, scoring="roc_auc", cv=folds()),
        "Gradient boosting": GridSearchCV(
            HistGradientBoostingClassifier(random_state=SEED, max_iter=150),
            {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15]}, scoring="roc_auc", cv=folds()),
    }


def folds():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def bootstrap_auc(y, p, times=1000):
    rng, y, p, values = np.random.default_rng(SEED), np.asarray(y), np.asarray(p), []
    for _ in range(times):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            values.append(roc_auc_score(y[i], p[i]))
    return list(np.percentile(values, [2.5, 97.5]))


def score(y, p):
    top = np.argsort(-np.asarray(p), kind="stable")[: max(1, len(p) // 10)]
    return {
        "auc": roc_auc_score(y, p),
        "auc_ci": bootstrap_auc(y, p),
        "average_precision": average_precision_score(y, p),
        "exit_rate_top_10_percent": float(np.asarray(y)[top].mean()),
    }


def run(df):
    train, test = df[df["year"] <= SPLIT], df[df["year"] > SPLIT]
    out = {"train": len(train), "test": len(test), "exit_rate_train": train["exited"].mean(),
           "exit_rate_test": test["exited"].mean(), "models": {}}
    fitted = {}
    for name, search in candidates().items():
        search.fit(train[FEATURES], train["exited"])
        fitted[name] = search
        out["models"][name] = {"cv_auc": search.best_score_, "settings": search.best_params_,
                               **score(test["exited"], search.predict_proba(test[FEATURES])[:, 1])}
    out["chosen"] = max(out["models"], key=lambda n: out["models"][n]["cv_auc"])  # not chosen on the test years

    importance = permutation_importance(fitted[out["chosen"]], test[FEATURES], test["exited"], scoring="roc_auc",
                                        n_repeats=20, random_state=SEED)
    out["importance"] = {f: [m, s] for f, m, s in zip(FEATURES, importance.importances_mean, importance.importances_std)}

    # What the score would look like if information from the future slipped in
    leaky = df.assign(**{c: df[c].replace("-", np.nan).astype(float) for c in LATER})
    a, b = leaky[leaky["year"] <= SPLIT], leaky[leaky["year"] > SPLIT]
    cheat = candidates()["Gradient boosting"].fit(a[FEATURES + LATER], a["exited"])
    out["with_future_information"] = score(b["exited"], cheat.predict_proba(b[FEATURES + LATER])[:, 1])
    return out
