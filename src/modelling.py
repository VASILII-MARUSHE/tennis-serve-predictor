# src/modeling.py
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score, mean_absolute_error


def train_full_pipeline(X, y, model_out="models/rf_models.pkl"):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 1. Classification
    clf = RandomForestClassifier(
        n_estimators=750,
        min_samples_split=8,
        min_samples_leaf=6,
        max_features="log2",
        max_depth=3,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, (y_train > 1).astype(int))

    print(f"Classifier AUC train: {roc_auc_score((y_train > 1), clf.predict_proba(X_train)[:, 1]):.3f}")
    print(f"Classifier AUC test:  {roc_auc_score((y_test > 1), clf.predict_proba(X_test)[:, 1]):.3f}")

    # OOF
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    proba_oof = cross_val_predict(clf, X, (y > 1).astype(int), cv=cv, method="predict_proba")[:, 1]

    X_with_p = X.copy()
    X_with_p["p_gt_1"] = proba_oof
    reg_all = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    reg_all.fit(X_with_p, y)

    reg_low = RandomForestRegressor(n_estimators=300, random_state=1, n_jobs=-1)
    reg_high = RandomForestRegressor(n_estimators=300, random_state=2, n_jobs=-1)
    reg_low.fit(X[y <= 1], y[y <= 1])
    reg_high.fit(X[y > 1], y[y > 1])

    # Сохранение
    models = {
        "classifier": clf,
        "reg_all": reg_all,
        "reg_low": reg_low,
        "reg_high": reg_high
    }
    joblib.dump(models, model_out)
    print(f"Модели сохранены → {model_out}")

    p_test = clf.predict_proba(X_test)[:, 1]
    pred_blend = (1 - p_test) * reg_low.predict(X_test) + p_test * reg_high.predict(X_test)
    print(f"Final blended MAE: {mean_absolute_error(y_test, pred_blend):.4f} → {mean_absolute_error(y_test, pred_blend)*100:.2f}%")

    return models


def predict_with_models(models: dict, X: pd.DataFrame):
    clf = models["classifier"]
    reg_low = models["reg_low"]
    reg_high = models["reg_high"]

    p = clf.predict_proba(X)[:, 1]
    pred = (1 - p) * reg_low.predict(X) + p * reg_high.predict(X)
    return pred * 100