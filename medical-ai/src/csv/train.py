import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from configs import csv_cfg
from src.csv import data_preprocessing

# =========================================================
# CÀI ĐẶT
# =========================================================
TARGET_RECALL = 0.75     # recall mục tiêu khi chọn ngưỡng
N_REPEATS = 3            # số lần lặp cross-validation (tăng lên = ổn định hơn, chậm hơn)

# Tên cột dùng để tạo đặc trưng mới (đổi cho khớp dữ liệu của bạn, cột không có sẽ bị bỏ qua)
AGE_COL = "age"
HTN_COL = "hypertension"
HEART_COLS = ["congestive_heart_failure", "coronary_heart_disease", "angina", "heart_attack"]
COMORBIDITY_COLS = ["hypertension", "high_cholesterol", "congestive_heart_failure",
                    "coronary_heart_disease", "angina", "heart_attack", "cancer",
                    "thyroid_problem", "liver_condition", "kidney_disease"]
SPLINE_COLS = ["age", "bmi"]   # biến số cho phép quan hệ cong (không tuyến tính) với nguy cơ


# =========================================================
# 1. TẠO ĐẶC TRƯNG MỚI (không học gì từ dữ liệu nên không rò rỉ)
# =========================================================
def add_features(df):
    df = df.copy()
    cond = [c for c in COMORBIDITY_COLS if c in df.columns]
    heart = [c for c in HEART_COLS if c in df.columns]
    if cond:
        df["n_conditions"] = df[cond].sum(axis=1)                  # số bệnh nền
    if heart:
        df["any_heart"] = df[heart].max(axis=1)                    # có bệnh tim nào không
        df["age_x_heart"] = df[AGE_COL] * df["any_heart"]          # tuổi x bệnh tim
    if HTN_COL in df.columns:
        df["age_x_htn"] = df[AGE_COL] * df[HTN_COL]                # tuổi x tăng huyết áp
    return df


def engineered_cols(x):
    probe = add_features(x.head(5))
    return [c for c in probe.columns if c not in x.columns]


# =========================================================
# 2. TIỀN XỬ LÝ
# =========================================================
def build_preprocessor(num_cols, use_spline):
    spline_cols = [c for c in SPLINE_COLS if c in num_cols] if use_spline else []
    plain_num = [c for c in num_cols if c not in spline_cols]

    transformers = [
        ("numeric", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), plain_num),
        ("categorical", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                  ("oh", OneHotEncoder(handle_unknown="ignore",
                                                       sparse_output=False))]),
         csv_cfg.categorical_features),
        ("binary", SimpleImputer(strategy="most_frequent"), csv_cfg.binary_features),
    ]
    if spline_cols:
        transformers.append(("spline", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sp", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
            ("sc", StandardScaler())]), spline_cols))
    return ColumnTransformer(transformers, sparse_threshold=0.0)


def make_pipe(clf, num_cols, use_spline):
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("pre", build_preprocessor(num_cols, use_spline)),
        ("clf", clf),
    ])


# =========================================================
# 3. CÁC MODEL
# =========================================================
def get_models(num_cols, rs):
    lr = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1.0], cv=5, scoring="average_precision",
                              class_weight="balanced", max_iter=3000, random_state=rs)
    rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                max_features="sqrt", class_weight="balanced",
                                random_state=rs, n_jobs=-1)
    lgbm = LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3,
                          min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=5.0, class_weight="balanced",
                          random_state=rs, n_jobs=1, verbosity=-1)

    lgbm_search = RandomizedSearchCV(
        make_pipe(lgbm, num_cols, False),
        param_distributions={
            "clf__num_leaves": [4, 7, 15],
            "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [0.02, 0.03, 0.05],
            "clf__n_estimators": [100, 200, 300],
            "clf__min_child_samples": [20, 40, 80],
            "clf__reg_lambda": [1.0, 5.0, 10.0],
        },
        n_iter=12, scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=rs),
        n_jobs=-1, random_state=rs, refit=True,
    )

    voting = VotingClassifier(
        estimators=[("lr", make_pipe(clone(lr), num_cols, True)),
                    ("rf", make_pipe(clone(rf), num_cols, False)),
                    ("lgbm", make_pipe(clone(lgbm), num_cols, False))],
        voting="soft",
    )
    return {
        "logistic_spline": make_pipe(lr, num_cols, True),
        "random_forest": make_pipe(rf, num_cols, False),
        "lightgbm_tuned": lgbm_search,
        "voting_lr_rf_lgbm": voting,
    }


# =========================================================
# 4. NGƯỠNG + ĐÁNH GIÁ
# =========================================================
def threshold_for_recall(y_true, proba, target):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= target)[0]
    return float(thresholds[ok[-1]])


def prec_f1_at(y_true, proba, thr):
    pred = proba >= thr
    tp = (pred & (y_true == 1)).sum()
    prec = tp / max(pred.sum(), 1)
    rec = tp / max((y_true == 1).sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return prec, rec, f1


def bootstrap_ci(y_true, pred, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        tp = ((pred[i] == 1) & (y_true[i] == 1)).sum()
        p = tp / max(pred[i].sum(), 1)
        r = tp / max(y_true[i].sum(), 1)
        out.append((p, r, 2 * p * r / max(p + r, 1e-12)))
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return lo, hi


def main():
    rs = csv_cfg.random_state
    x_train, x_test, y_train, y_test = data_preprocessing.preprocess_and_split(
        csv_cfg.test_size, rs
    )
    num_cols = csv_cfg.numeric_features + engineered_cols(x_train)
    print("Đặc trưng mới:", engineered_cols(x_train))
    print("Train:", y_train.value_counts().sort_index().to_dict(),
          "| Test:", y_test.value_counts().sort_index().to_dict())

    # -----------------------------------------------------
    # Cross-validation LẶP trên train (ngoài fold) -> chọn model + ngưỡng
    # -----------------------------------------------------
    models = get_models(num_cols, rs)
    rows, mean_oof = [], {}
    for name, model in models.items():
        per_repeat, oofs = [], []
        for rep in range(N_REPEATS):
            cv = StratifiedKFold(5, shuffle=True, random_state=rs + rep)
            oof = cross_val_predict(clone(model), x_train, y_train, cv=cv,
                                    method="predict_proba")[:, 1]
            thr = threshold_for_recall(y_train, oof, TARGET_RECALL)
            prec, rec, f1 = prec_f1_at(y_train.values, oof, thr)
            per_repeat.append((roc_auc_score(y_train, oof),
                               average_precision_score(y_train, oof), prec, f1))
            oofs.append(oof)
        arr = np.array(per_repeat)
        mean_oof[name] = np.mean(oofs, axis=0)
        rows.append({"model": name,
                     "ROC AUC": arr[:, 0].mean(), "AUC std": arr[:, 0].std(),
                     "PR AUC": arr[:, 1].mean(),
                     "precision@recall": arr[:, 2].mean(), "F1@recall": arr[:, 3].mean()})
    summary = pd.DataFrame(rows).sort_values("PR AUC", ascending=False)
    print(f"\n===== CV lặp {N_REPEATS} lần, recall mục tiêu {TARGET_RECALL} =====")
    print(summary.round(3).to_string(index=False))

    # -----------------------------------------------------
    # Chỉ model tốt nhất được chấm trên TEST (1 lần duy nhất)
    # -----------------------------------------------------
    best = summary.iloc[0]["model"]
    thr = threshold_for_recall(y_train, mean_oof[best], TARGET_RECALL)
    final = clone(models[best]).fit(x_train, y_train)
    proba = final.predict_proba(x_test)[:, 1]
    pred = (proba >= thr).astype(int)

    print(f"\n================ TEST: {best} (ngưỡng {thr:.4f}) ================")
    print(f"ROC AUC: {roc_auc_score(y_test, proba):.3f} | "
          f"PR AUC: {average_precision_score(y_test, proba):.3f}")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))
    lo, hi = bootstrap_ci(y_test, pred)
    print("Khoảng tin cậy 95% (bootstrap) cho class 1:")
    print(f"  precision {lo[0]:.2f}-{hi[0]:.2f} | recall {lo[1]:.2f}-{hi[1]:.2f} | "
          f"F1 {lo[2]:.2f}-{hi[2]:.2f}")


if __name__ == "__main__":
    main()
