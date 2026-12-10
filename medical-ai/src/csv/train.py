from configs import csv_cfg
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import argparse
from src.csv import data_preprocessing
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline

def parse_args():
    p = argparse.ArgumentParser(description="Train a classification model for stroke")

    # Common (giữ cờ viết tắt ở phần chung)
    p.add_argument("--random_state", "-r", type=int, default=csv_cfg.random_state)
    p.add_argument("--test_size", "-t", type=float, default=csv_cfg.test_size)
    p.add_argument("--model_name", "-m", type=str, default="random_forest")

    # GaussianNB (Best: var_smoothing=1e-12)
    p.add_argument("--nb_var_smoothing", type=float, default=1e-12)

    # LightGBM (Best: learning_rate=0.01, max_depth=3, min_child_samples=10, n_estimators=200, num_leaves=15, reg_lambda=0)
    p.add_argument("--lgbm_n_estimators", type=int, default=200)
    p.add_argument("--lgbm_learning_rate", type=float, default=0.01)
    p.add_argument("--lgbm_max_depth", type=int, default=3)
    p.add_argument("--lgbm_num_leaves", type=int, default=15)
    p.add_argument("--lgbm_min_child_samples", type=int, default=10)
    p.add_argument("--lgbm_reg_lambda", type=float, default=0)

    # Logistic Regression (Best: C=0.001, max_iter=2000, solver="lbfgs")
    p.add_argument("--logis_c", type=float, default=0.001)
    p.add_argument("--logis_max_iter", type=int, default=2000)
    p.add_argument("--logis_solver", type=str, default="lbfgs")

    # Random Forest (Best: max_depth=10, max_features="sqrt", min_samples_leaf=10, min_samples_split=2, n_estimators=200)
    p.add_argument("--rf_n_estimators", type=int, default=200)
    p.add_argument("--rf_max_depth", type=int, default=10)
    p.add_argument("--rf_min_samples_split", type=int, default=2)
    p.add_argument("--rf_min_samples_leaf", type=int, default=10)
    p.add_argument("--rf_max_features", type=str, default="sqrt")

    # XGBoost (Best: colsample_bytree=1.0, gamma=0, learning_rate=0.03, max_depth=2, min_child_weight=5, n_estimators=200, reg_lambda=5, scale_pos_weight=25.768849206349206, subsample=1.0)
    p.add_argument("--xgb_n_estimators", type=int, default=200)
    p.add_argument("--xgb_learning_rate", type=float, default=0.03)
    p.add_argument("--xgb_max_depth", type=int, default=2)
    p.add_argument("--xgb_min_child_weight", type=int, default=5)
    p.add_argument("--xgb_gamma", type=float, default=0)
    p.add_argument("--xgb_subsample", type=float, default=1.0)
    p.add_argument("--xgb_colsample_bytree", type=float, default=1.0)
    p.add_argument("--xgb_reg_lambda", type=float, default=5)
    p.add_argument("--xgb_scale_pos_weight", type=float, default=25.768849206349206)

    return p.parse_args()


def build_model(args):
    model_name = args.model_name.lower()

    if model_name == "gaussian_nb":
        clf = GaussianNB(
            var_smoothing=args.nb_var_smoothing,
        )

    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=args.rf_n_estimators,
            max_depth=args.rf_max_depth,
            min_samples_split=args.rf_min_samples_split,
            min_samples_leaf=args.rf_min_samples_leaf,
            max_features=args.rf_max_features,
            class_weight="balanced_subsample",
            random_state=args.random_state,
            n_jobs=-1,
        )

    elif model_name == "logistic":
        clf = LogisticRegression(
            C=args.logis_c,
            solver=args.logis_solver,
            max_iter=args.logis_max_iter,
            class_weight="balanced",
            random_state=args.random_state,
        )

    elif model_name == "lightgbm":
        clf = LGBMClassifier(
            n_estimators=args.lgbm_n_estimators,
            learning_rate=args.lgbm_learning_rate,
            max_depth=args.lgbm_max_depth,
            num_leaves=args.lgbm_num_leaves,
            min_child_samples=args.lgbm_min_child_samples,
            reg_lambda=args.lgbm_reg_lambda,
            class_weight="balanced",
            random_state=args.random_state,
            n_jobs=-1,
            verbosity=-1,
        )

    elif model_name == "xgboost":
        clf = XGBClassifier(
            n_estimators=args.xgb_n_estimators,
            learning_rate=args.xgb_learning_rate,
            max_depth=args.xgb_max_depth,
            min_child_weight=args.xgb_min_child_weight,
            gamma=args.xgb_gamma,
            subsample=args.xgb_subsample,
            colsample_bytree=args.xgb_colsample_bytree,
            reg_lambda=args.xgb_reg_lambda,
            scale_pos_weight=args.xgb_scale_pos_weight,
            random_state=args.random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )

    else:
        raise ValueError(f"Model not supported: {args.model_name}")

    return clf


def main(args):
    x_train, x_test, y_train, y_test = data_preprocessing.preprocess_and_split(
        test_size=args.test_size,
        random_state=args.random_state,
    )

    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    bin_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    preprocessor = ColumnTransformer([
        ("num_feature", num_transformer, csv_cfg.numeric_features),
        ("cat_feature", cat_transformer, csv_cfg.categorical_features),
        ("binary", bin_transformer, csv_cfg.binary_features),
    ])

    clf = build_model(args)
    smote = SMOTE(
        sampling_strategy="auto",
        k_neighbors=5,
        random_state=args.random_state,
    )

    pipeline = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", smote),
        ("clf", clf),
    ])

    pipeline.fit(x_train, y_train)

    y_proba = pipeline.predict_proba(x_test)[:, 1]
    threshold = 0.5
    y_predict = (y_proba >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_proba)
    recall = recall_score(y_test, y_predict, pos_label=1, zero_division=0)
    precision = precision_score(y_test, y_predict, pos_label=1, zero_division=0)

    print(f"\n=== Model: {args.model_name} | Threshold: {threshold} ===")
    print(classification_report(y_test, y_predict, digits=4, zero_division=0))
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Precision (class 1): {precision:.4f}")
    print(f"Recall (class 1): {recall:.4f}")


if __name__ == "__main__":
    args = parse_args()
    main(args)