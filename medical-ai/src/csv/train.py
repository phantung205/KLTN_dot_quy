import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from configs import csv_cfg
from src.csv import data_preprocessing


def build_preprocessor():
    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num_feature", num_transformer, csv_cfg.numeric_features),
        ("cat_feature", cat_transformer, csv_cfg.categorical_features),
        ("binary", SimpleImputer(strategy="most_frequent"), csv_cfg.binary_features),
    ])


def compute_pos_weight(y_train, use_sqrt: bool = False) -> float:
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    ratio = float(neg_count / max(pos_count, 1))
    return float(np.sqrt(ratio)) if use_sqrt else ratio


def get_models(y_train, random_state: int, use_sqrt_weight: bool = False):
    pos_weight = compute_pos_weight(y_train, use_sqrt=use_sqrt_weight)
    class_weights = {0: 1.0, 1: pos_weight}

    return {
        "logistic": LogisticRegression(
            C=0.001,
            penalty="l2",
            solver="lbfgs",
            max_iter=500,
            class_weight=class_weights,
            random_state=random_state,
        ),
        "gaussian_nb": GaussianNB(priors=[0.5, 0.5]),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            criterion="gini",
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            bootstrap=True,
            class_weight=class_weights,
            random_state=random_state,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=10,
            num_leaves=31,
            class_weight=class_weights,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=5,
            subsample=1.0,
            colsample_bytree=1.0,
            min_child_weight=1,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1,
            scale_pos_weight=pos_weight,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }


def main():
    random_state = csv_cfg.random_state
    test_size = csv_cfg.test_size
    threshold = 0.45
    # Nếu dữ liệu lệch quá gắt (ví dụ > 10 lần) làm Precision tụt sâu, đổi thành True
    use_sqrt_weight = False

    x_train, x_test, y_train, y_test = data_preprocessing.preprocess_and_split(
        test_size, random_state
    )

    pos_weight = compute_pos_weight(y_train, use_sqrt=use_sqrt_weight)
    print(f"Tỷ lệ neg/pos (y_train): {(y_train == 0).sum() / max((y_train == 1).sum(), 1):.2f}")
    print(f"Trọng số áp dụng cho lớp 1: {pos_weight:.2f}")

    preprocessor = build_preprocessor()
    models = get_models(y_train, random_state, use_sqrt_weight=use_sqrt_weight)

    for model_name, clf in models.items():
        print(f"\n================ {model_name.upper()} ================")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("clf", clf),
        ])

        pipeline.fit(x_train, y_train)
        y_proba = pipeline.predict_proba(x_test)[:, 1]
        y_predict = (y_proba >= threshold).astype(int)

        print(classification_report(y_test, y_predict, zero_division=0))


if __name__ == "__main__":
    main()